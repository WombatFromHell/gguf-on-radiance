"""One config's measurements for the MTP depth sweep, against the server on :5810 (restart per config is the caller's job).
   python3 -I tests/mtp_sweep.py CONFIG_LABEL RUN_INDEX OUT.json
Prompts: code, prose, tool (700 tokens) and long (a ~32K-token repo context, 512 tokens), greedy, seed 1234. Each request starts with
a nonce line (the run index and prompt name, the same for every config) so it misses the prefix cache and outputs can be compared
across configs. A warm-up request runs first. Per request: TTFT, decode tok/s (first token to last), draft tokens proposed and accepted,
decode steps and their seconds (from /metrics), peak VRAM used (sysfs sampler)."""
import json, re, sys, threading, time, urllib.request
BASE = "http://127.0.0.1:5810"
VRAM = "/sys/class/drm/card1/device/mem_info_vram_used"
VTOT = "/sys/class/drm/card1/device/mem_info_vram_total"
TOOLS = [{"type": "function", "function": {"name": "write_file", "description": "Write a file in the repository",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}]
CASES = [("code", "Write a Python class LRUCache with get and put in O(1), built on a dict and a doubly linked list, followed by a few asserts that exercise eviction.", {}, 700),
         ("prose", "In about 300 words, explain to a newcomer why the sea is salty.", {}, 700),
         ("tool", "Use the write_file tool to create src/stats.py containing mean, median, mode and population standard deviation functions with docstrings.", {"tools": TOOLS}, 700)]
import os
LONG = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "sweep", "long-context.txt")).read()  # a ~32K-token source file you supply
CASES.append(("long", LONG + "\n\nBased on the code above, write a complete C++ function that validates a GgGemvArgs-like struct (non-null pointers, positive sizes, K a multiple of the quantisation block size) and returns an error code, with comments.", {}, 512))
NAMES = ("draft_tokens_total", "draft_accepted_total", "engine_steps_decode_total", "engine_step_seconds_decode_total")
def counters():
    m = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode()
    return [sum(float(x) for x in re.findall(r"^radiance:%s\{[^}]*\} (\S+)" % n, m, re.M)) for n in NAMES]
class Peak(threading.Thread):
    def __init__(self): super().__init__(daemon=True); self.peak = 0; self.go = True
    def run(self):
        while self.go:
            try: self.peak = max(self.peak, int(open(VRAM).read()))
            except Exception: pass
            time.sleep(0.2)
def run(prompt, extra, max_tokens):
    body = {"model": "qwen3.8-flash-next-coder", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "seed": 1234, "stream": True, "stream_options": {"include_usage": True}, **extra}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = None; out = ""; usage = None
    for line in urllib.request.urlopen(req, timeout=900):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        d = json.loads(line[6:]); usage = d.get("usage") or usage
        for c in d.get("choices") or []:
            delta = c.get("delta", {})
            piece = (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
            piece += "".join((t.get("function", {}).get("name") or "") + (t.get("function", {}).get("arguments") or "") for t in delta.get("tool_calls") or [])
            if piece and first is None: first = time.time()
            out += piece
    t1 = time.time(); n = usage["completion_tokens"]
    return out, n, usage["prompt_tokens"], first - t0, (n - 1) / (t1 - first)
label, idx, outp = sys.argv[1], sys.argv[2], sys.argv[3]
run("Warm-up: say hello in five words.", {}, 40)
tot = int(open(VTOT).read()); res = {"config": label, "run": idx, "vram_total": tot, "prompts": {}}
for name, prompt, extra, mt in CASES:
    pk = Peak(); pk.start(); a = counters()
    out, n, pt, ttft, tps = run(f"[nonce {idx}-{name}]\n{prompt}", extra, mt)
    b = counters(); pk.go = False; time.sleep(0.3)
    d = [y - x for x, y in zip(a, b)]
    res["prompts"][name] = {"text": out, "tokens": n, "prompt_tokens": pt, "ttft_s": ttft, "decode_tps": tps, "drafted": d[0], "accepted": d[1],
                            "steps": d[2], "step_s": d[3], "vram_peak": pk.peak, "headroom_mib": (tot - pk.peak) / 2**20}
    print(f"{label} r{idx} {name:5s} n={n} prompt={pt} ttft {ttft:.2f}s decode {tps:.1f} tok/s steps {d[2]:.0f} ({1000*d[3]/max(d[2],1):.1f} ms/step) drafted {d[0]:.0f} accepted {d[1]:.0f} headroom {(tot-pk.peak)/2**20:.0f} MiB", flush=True)
json.dump(res, open(outp, "w"))
