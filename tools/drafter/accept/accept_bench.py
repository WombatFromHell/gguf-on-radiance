"""One config's acceptance run against the server on :5810 (the caller restarts the server per config).
   python3 -I accept_bench.py LABEL RUN_INDEX OUT.json LONG_CONTEXT.txt
The sweep's four prompts (code, prose, tool, long: same text, nonce and seed as tests/mtp_sweep.py, so outputs compare
with the depth-1 reference), plus two that repeat text, as coding work does:
  edit   the long-context file again, with one small change asked for (copies most of what it read)
  redo   a second turn that asks for the first turn's LRUCache again with one method renamed
Per prompt: decode tok/s, ms a step, drafted and accepted, and the history-lookup counters (suffix and hybrid steps)."""
import json, re, sys, time, urllib.request
BASE = "http://127.0.0.1:5810"
TOOLS = [{"type": "function", "function": {"name": "write_file", "description": "Write a file in the repository",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}]
label, idx, outp, longp = sys.argv[1:5]
LONG = open(longp).read()
CODE = "Write a Python class LRUCache with get and put in O(1), built on a dict and a doubly linked list, followed by a few asserts that exercise eviction."
CASES = [("code", CODE, {}, 700),
         ("prose", "In about 300 words, explain to a newcomer why the sea is salty.", {}, 700),
         ("tool", "Use the write_file tool to create src/stats.py containing mean, median, mode and population standard deviation functions with docstrings.", {"tools": TOOLS}, 700),
         ("long", LONG + "\n\nBased on the code above, write a complete C++ function that validates a GgGemvArgs-like struct (non-null pointers, positive sizes, K a multiple of the quantisation block size) and returns an error code, with comments.", {}, 512),
         ("edit", LONG + "\n\nRepeat the first 120 lines of the file above exactly as they are, changing only one thing: put the comment `// reviewed` on its own line above every function definition. Output only the code.", {}, 1024)]
NAMES = ("draft_tokens_total", "draft_accepted_total", "engine_steps_decode_total", "engine_step_seconds_decode_total",
         "suffix_steps_total", "suffix_rows_total", "suffix_accepted_total", "draft_hybrid_lookup_total", "draft_hybrid_head_total")
def counters():
    m = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode()
    return [sum(float(x) for x in re.findall(r"^radiance:%s(?:\{[^}]*\})? (\S+)" % n, m, re.M)) for n in NAMES]
def run(messages, extra, max_tokens):
    body = {"model": "qwen3.8-flash-next-coder", "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "seed": 1234, "stream": True, "stream_options": {"include_usage": True}, **extra}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = None; out = ""; content = ""; usage = None
    for line in urllib.request.urlopen(req, timeout=900):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        d = json.loads(line[6:]); usage = d.get("usage") or usage
        for c in d.get("choices") or []:
            delta = c.get("delta", {})
            piece = (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
            piece += "".join((t.get("function", {}).get("name") or "") + (t.get("function", {}).get("arguments") or "") for t in delta.get("tool_calls") or [])
            if piece and first is None: first = time.time()
            out += piece; content += delta.get("content") or ""
    n = usage["completion_tokens"]
    return out, content, n, usage["prompt_tokens"], (n - 1) / (time.time() - first)
def measure(name, messages, extra, mt, res):
    a = counters(); out, content, n, pt, tps = run(messages, extra, mt); b = counters()
    d = [y - x for x, y in zip(a, b)]
    r = dict(zip(("drafted", "accepted", "steps", "step_s", "suffix_steps", "suffix_rows", "suffix_accepted", "hybrid_lookup", "hybrid_head"), d))
    r.update(text=out, tokens=n, prompt_tokens=pt, decode_tps=tps)
    res["prompts"][name] = r
    acc = f"{r['accepted']/r['drafted']:.0%}" if r["drafted"] else "-"
    print(f"{label} r{idx} {name:5s} n={n} decode {tps:.1f} tok/s {1000*r['step_s']/max(r['steps'],1):.1f} ms/step "
          f"tok/step {n/max(r['steps'],1):.2f} drafted {r['drafted']:.0f} accepted {r['accepted']:.0f} ({acc}) "
          f"suffix {r['suffix_steps']:.0f} steps {r['suffix_accepted']:.0f} acc  hybrid {r['hybrid_lookup']:.0f}", flush=True)
    return content
run([{"role": "user", "content": "Warm-up: say hello in five words."}], {}, 40)
res = {"config": label, "run": idx, "prompts": {}}
first_code = None
for name, prompt, extra, mt in CASES:
    c = measure(name, [{"role": "user", "content": f"[nonce {idx}-{name}]\n{prompt}"}], extra, mt, res)
    if name == "code": first_code = c
measure("redo", [{"role": "user", "content": f"[nonce {idx}-redo]\n{CODE}"}, {"role": "assistant", "content": first_code},
                 {"role": "user", "content": "Give me the whole class and the asserts again, with `put` renamed to `set` everywhere. Change nothing else."}],
        {}, 900, res)
json.dump(res, open(outp, "w"))
