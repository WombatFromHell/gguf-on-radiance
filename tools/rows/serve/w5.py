"""Sampled decode workload (T5): the conc_bench prompts at the server's defaults (temperature 1.0, top_p 0.95, top_k 20),
fixed seeds, one request at a time (or 2 at once with --conc 2). Prints decode tok/s from /metrics (tokens / decode-step
seconds), tokens a step and draft acceptance, and writes OUT.json.
   python3 -I w5.py OUT.json [--conc 2] [--seeds 3] [--max 400]"""
import json, re, sys, threading, time, urllib.request
BASE = "http://127.0.0.1:5810"
TOOLS = [{"type": "function", "function": {"name": "write_file", "description": "Write a file in the repository",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}]
P = [("code", "Write a Python class LRUCache with get and put in O(1), built on a dict and a doubly linked list, followed by a few asserts that exercise eviction.", {}),
     ("prose", "In about 300 words, explain to a newcomer why the sea is salty.", {}),
     ("tool", "Use the write_file tool to create src/stats.py containing mean, median, mode and population standard deviation functions with docstrings.", {"tools": TOOLS}),
     ("sql", "Write a PostgreSQL schema for a small library (books, members, loans) with constraints, then three example queries with comments.", {})]
NAMES = ("engine_steps_decode_total", "engine_step_seconds_decode_total", "draft_tokens_total", "draft_accepted_total")
a = sys.argv[1:]; out = a.pop(0); opt = {"--conc": "1", "--seeds": "3", "--max": "400"}
while a: k = a.pop(0); opt[k] = a.pop(0)
conc, seeds, mx = int(opt["--conc"]), int(opt["--seeds"]), int(opt["--max"])
def counters():
    m = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode()
    return [sum(float(x) for x in re.findall(r"^radiance:%s(?:\{[^}]*\})? (\S+)" % n, m, re.M)) for n in NAMES]
def ask(text, extra, seed, mt, res, i):
    body = {"model": "qwen3.8-flash-next-coder", "messages": [{"role": "user", "content": text}], "max_tokens": mt, "seed": seed}
    body.update(extra)
    r = json.load(urllib.request.urlopen(urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
    res[i] = r["usage"]["completion_tokens"]
ask("Warm-up: say hello in five words.", {}, 1, 40, [0], 0)
jobs = [(p, s) for s in range(seeds) for p in P]
a0 = counters(); t0 = time.time(); toks = 0
for j in range(0, len(jobs), conc):
    grp = jobs[j:j + conc]; res = [0] * len(grp)
    th = [threading.Thread(target=ask, args=("[s%d] " % s + p[1], p[2], 1000 + s, mx, res, i)) for i, (p, s) in enumerate(grp)]
    [t.start() for t in th]; [t.join() for t in th]; toks += sum(res)
w = time.time() - t0; b = counters(); d = [y - x for x, y in zip(a0, b)]
r = dict(tokens=toks, wall=w, steps=d[0], dec_s=d[1], drafted=d[2], accepted=d[3], tok_s=toks / d[1], ms_step=1000 * d[1] / d[0], tok_step=toks / d[0])
print(f"sampled conc {conc}: {toks} tokens, {r['tok_s']:.1f} tok/s (decode), {r['ms_step']:.2f} ms/step, {r['tok_step']:.2f} tok/step, accepted {d[3]:.0f}/{d[2]:.0f} ({100*d[3]/max(d[2],1):.0f}%), wall {w:.1f} s", flush=True)
json.dump(r, open(out, "w"))
