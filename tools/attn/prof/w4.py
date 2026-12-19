"""Decode workload for the gap measurement: warm-up, then one 700-token greedy request; prints ms/step from /metrics."""
import json, re, sys, time, urllib.request
BASE = "http://127.0.0.1:5810"
NAMES = ("engine_steps_decode_total", "engine_step_seconds_decode_total", "draft_tokens_total", "draft_accepted_total")
def counters():
    m = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode()
    return [sum(float(x) for x in re.findall(r"^radiance:%s(?:\{[^}]*\})? (\S+)" % n, m, re.M)) for n in NAMES]
def ask(text, mt):
    body = {"model": "qwen3.8-flash-next-coder", "messages": [{"role": "user", "content": text}], "max_tokens": mt, "temperature": 0, "seed": 1234}
    return json.load(urllib.request.urlopen(urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
CODE = "Write a Python class LRUCache with get and put in O(1), built on a dict and a doubly linked list, followed by a few asserts that exercise eviction."
ask("Warm-up: say hello in five words.", 40); ask("[w] " + CODE, 300)
time.sleep(3)
a = counters(); t = time.time(); r = ask("[m] " + CODE, 700); w = time.time() - t; b = counters()
d = [y - x for x, y in zip(a, b)]; n = r["usage"]["completion_tokens"]
print(f"measured: {n} tokens, {d[0]:.0f} steps, {1000*d[1]/d[0]:.2f} ms/step, {n/d[0]:.2f} tok/step, {n/w:.1f} tok/s, accepted {d[3]:.0f}/{d[2]:.0f}", flush=True)
json.dump(dict(tokens=n, steps=d[0], ms_step=1000*d[1]/d[0]), open(sys.argv[1], "w"))
