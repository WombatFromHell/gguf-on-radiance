"""Decode speed and draft acceptance on code, prose and a tool call (greedy, 700 tokens each).
   python3 -I tests/mtp_bench.py OUT.json    (compare the JSONs of two depths: identical output expected)"""
import json, re, sys, time, urllib.request
BASE = "http://127.0.0.1:5810"
TOOLS = [{"type": "function", "function": {"name": "write_file", "description": "Write a file in the repository",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}]
CASES = [("code", "Write a Python class LRUCache with get and put in O(1), built on a dict and a doubly linked list, followed by a few asserts that exercise eviction.", {}),
         ("prose", "In about 300 words, explain to a newcomer why the sea is salty.", {}),
         ("tool", "Use the write_file tool to create src/stats.py containing mean, median, mode and population standard deviation functions with docstrings.", {"tools": TOOLS})]
def counters():
    m = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode()
    return [sum(float(x) for x in re.findall(r"^radiance:%s\{[^}]*\} (\S+)" % n, m, re.M)) for n in ("draft_tokens_total", "draft_accepted_total")]
def run(prompt, extra, max_tokens=700):
    body = {"model": "qwen3.8-flash-next-coder", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, **extra}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    first = None; out = ""; usage = None
    for line in urllib.request.urlopen(req, timeout=500):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        d = json.loads(line[6:]); usage = d.get("usage") or usage
        for c in d.get("choices") or []:
            delta = c.get("delta", {})
            piece = (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
            piece += "".join((t.get("function", {}).get("name") or "") + (t.get("function", {}).get("arguments") or "") for t in delta.get("tool_calls") or [])
            if piece and first is None: first = time.time()
            out += piece
    return out, usage["completion_tokens"], (usage["completion_tokens"] - 1) / (time.time() - first)
run("Say hello.", {}, 40)
res = {}
for name, prompt, extra in CASES:
    a = counters(); out, n, tps = run(prompt, extra); b = counters()
    drafted, ok = b[0] - a[0], b[1] - a[1]
    res[name] = out
    print(f"{name:6s} out={n:4d}  decode {tps:5.1f} tok/s" + (f"  drafted {drafted:.0f} accepted {ok:.0f} ({ok/drafted:.0%})" if drafted else ""))
json.dump(res, open(sys.argv[1], "w"))
