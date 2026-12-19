"""Prompts of rising length cut from a source file, greedy, 400 new tokens each, to see the 1024 / 2048 / 2051 lines.
   python3 -I cross_bench.py OUT.json LONGFILE      The server is on :5810 (one request at a time)."""
import json, sys, urllib.request
BASE = "http://127.0.0.1:5810"
outp, longp = sys.argv[1:3]
L = open(longp).read()
def ask(text, mt):
    body = {"model": "qwen3.8-flash-next-coder", "messages": [{"role": "user", "content": text}], "max_tokens": mt,
            "temperature": 0, "seed": 1234}
    r = json.load(urllib.request.urlopen(urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
            {"Content-Type": "application/json"}), timeout=900))
    return r["choices"][0]["message"], r["usage"]
def prompt(n): return L[:n] + "\n\nContinue this source file for as long as you can, writing more of the same kind of code."
_, u = ask(prompt(4000), 1); cpt = (u["prompt_tokens"] - 25) / 4000.0      # tokens per character, to aim the lengths
res = {"tok_per_char": cpt, "requests": {}}
for target in (700, 1100, 1700, 1950, 2030, 2100, 3000):
    m, u = ask(prompt(int(target / cpt)), 400)
    text = (m.get("reasoning_content") or m.get("reasoning") or "") + (m.get("content") or "")
    res["requests"]["x%d" % target] = {"text": text, "prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"]}
    print("x%d prompt %d + %d tokens" % (target, u["prompt_tokens"], u["completion_tokens"]), flush=True)
json.dump(res, open(outp, "w"))
