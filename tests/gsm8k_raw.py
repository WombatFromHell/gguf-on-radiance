"""GSM8K 5-shot on the running server, one question at a time, every raw response kept.
   gsm8k_raw.py prompts OUT.jsonl             the 150 prompts of the earlier lm-eval run (same questions, same 5-shot text)
   gsm8k_raw.py precheck PROMPTS OUT.json     a few questions at 2048 and 8192 tokens; writes the token limit to use
   gsm8k_raw.py run PROMPTS OUT.jsonl LIMIT   all questions, greedy, seed 1234, stop as lm-eval; resumes a partial file
   gsm8k_raw.py compare OUT.txt A.jsonl B.jsonl [C.jsonl]   blanks apart from wrong, per-question agreement
Scoring as lm-eval's gsm8k: strict = first '#### number', flexible = last number in the reply."""
import json, re, sys, time, urllib.request
URL = "http://127.0.0.1:5810/v1/completions"
import os
OLD = os.environ.get("GSM8K_REFERENCE", "")  # lm-eval samples_gsm8k_*.jsonl of an earlier run, for the precheck
STOP = ["Question:", "</s>", "<|im_end|>"]

def strict(t):
    m = re.findall(r"#### (\-?[0-9\.\,]+)", t); return m[0] if m else ""
def flex(t):
    m = re.findall(r"(-?[$0-9.,]{2,})|(-?[0-9]+)", t)
    return (m[-1][0] or m[-1][1]) if m else ""
def tgt(t): return t.split("#### ")[-1]
def norm(s): return s.replace(",", "").replace("$", "").rstrip(".").strip()
def ask(prompt, limit):
    body = {"model": "qwen3.8-flash-next-coder", "prompt": prompt, "max_tokens": limit, "temperature": 0, "seed": 1234, "stop": STOP}
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
    except Exception as e:
        return {"error": repr(e), "secs": time.time() - t0}
    r["secs"] = time.time() - t0
    return r
def text(r): return (r.get("choices") or [{}])[0].get("text") or ""
def load(p): return [json.loads(l) for l in open(p)]

def prompts(out):
    seen = {}
    for r in load(OLD):
        seen.setdefault(r["doc_id"], {"id": r["doc_id"], "prompt": r["arguments"]["gen_args_0"]["arg_0"], "target": tgt(r["target"]),
                                     "old_blank": not r["resps"][0][0].strip()})
    with open(out, "w") as f:
        for k in sorted(seen): f.write(json.dumps(seen[k]) + "\n")
    print(len(seen), "prompts,", sum(v["old_blank"] for v in seen.values()), "blank last time")

def precheck(pf, out):
    P = load(pf)
    pick = P[:10] + [p for p in P if p["old_blank"]][:8]
    res = {}
    for limit in (2048, 8192):
        rows = []
        for p in pick:
            r = ask(p["prompt"], limit); c = (r.get("choices") or [{}])[0]
            rows.append({"id": p["id"], "old_blank": p["old_blank"], "text": text(r), "finish": c.get("finish_reason"),
                         "tokens": (r.get("usage") or {}).get("completion_tokens"), "raw": r})
        res[limit] = rows
        print(limit, "tokens: blank", sum(not x["text"].strip() for x in rows), "of", len(rows),
              "| finish", {f: sum(x["finish"] == f for x in rows) for f in {x["finish"] for x in rows}}, flush=True)
    b = {k: sum(not x["text"].strip() for x in v) for k, v in res.items()}
    use = 2048 if b[2048] <= 1 else (8192 if b[8192] < b[2048] else 2048)
    res["use"] = use; res["blank_counts"] = {str(k): v for k, v in b.items()}
    json.dump(res, open(out, "w"))
    print("token limit chosen:", use, "(blank at 2048:", b[2048], ", at 8192:", b[8192], ")")

def run(pf, out, limit):
    P = load(pf); done = {r["id"] for r in load(out)} if __import__("os").path.exists(out) else set()
    with open(out, "a") as f:
        for p in P:
            if p["id"] in done: continue
            r = ask(p["prompt"], int(limit)); c = (r.get("choices") or [{}])[0]
            f.write(json.dumps({"id": p["id"], "target": p["target"], "text": text(r), "finish": c.get("finish_reason"),
                                "tokens": (r.get("usage") or {}).get("completion_tokens"), "raw": r}) + "\n"); f.flush()
    print("done", len(load(out)))

def grade(r):
    t = r["text"]; tg = norm(r["target"])
    if not t.strip(): return "blank"
    return "ok" if norm(strict(t)) == tg else "wrong"
def gradef(r):
    t = r["text"]
    if not t.strip(): return "blank"
    return "ok" if norm(flex(t)) == norm(r["target"]) else "wrong"

def compare(out, files):
    S = []; names = [f.split("/")[-1].replace(".jsonl", "") for f in files]
    D = [{r["id"]: r for r in load(f)} for f in files]
    ids = sorted(set.intersection(*[set(d) for d in D]))
    L = [f"questions in all files: {len(ids)}"]
    for n, d in zip(names, D):
        g = [grade(d[i]) for i in ids]; h = [gradef(d[i]) for i in ids]
        fin = {}
        for i in ids: fin[d[i]["finish"]] = fin.get(d[i]["finish"], 0) + 1
        L.append(f"{n}: strict right {g.count('ok')} wrong {g.count('wrong')} blank {g.count('blank')} | flexible right {h.count('ok')} "
                 f"wrong {h.count('wrong')} blank {h.count('blank')} | finish {fin} | mean tokens {sum(d[i]['tokens'] or 0 for i in ids)/max(1,len(ids)):.0f}")
    for a in range(len(D)):
        for b in range(a + 1, len(D)):
            for lab, fn in (("strict", grade), ("flexible", gradef)):
                ga = {i: fn(D[a][i]) for i in ids}; gb = {i: fn(D[b][i]) for i in ids}
                both = sum(ga[i] == gb[i] == "ok" for i in ids); onlya = sum(ga[i] == "ok" != gb[i] for i in ids)
                onlyb = sum(gb[i] == "ok" != ga[i] for i in ids); neither = len(ids) - both - onlya - onlyb
                L.append(f"{names[a]} vs {names[b]} ({lab}): both right {both}, only {names[a]} {onlya}, only {names[b]} {onlyb}, both not right {neither}; "
                         f"identical text {sum(D[a][i]['text'] == D[b][i]['text'] for i in ids)}")
    open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L))

if __name__ == "__main__":
    c = sys.argv[1]
    {"prompts": lambda: prompts(sys.argv[2]), "precheck": lambda: precheck(sys.argv[2], sys.argv[3]),
     "run": lambda: run(sys.argv[2], sys.argv[3], sys.argv[4]), "compare": lambda: compare(sys.argv[2], sys.argv[3:])}[c]()
