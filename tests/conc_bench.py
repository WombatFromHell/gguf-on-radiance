"""N requests at once against the server on :5810 (temperature 0), each compared with the same request run alone.
   python3 -I tests/conc_bench.py ref  OUT.json [--long FILE]           # every request alone, one after another
   python3 -I tests/conc_bench.py conc N OUT.json REF.json [--long FILE] [--runs R] [--stagger S]
`ref` runs the 8 requests (four prompts, two nonces each; five with --long) one at a time: the reference text and the
single-request speed. `conc N` starts the first N of them together, R times (default 2), and for each run prints each
request's decode tok/s, the total tok/s over the run, the drafts accepted, the step count and time from /metrics, and
whether each request's text is byte-identical to its reference. The server must allow N sequences (max-num-seqs).
--stagger S starts request i S*i seconds after the first, so later prompts prefill beside earlier requests' decode
(the engine's mixed steps, counted as `mixed` from /metrics); without it all N start together.
Prompts and seed follow tools/drafter/accept/accept_bench.py, so the code prompt compares with its runs."""
import json, re, sys, threading, time, urllib.request
BASE = "http://127.0.0.1:5810"
MODEL = "qwen3.8-flash-next-coder"
TOOLS = [{"type": "function", "function": {"name": "write_file", "description": "Write a file in the repository",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}]
CODE = "Write a Python class LRUCache with get and put in O(1), built on a dict and a doubly linked list, followed by a few asserts that exercise eviction."
PROMPTS = [("code", CODE, {}, 600),
           ("prose", "In about 300 words, explain to a newcomer why the sea is salty.", {}, 600),
           ("tool", "Use the write_file tool to create src/stats.py containing mean, median, mode and population standard deviation functions with docstrings.", {"tools": TOOLS}, 600),
           ("sql", "Write a PostgreSQL schema for a small library (books, members, loans) with constraints, then three example queries with comments.", {}, 600)]
NAMES = ("draft_tokens_total", "draft_accepted_total", "engine_steps_decode_total", "engine_step_seconds_decode_total",
         "engine_steps_mixed_total")

def args():
    a = sys.argv[1:]
    opt = {"--long": None, "--runs": "2", "--stagger": "0"}
    pos = []
    while a:
        x = a.pop(0)
        if x in opt: opt[x] = a.pop(0)
        else: pos.append(x)
    return pos, opt

def requests(longp):
    cases = list(PROMPTS)
    if longp:
        cases.append(("long", open(longp).read() + "\n\nBased on the code above, write a complete C++ function that validates a "
                      "GgGemvArgs-like struct (non-null pointers, positive sizes, K a multiple of the quantisation block size) "
                      "and returns an error code, with comments.", {}, 512))
    # Two nonces of each prompt, interleaved, so the first N mix the prompts: code-a prose-a tool-a sql-a code-b ...
    return [(f"{n}-{s}", f"[nonce conc-{n}-{s}]\n{p}", x, mt) for s in ("a", "b") for (n, p, x, mt) in cases]

def counters():
    m = urllib.request.urlopen(BASE + "/metrics", timeout=30).read().decode()
    return [sum(float(v) for v in re.findall(r"^radiance:%s(?:\{[^}]*\})? (\S+)" % n, m, re.M)) for n in NAMES]

def run(key, prompt, extra, mt, out):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": mt, "temperature": 0,
            "seed": 1234, "stream": True, "stream_options": {"include_usage": True}, **extra}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = None; text = ""; usage = None
    try:
        for line in urllib.request.urlopen(req, timeout=1800):
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            d = json.loads(line[6:]); usage = d.get("usage") or usage
            for c in d.get("choices") or []:
                dl = c.get("delta", {})
                piece = (dl.get("reasoning_content") or dl.get("reasoning") or "") + (dl.get("content") or "")
                piece += "".join((t.get("function", {}).get("name") or "") + (t.get("function", {}).get("arguments") or "")
                                 for t in dl.get("tool_calls") or [])
                if piece and first is None: first = time.time()
                text += piece
        end = time.time(); n = usage["completion_tokens"]
        out[key] = dict(text=text, tokens=n, start=t0, first=first, end=end,
                        ttft=first - t0, decode_tps=(n - 1) / (end - first) if n > 1 and end > first else 0.0)
    except Exception as e:  # noqa: BLE001 -- report and carry on, so one refused request shows rather than hangs the run
        out[key] = dict(error=repr(e))

def batch(reqs, stagger=0.0):
    out = {}
    a = counters()
    th = [threading.Thread(target=run, args=(k, p, x, mt, out)) for (k, p, x, mt) in reqs]
    for i, t in enumerate(th):
        if i and stagger > 0: time.sleep(stagger)
        t.start()
    for t in th: t.join()
    b = counters()
    d = dict(zip(("drafted", "accepted", "steps", "step_s", "mixed"), [y - x for x, y in zip(a, b)]))
    return out, d

def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return i
    return None if len(a) == len(b) else min(len(a), len(b))

def main():
    pos, opt = args()
    if not pos: print(__doc__); return 1
    reqs = requests(opt["--long"])
    run("warm", "Warm-up: say hello in five words.", {}, 40, {})
    if pos[0] == "ref":
        res = {"mode": "ref", "requests": {}}
        for r in reqs:
            out, d = batch([r]); o = out[r[0]]; o.update(d); res["requests"][r[0]] = o
            if "error" in o: print(f"ref {r[0]:8s} ERROR {o['error']}"); continue
            acc = f"{d['accepted']/d['drafted']:.0%}" if d["drafted"] else "-"
            print(f"ref {r[0]:8s} n={o['tokens']} decode {o['decode_tps']:.1f} tok/s  {1000*d['step_s']/max(d['steps'],1):.1f} ms/step "
                  f"tok/step {o['tokens']/max(d['steps'],1):.2f} drafted {d['drafted']:.0f} accepted {d['accepted']:.0f} ({acc})", flush=True)
        json.dump(res, open(pos[1], "w"), indent=1); return 0
    n, outp, refp = int(pos[1]), pos[2], pos[3]
    ref = json.load(open(refp))["requests"]
    sel = reqs[:n]
    if len(sel) < n: print(f"only {len(sel)} requests defined"); return 1
    res = {"mode": "conc", "n": n, "runs": []}
    bad = 0
    for ri in range(int(opt["--runs"])):
        out, d = batch(sel, float(opt["--stagger"]))
        ok = [o for o in out.values() if "error" not in o]
        t0 = min(o["first"] for o in ok) if ok else 0; t1 = max(o["end"] for o in ok) if ok else 1
        toks = sum(o["tokens"] for o in ok)
        acc = f"{d['accepted']/d['drafted']:.0%}" if d["drafted"] else "-"
        print(f"conc {n} run {ri}: total {toks/(t1-t0):.1f} tok/s over {t1-t0:.1f} s, {1000*d['step_s']/max(d['steps'],1):.1f} ms/step, "
              f"{d['steps']:.0f} steps ({d['mixed']:.0f} mixed), drafted {d['drafted']:.0f} accepted {d['accepted']:.0f} ({acc})", flush=True)
        for k, *_ in sel:
            o = out[k]
            if "error" in o: print(f"  {k:8s} ERROR {o['error']}"); bad += 1; continue
            fd = first_diff(o["text"], ref[k]["text"]) if k in ref and "text" in ref[k] else -1
            same = "same text" if fd is None else ("no reference" if fd == -1 else f"DIFFERS at char {fd}")
            if fd is not None: bad += 1
            print(f"  {k:8s} n={o['tokens']} decode {o['decode_tps']:.1f} tok/s (alone {ref.get(k, {}).get('decode_tps', 0):.1f}) "
                  f"first token {o['ttft']:.2f} s  {same}", flush=True)
            o["same_as_ref"] = fd is None; o["first_diff"] = fd
        res["runs"].append(dict(requests=out, metrics=d, total_tps=toks / (t1 - t0) if ok else 0))
    json.dump(res, open(outp, "w"), indent=1)
    print("all texts identical to the single-request runs" if not bad else f"{bad} request(s) differ or failed")
    return 0 if not bad else 2

if __name__ == "__main__":
    sys.exit(main())
