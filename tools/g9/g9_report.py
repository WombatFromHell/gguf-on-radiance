#!/usr/bin/env python3
"""g9_report.py: helpers for g9_sitting.sh. Standard library only; run with python3 -I.

  g9_report.py cmp A B [--mode bytes|text]   exit 0 same, 1 different (prints where), 3 unreadable
  g9_report.py same REF NEW ROUNDS            cmp_d1.py's gate: sweep round N's prompt texts against the
                                              reference's round N, every bench round against its bench-r1
  g9_report.py selfbench DIR ROUNDS           a reference's bench rounds must match each other
  g9_report.py toks OUT.json FILE...          median tok/s for code/prose/tool/long over FILEs (bench
                                              stdout .txt or result .json); prints "code prose tool long geo"
  g9_report.py speedgate CUR.json BASE.json PCT   exit 1 if any of code/prose/tool/long is more than PCT %
                                              below BASE (H0's medians; /dev/null = the 13 Dec targets)
  g9_report.py faster CUR.json BASE.json PCT  exit 0 if CUR's geomean is above BASE's by at least PCT % and by
                                              at least the smallest gain the rounds can tell apart from noise
  g9_report.py spread TOKS.json [PCT]         round-to-round spread of the geomean, and the rounds a PCT % gain needs
  g9_report.py selfsweep DIR ROUNDS           with a fixed nonce, every sweep round's texts must match round 1's
  g9_report.py keep KERNEL.txt|none CUR.json OFF.json REF.json OUT.json
                                              the keep rule (no minimum gain): exit 0 if the kernel bench shows a
                                              time drop beyond its own run-to-run spread and ms a step is not slower
                                              beyond the spread; with no kernel bench, ms a step must drop beyond it
  g9_report.py fasterany CUR BASE PCT         exit 0 if a prompt is PCT % faster and none PCT % slower
  g9_report.py kernel BENCH.txt OUT.md        per type/M/E: checksum off vs on, median us; exit 2 if a
                                              checksum differs or a row is missing a checksum
  g9_report.py gbs BENCH.txt TYPE             lowest GB/s for TYPE's gate_up at M=1 (10 experts), off or on
  g9_report.py table OUTDIR                   writes OUTDIR/results.md from OUTDIR/rows.tsv
  g9_report.py kbench OUTDIR                  writes OUTDIR/kbench.md from OUTDIR/kbench.tsv and kernel/*.txt (bench-only mode)

tok/s comes from the sweep JSON (prompts.NAME.decode_tps, the format coder-expert-i8/cmp_d1.py reads). Otherwise
it falls back, in order, to:
the env var TOKS_RE (a regex with named groups `name` and `tps`, applied to each line of a .txt), then JSON
fields, then lines like "code ... 90.1 tok/s". If nothing parses the value is "?", and g9_sitting.sh stops at
its first speed gate so the parser can be fixed and `g9_sitting.sh report OUTDIR` rerun.
"""
import json, math, os, re, statistics, sys

NAMES = ("code", "prose", "tool", "long")
BASELINE = {"code": 90.0, "prose": 81.0, "tool": 87.1, "long": 77.4}  # plan 0d, depth 1 forced, 13 Dec
TPS_KEY = re.compile(r"(tok.?s|tokens?_per_s|tps|decode)", re.I)


def label_of(s):
    s = str(s).lower()
    for n in NAMES:
        if re.search(r"\b" + n, s):
            return n
    return None


def from_json(obj, out, ctx=None):
    """Collect (name, tok/s) pairs: a dict whose own label field or whose parent key names a prompt, and
    a numeric field whose key looks like tok/s."""
    if isinstance(obj, dict):
        here = ctx
        for k in ("name", "prompt_name", "label", "kind", "case", "prompt_kind", "id"):
            if k in obj and isinstance(obj[k], str) and label_of(obj[k]):
                here = label_of(obj[k])
        if here:
            for k, v in obj.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and TPS_KEY.search(k) \
                        and not re.search(r"(ms|time|sec|ttft|prefill)", k, re.I):
                    out.setdefault(here, []).append(float(v))
                    break
        for k, v in obj.items():
            from_json(v, out, label_of(k) or here)
    elif isinstance(obj, list):
        for v in obj:
            from_json(v, out, ctx)


def from_text(text, out):
    rx = os.environ.get("TOKS_RE")
    if rx:
        r = re.compile(rx)
        for ln in text.splitlines():
            m = r.search(ln)
            if m and label_of(m.group("name")):
                out.setdefault(label_of(m.group("name")), []).append(float(m.group("tps")))
        return
    for ln in text.splitlines():
        n = label_of(ln)
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*tok/s", ln)
        if n and m and not re.search(r"prefill", ln, re.I):
            out.setdefault(n, []).append(float(m.group(1)))


def parse_file(path):
    out = {}
    try:
        text = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return out
    if path.endswith(".json") and not os.environ.get("TOKS_RE"):
        try:
            from_json(json.loads(text), out)
        except ValueError:
            pass
    else:
        from_text(text, out)
    return out


def geo(d):
    v = [d.get(n) for n in ("code", "prose", "tool")]
    if any(not isinstance(x, (int, float)) for x in v):
        return None
    return math.exp(sum(math.log(x) for x in v) / 3)


def fmt(x, nd=1):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "?"


def cmd_toks(args):
    outp, files = args[0], args[1:]
    per, seen = {}, {}
    # .json first; a round's .txt (the script's stdout) only adds prompts its .json did not give
    for f in sorted(files, key=lambda f: not f.endswith(".json")):
        stem = os.path.splitext(f)[0]
        got = parse_file(f)
        for n, v in got.items():
            if n in seen.setdefault(stem, set()):
                continue
            seen[stem].add(n)
            per.setdefault(n, []).append(v[0])  # one value per round and prompt
    med = {n: statistics.median(per[n]) for n in NAMES if per.get(n)}
    med["geo"] = geo(med)
    med["runs"] = {n: per.get(n, []) for n in NAMES}
    # per round, from the sweep JSON: geomean, ms a decode step, draft acceptance (prompts.NAME.steps/step_s/...)
    geos, mss, acc = [], {}, {}
    for f in sorted(f for f in files if f.endswith(".json")):
        p = load(f).get("prompts") if isinstance(load(f), dict) else None
        if not isinstance(p, dict):
            continue
        g = geo({n: p[n].get("decode_tps") for n in NAMES if isinstance(p.get(n), dict)})
        if g:
            geos.append(g)
        for n in NAMES:
            e = p.get(n) if isinstance(p.get(n), dict) else {}
            if isinstance(e.get("steps"), (int, float)) and e.get("steps") and isinstance(e.get("step_s"), (int, float)):
                mss.setdefault(n, []).append(1000.0 * e["step_s"] / e["steps"])
            if isinstance(e.get("drafted"), (int, float)) and e.get("drafted") and isinstance(e.get("accepted"), (int, float)):
                acc.setdefault(n, []).append(100.0 * e["accepted"] / e["drafted"])
    med["geo_runs"] = geos
    med["geo_sd_pct"] = 100 * statistics.stdev(geos) / statistics.mean(geos) if len(geos) >= 2 else None
    med["ms_step"] = {n: statistics.median(v) for n, v in mss.items()}
    med["accept_pct"] = {n: statistics.median(v) for n, v in acc.items()}
    med["ms_step_runs"], med["accept_runs"] = mss, acc
    json.dump(med, open(outp, "w"), indent=1)
    print(" ".join(fmt(med.get(n)) for n in NAMES + ("geo",)))


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return {}


def cmd_speedgate(args):
    cur, base, pct = load(args[0]), load(args[1]) or BASELINE, float(args[2])
    bad = False
    for n in NAMES:
        c, b = cur.get(n), base.get(n)
        if not isinstance(c, (int, float)) or not isinstance(b, (int, float)):
            print(f"{n}: not measured")
            continue
        d = 100 * (c / b - 1)
        ok = d >= -pct
        bad |= not ok
        print(f"{n}: {c:.1f} against {b:.1f} ({d:+.1f} %) {'ok' if ok else 'BELOW'}")
    sys.exit(1 if bad else 0)


Z = 1.96 + 0.84   # two-sided 95 %, power 80 %


def mdd(cur, base):
    """The smallest geomean gain, in %, that the two runs' rounds can tell from round-to-round noise, or None."""
    a, b = cur.get("geo_runs") or [], base.get("geo_runs") or []
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = (100 * statistics.stdev(a) / statistics.mean(a)) ** 2, (100 * statistics.stdev(b) / statistics.mean(b)) ** 2
    return Z * math.sqrt(va / len(a) + vb / len(b))


def cmd_faster(args):
    cur, base, pct = load(args[0]), load(args[1]), float(args[2])
    c, b = cur.get("geo"), base.get("geo")
    if not isinstance(c, (int, float)) or not isinstance(b, (int, float)):
        print("geomean not measured"); sys.exit(1)
    d = 100 * (c / b - 1)
    m = mdd(cur, base)
    bar = max(pct, m) if m is not None else pct
    print(f"geomean {c:.2f} against {b:.2f} ({d:+.2f} %); bar {bar:.2f} % "
          f"(keep bar {pct:.2f} %, smallest gain these rounds can tell {fmt(m, 2)} %)")
    sys.exit(0 if d >= bar else 1)


def cmd_spread(args):
    t, pct = load(args[0]), float(args[1]) if len(args) > 1 else 0.5
    g, sd = t.get("geo_runs") or [], t.get("geo_sd_pct")
    if sd is None:
        print(f"spread: fewer than 2 rounds with all prompts ({len(g)})"); return
    need = max(2, math.ceil(2 * (Z * sd / pct) ** 2))
    print(f"round-to-round spread of the geomean: sd {sd:.2f} % over {len(g)} rounds "
          f"({', '.join(f'{x:.2f}' for x in g)}); a {pct} % gain needs about {need} rounds a config to tell from noise; "
          f"with {len(g)} rounds the smallest it can tell is {Z * sd * math.sqrt(2 / len(g)):.2f} %")


def cmd_selfsweep(args):
    """selfsweep DIR ROUNDS: with a fixed nonce, each round's prompt texts must match round 1's."""
    d, rounds = args[0], int(args[1])
    first = load(os.path.join(d, "sweep-r1.json")).get("prompts", {})
    bad = 0
    for r in range(2, rounds + 1):
        p = load(os.path.join(d, f"sweep-r{r}.json")).get("prompts", {})
        for name, ent in first.items():
            a = ent.get("text") if isinstance(ent, dict) else ent
            b = p.get(name, {}).get("text") if isinstance(p.get(name), dict) else p.get(name)
            if a != b:
                bad += 1; print(f"sweep r{r} {name}: DIFFERS from r1 {first_diff(a, b or '')}")
    print("sweep rounds match each other" if not bad else "sweep rounds DIFFER from each other")
    sys.exit(1 if bad else 0)


def rng(v):
    return max(v) - min(v) if len(v) >= 2 else None


def kernel_proof(path):
    """Per bench row: off and on medians (us), saved = off - on, spread = the larger of the off and on rounds' ranges.
    verdict: faster (a row drops beyond its spread, none rises beyond it), slower, no change, or none (no bench)."""
    if path in ("", "none") or not os.path.exists(path):
        return {"verdict": "none"}
    rows, out, fast, slow = bench_rows(path), [], 0, 0
    for k in sorted(rows):
        d = rows[k]
        if not d["off"] or not d["on"]:
            continue
        off, on = statistics.median(d["off"]), statistics.median(d["on"])
        sp = max(x for x in (rng(d["off"]), rng(d["on"]), 0.0) if x is not None)
        saved = off - on
        fast += saved > sp
        slow += -saved > sp
        out.append({"row": f"{k[0]} M={k[1]} E={k[2]}", "off_us": off, "on_us": on, "saved_us": saved, "spread_us": sp,
                    "proven": "faster" if saved > sp else "slower" if -saved > sp else "no change"})
    v = "slower" if slow else "faster" if fast else "no change" if out else "none"
    return {"verdict": v, "rows": out, "saved_us": sum(r["saved_us"] for r in out),
            "off_us": sum(r["off_us"] for r in out), "spread_us": max((r["spread_us"] for r in out), default=None)}


def e2e_proof(cur, off, ref):
    """ms a decode step a prompt: CUR's median against OFF's, with the spread = the larger of OFF's and REF's
    round ranges. verdict: faster (a prompt drops beyond the spread, none rises beyond it), slower, no change."""
    out, fast, slow = [], 0, 0
    for n in NAMES:
        c, b = (cur.get("ms_step") or {}).get(n), (off.get("ms_step") or {}).get(n)
        if not isinstance(c, (int, float)) or not isinstance(b, (int, float)):
            continue
        sps = [x for x in (rng((off.get("ms_step_runs") or {}).get(n) or []), rng((ref.get("ms_step_runs") or {}).get(n) or [])) if x is not None]
        sp = max(sps) if sps else 0.0
        d = b - c
        fast += d > sp
        slow += -d > sp
        out.append({"prompt": n, "off_ms": b, "ms": c, "saved_ms": d, "spread_ms": sp,
                    "proven": "faster" if d > sp else "slower" if -d > sp else "no change"})
    v = "slower" if slow else "faster" if fast else "no change" if out else "not measured"
    return {"verdict": v, "prompts": out}


def cmd_keep(args):
    """keep KERNEL.txt|none CUR.json OFF.json REF.json OUT.json: Patrick's rule, 13 Dec. No minimum gain: a switch
    whose output matched is kept if it is proven faster. With a kernel bench, the bench must show a time drop beyond
    its own run-to-run spread, and ms a step must not be slower than all-off beyond the spread (the larger of
    all-off's and the reference's round ranges). With no kernel bench, ms a step must drop beyond that spread."""
    k = kernel_proof(args[0])
    e = e2e_proof(load(args[1]), load(args[2]), load(args[3]))
    if k["verdict"] == "none":
        keep, why = e["verdict"] == "faster", f"no kernel bench; ms a step {e['verdict']}"
    else:
        keep = k["verdict"] == "faster" and e["verdict"] in ("faster", "no change")
        why = f"kernel {k['verdict']}, ms a step {e['verdict']}"
    res = {"keep": keep, "why": why, "kernel": k, "e2e": e}
    json.dump(res, open(args[4], "w"), indent=1)
    if k["verdict"] != "none":
        print(f"kernel: {k['saved_us']:+.2f} us saved of {k['off_us']:.2f} us over {len(k['rows'])} bench rows "
              f"(largest row spread {fmt(k['spread_us'], 2)} us): {k['verdict']}")
        for r in k["rows"]:
            print(f"  {r['row']}: {r['off_us']:.2f} -> {r['on_us']:.2f} us ({r['saved_us']:+.2f}, spread {r['spread_us']:.2f}) {r['proven']}")
    for r in e["prompts"]:
        print(f"ms a step {r['prompt']}: {r['off_ms']:.3f} -> {r['ms']:.3f} ({r['saved_ms']:+.3f} saved, spread {r['spread_ms']:.3f}) {r['proven']}")
    print(f"{'keep' if keep else 'not kept'}: {why}")
    sys.exit(0 if keep else 1)


def score(path):
    """for picking the best form of a family: mean ms a step over the prompts (lower is better)."""
    t = load(path).get("ms_step") or {}
    v = [t[n] for n in NAMES if isinstance(t.get(n), (int, float))]
    return sum(v) / len(v) if v else float("inf")


def cmd_better(args):
    """better A.json B.json: exit 0 if A's mean ms a step is lower than B's"""
    sys.exit(0 if score(args[0]) < score(args[1]) else 1)


def cmd_fasterany(args):
    """fasterany CUR BASE PCT: exit 0 if some prompt is at least PCT % faster and none is more than PCT % slower
    (the G8 README's rule for B12)."""
    cur, base, pct = load(args[0]), load(args[1]), float(args[2])
    up, down = [], []
    for n in NAMES:
        c, b = cur.get(n), base.get(n)
        if isinstance(c, (int, float)) and isinstance(b, (int, float)):
            d = 100 * (c / b - 1)
            print(f"{n}: {d:+.2f} %")
            (up if d >= pct else down if d < -pct else []).append(n)
    sys.exit(0 if up and not down else 1)


def text_of(obj, keep):
    """The strings of a JSON document, leaving out fields that look like timings or counters."""
    if isinstance(obj, dict):
        for k in sorted(obj):
            if re.search(r"(tok.?s|tps|time|ms$|_ms|sec|ttft|elapsed|duration|speed|rate|usage|created|id$)", k, re.I):
                continue
            text_of(obj[k], keep)
    elif isinstance(obj, list):
        for v in obj:
            text_of(v, keep)
    elif isinstance(obj, str):
        keep.append(obj)


def cmd_cmp(args):
    mode = "bytes"
    if "--mode" in args:
        i = args.index("--mode"); mode = args[i + 1]; args = args[:i] + args[i + 2:]
    a, b = args
    try:
        x, y = open(a, "rb").read(), open(b, "rb").read()
    except OSError as e:
        print(f"unreadable: {e}"); sys.exit(3)
    if mode == "text":
        try:
            xa, ya = [], []
            text_of(json.loads(x), xa); text_of(json.loads(y), ya)
            x, y = "\x00".join(xa).encode(), "\x00".join(ya).encode()
        except ValueError:
            print("not JSON, compared as bytes")
    if x == y:
        print("identical"); sys.exit(0)
    i = next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))
    ctx = x[max(0, i - 40):i + 40].decode("utf-8", "replace").replace("\n", "\\n")
    print(f"DIFFERENT at byte {i} ({mode}; sizes {len(x)} and {len(y)}); context: ...{ctx}...")
    sys.exit(1)


def first_diff(a, b):
    a, b = str(a), str(b)
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    return f"from character {i} (lengths {len(a)} / {len(b)}): ref {a[i:i + 40]!r} new {b[i:i + 40]!r}"


def cmd_same(args):
    """same REFDIR NEWDIR ROUNDS [--mode bytes|text]: the gate of coder-expert-i8/cmp_d1.py. Sweep round N's
    prompts[name].text against reference round N's (the nonce holds the round); every bench round against the
    reference's bench-r1.json, entry by entry. A sweep file without "prompts" is compared whole (cmd_cmp's
    mode). Prints one line per difference, then "sweep same|DIFFERS" and "bench same|DIFFERS"; exit 1 on any."""
    mode = "bytes"
    if "--mode" in args:
        i = args.index("--mode"); mode = args[i + 1]; args = args[:i] + args[i + 2:]
    ref, new, rounds = args[0], args[1], int(args[2])
    bad = {"sweep": 0, "bench": 0}

    def whole(kind, a, b):
        x, y = open(a, "rb").read(), open(b, "rb").read()
        if mode == "text":
            try:
                xa, ya = [], []
                text_of(json.loads(x), xa); text_of(json.loads(y), ya)
                x, y = "\x00".join(xa).encode(), "\x00".join(ya).encode()
            except ValueError:
                pass
        if x != y:
            bad[kind] += 1; print(f"{kind} {os.path.basename(b)}: DIFFERS {first_diff(x.decode('utf-8', 'replace'), y.decode('utf-8', 'replace'))}")

    for r in range(1, rounds + 1):
        fr, fn = os.path.join(ref, f"sweep-r{r}.json"), os.path.join(new, f"sweep-r{r}.json")
        if not (os.path.exists(fr) and os.path.exists(fn)):
            bad["sweep"] += 1; print(f"sweep round {r}: MISSING {fr if not os.path.exists(fr) else fn}"); continue
        a, b = load(fr), load(fn)
        if isinstance(a, dict) and isinstance(a.get("prompts"), dict):
            pa, pb = a["prompts"], b.get("prompts", {}) if isinstance(b, dict) else {}
            for name, ent in pa.items():
                ta = ent.get("text") if isinstance(ent, dict) else ent
                tb = pb.get(name, {}).get("text") if isinstance(pb.get(name), dict) else pb.get(name)
                if ta != tb:
                    bad["sweep"] += 1; print(f"sweep r{r} {name}: DIFFERS {first_diff(ta, tb or '')}")
            for name in pb:
                if name not in pa:
                    bad["sweep"] += 1; print(f"sweep r{r} {name}: not in the reference")
        else:
            whole("sweep", fr, fn)
    fr = os.path.join(ref, "bench-r1.json")
    for r in range(1, rounds + 1):
        fn = os.path.join(new, f"bench-r{r}.json")
        if not (os.path.exists(fr) and os.path.exists(fn)):
            bad["bench"] += 1; print(f"bench round {r}: MISSING {fr if not os.path.exists(fr) else fn}"); continue
        a, b = load(fr), load(fn)
        if isinstance(a, dict) and a and isinstance(b, dict):
            for name in a:
                if a[name] != b.get(name):
                    bad["bench"] += 1; print(f"bench r{r} {name}: DIFFERS {first_diff(a[name], b.get(name, ''))}")
            for name in b:
                if name not in a:
                    bad["bench"] += 1; print(f"bench r{r} {name}: not in the reference")
        else:
            whole("bench", fr, fn)
    print(f"sweep {'same' if not bad['sweep'] else 'DIFFERS'}")
    print(f"bench {'same' if not bad['bench'] else 'DIFFERS'}")
    sys.exit(1 if any(bad.values()) else 0)


def cmd_selfbench(args):
    """selfbench DIR ROUNDS: a reference's bench runs must match each other (cmp_d1.py --self)."""
    d, rounds = args[0], int(args[1])
    runs = [open(os.path.join(d, f"bench-r{r}.json"), "rb").read() for r in range(1, rounds + 1)]
    js = [load(os.path.join(d, f"bench-r{r}.json")) for r in range(1, rounds + 1)]
    ok = all(j == js[0] for j in js) if all(js) else all(x == runs[0] for x in runs)
    print("bench runs match each other" if ok else "bench runs DIFFER from each other")
    sys.exit(0 if ok else 1)


BENCH = re.compile(r"(\d+) (off|on) (\S+) (\d+) (\d+) (.*)")
# Bytes of one expert's weights, for the GB/s rule on B10 (plan 0f: run B10 only if experts stay under ~450).
DIMS = {"iq2_s": (1280, 2560, 2.5), "iq3_s": (1280, 2560, 3.4375), "iq3_xxs": (1280, 2560, 3.0625),
        "iq4_nl": (2560, 640, 4.5), "q2_0": (2560, 640, 2.125)}


def bench_rows(path):
    rows = {}
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = BENCH.match(ln.strip())
        if not m:
            continue
        _, st, ty, M, E, rest = m.groups()
        d = rows.setdefault((ty, int(M), int(E)), {"off": [], "on": [], "ck": {"off": set(), "on": set()}})
        ck = re.search(r"checksum\s+(\w+)", rest)
        md = re.search(r"median\s+([\d.]+)\s*us", rest)
        d["ck"][st].add(ck.group(1) if ck else "MISSING")
        if md:
            d[st].append(float(md.group(1)))
    return rows


def cmd_kernel(args):
    rows = bench_rows(args[0])
    bad = not rows
    lines = ["| type | M | experts | checksum | off us | on us | on/off |", "|---|---|---|---|---|---|---|"]
    for k in sorted(rows):
        d = rows[k]
        same = d["ck"]["off"] == d["ck"]["on"] and len(d["ck"]["off"]) == 1 and "MISSING" not in d["ck"]["off"]
        bad |= not same
        off = statistics.median(d["off"]) if d["off"] else None
        on = statistics.median(d["on"]) if d["on"] else None
        r = on / off if off and on else None
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {'same' if same else 'DIFFERS'} | {fmt(off)} | {fmt(on)} | {fmt(r, 3)} |")
    if not rows:
        lines.append("| (no bench rows parsed) | | | | | | |")
    open(args[1], "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(2 if bad else 0)


def cmd_gbs(args):
    rows, ty = bench_rows(args[0]), args[1]
    d = rows.get((ty, 1, 10))
    if not d or ty not in DIMS:
        print("?"); return
    best = min(d["off"] + d["on"]) if d["off"] + d["on"] else None
    if not best:
        print("?"); return
    n, k, bpw = DIMS[ty]
    print(f"{10 * n * k * bpw / 8 / best / 1000:.0f}")


def cmd_table(args):
    out = args[0]
    rows = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(out, "rows.tsv"))] \
        if os.path.exists(os.path.join(out, "rows.tsv")) else []
    hdr = ["Config", "Code", "Prose", "Tool", "Long", "Geomean", "Round sd", "vs off", "ms/step c/p/t/l", "ms/step saved c/p/t/l",
           "Accept % c/p/t/l", "Kernel us saved (spread)", "Sweep cmp", "Bench cmp", "Kernel", "Peak mem", "Result", "Note"]
    off = next((load(os.path.join(out, r[0], "toks.json")) for r in rows if r[1] == "off"), {})
    if not off:   # yolo has no all-off run: compare with the reference instead
        off = next((load(os.path.join(out, r[0], "toks.json")) for r in rows if r[1] == "ref"), {})
        if off:
            hdr[hdr.index("vs off")] = "vs H0"
    lines = [f"# G9 sitting results ({os.path.basename(os.path.abspath(out))})", "",
             "Depth 1, forced chaining (RADIANCE_AQL_HOST_CHAIN=1). Median of the rounds. Every output is compared "
             "byte for byte with the depth-1 reference. Peak mem: the serving container's non-reclaimable memory (current less file LRU) against its limit.", "",
             "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr),
             "| Target (plan 0d, 13 Dec) | 90.0 | 81.0 | 87.1 | 77.4 | " + fmt(geo(BASELINE), 2) + " |" + " |" * (len(hdr) - 6)]
    for r in rows:
        label, kind, sweep, bench, kern, result, note = (r + [""] * 7)[:7]
        t = load(os.path.join(out, label, "toks.json"))
        g = t.get("geo")
        vs = "" if kind == "ref" else f"{100 * (g / off['geo'] - 1):+.1f} %" if isinstance(g, (int, float)) and isinstance(off.get("geo"), (int, float)) and kind != "off" else ""
        pk = os.path.join(out, label, "mem.peak")
        peak = open(pk).read().strip() if os.path.exists(pk) else ""
        sd = t.get("geo_sd_pct")
        ms = "/".join(fmt((t.get("ms_step") or {}).get(n)) for n in NAMES) if t.get("ms_step") else ""
        ac = "/".join(fmt((t.get("accept_pct") or {}).get(n), 0) for n in NAMES) if t.get("accept_pct") else ""
        kp = load(os.path.join(out, label, "keep.json"))
        es = {p["prompt"]: p for p in (kp.get("e2e") or {}).get("prompts", [])}
        msd = "/".join(f"{es[n]['saved_ms']:+.3f}" if n in es else "?" for n in NAMES) if es else ""
        kk = kp.get("kernel") or {}
        ks = f"{kk['saved_us']:+.2f} of {kk['off_us']:.1f} ({fmt(kk.get('spread_us'), 2)})" if kk.get("rows") else ""
        cells = [label] + [fmt(t.get(n)) for n in NAMES] + [fmt(g, 2), f"{sd:.2f} %" if isinstance(sd, (int, float)) else "",
                                                           vs, ms, msd, ac, ks, sweep, bench, kern, peak, result, note]
        lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
    for r in rows:
        if r[1] == "off":
            t = load(os.path.join(out, r[0], "toks.json"))
            if t.get("geo_sd_pct") is not None:
                sd, n = t["geo_sd_pct"], len(t.get("geo_runs") or [])
                lines += ["", "Keep rule (13 Dec): no minimum gain. A switch whose output matches is kept if its kernel bench "
                          "shows a time drop beyond the bench's own run-to-run spread and its ms a step is not slower than "
                          "all-off beyond the spread (the larger of all-off's and H0's round ranges). With no kernel bench, its "
                          "ms a step must drop beyond that spread. Kept switches stack, however small.",
                          "", f"Round sd is the round-to-round spread of the tok/s geomean, for reading. With all-off's {sd:.2f} % "
                          f"over {n} rounds, a 0.5 % tok/s difference would need about {max(2, math.ceil(2 * (Z * sd / 0.5) ** 2))} "
                          f"rounds a config to tell from noise."]
    extra = os.path.join(out, "summary.txt")
    if os.path.exists(extra):
        lines += ["", "```", open(extra).read().rstrip(), "```"]
    open(os.path.join(out, "results.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_kbench(args):
    """kbench OUTDIR: the kernel-bench-only sitting. One line a switch from OUTDIR/kbench.tsv (id, env, spec, result)
    and OUTDIR/kernel/ID.txt: checksums off against on, and the time a bench row saves against the bench's own
    run-to-run spread (the larger of the off and on rounds' ranges). Writes OUTDIR/kbench.md."""
    out = args[0]
    tsv = os.path.join(out, "kbench.tsv")
    rows = [ln.rstrip("\n").split("\t") for ln in open(tsv)] if os.path.exists(tsv) else []
    seen = {r[0] for r in rows}
    kdir = os.path.join(out, "kernel")
    for f in sorted(os.listdir(kdir)) if os.path.isdir(kdir) else []:   # a bench the sitting stopped in
        if f.endswith(".txt") and f[:-4] not in seen:
            rows.append([f[:-4], "", "", "STOPPED during this bench"])
    hdr = ["Switch", "Env", "Checksums", "Proven", "us saved of off (all rows)", "Largest row spread us", "Rows faster/slower/same", "Bench"]
    lines = [f"# G9 kernel benches only ({os.path.basename(os.path.abspath(out))})", "",
             "No server. Each switch's kernel against the off form, the same build, off then on each round. Proven faster: "
             "some bench row drops beyond the bench's own run-to-run spread (the larger of the off and on rounds' ranges) "
             "and no row rises beyond it. This is the kernel half of the keep rule; the served half (ms a step not slower "
             "than all-off) still needs a served run.", "",
             "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    detail = []
    for r in rows:
        sid, env, spec, res = (r + [""] * 4)[:4]
        kf = os.path.join(kdir, sid + ".txt")
        k = kernel_proof(kf) if res not in ("not written", "no kernel bench") else {"verdict": "none"}
        ck = {"same": "same", "DIFFERS": "DIFFERS", "FAILED": "bench failed"}.get(res, res)
        if k.get("rows"):
            n = {v: sum(x["proven"] == v for x in k["rows"]) for v in ("faster", "slower", "no change")}
            cells = [sid, env, ck, k["verdict"] if res == "same" else f"{k['verdict']} (checksum {ck})",
                     f"{k['saved_us']:+.2f} of {k['off_us']:.1f}", fmt(k.get("spread_us"), 2),
                     f"{n['faster']}/{n['slower']}/{n['no change']}", spec]
            detail += ["", f"## {sid}", "", "| row | off us | on us | saved | spread | |", "|---|---|---|---|---|---|"]
            detail += [f"| {x['row']} | {x['off_us']:.2f} | {x['on_us']:.2f} | {x['saved_us']:+.2f} | {x['spread_us']:.2f} | {x['proven']} |" for x in k["rows"]]
        else:
            cells = [sid, env, ck, "", "", "", "", spec]
        lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
    lines += detail
    extra = os.path.join(out, "summary.txt")
    if os.path.exists(extra):
        lines += ["", "```", open(extra).read().rstrip(), "```"]
    open(os.path.join(out, "kbench.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    cmds = {"cmp": cmd_cmp, "toks": cmd_toks, "speedgate": cmd_speedgate, "faster": cmd_faster,
            "kernel": cmd_kernel, "gbs": cmd_gbs, "table": cmd_table, "same": cmd_same, "selfbench": cmd_selfbench, "fasterany": cmd_fasterany,
            "spread": cmd_spread, "selfsweep": cmd_selfsweep, "keep": cmd_keep, "better": cmd_better, "kbench": cmd_kbench}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(__doc__); sys.exit(64)
    cmds[sys.argv[1]](sys.argv[2:])
