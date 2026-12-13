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
  g9_report.py regs-extract LIB.so DIR / regs-read DIR OUT.json / regs-table NEW.json OLD.json OUT.md: the regs mode
  g9_report.py kbench OUTDIR                  writes OUTDIR/kbench.md from OUTDIR/kbench.tsv and kernel/*.txt (bench-only mode)

tok/s comes from the sweep JSON (prompts.NAME.decode_tps, the format coder-expert-i8/cmp_d1.py reads). Otherwise
it falls back, in order, to:
the env var TOKS_RE (a regex with named groups `name` and `tps`, applied to each line of a .txt), then JSON
fields, then lines like "code ... 90.1 tok/s". If nothing parses the value is "?", and g9_sitting.sh stops at
its first speed gate so the parser can be fixed and `g9_sitting.sh report OUTDIR` rerun.
"""
import json, math, os, re, statistics, struct, sys, zlib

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


# ---- regs: register and occupancy read-out from the built q4g_kernels library (no GPU) ----------------------------
# The plugin's device code sits in the .so's .hip_fatbin section as clang offload bundles, plain or compressed
# ("CCOB"). Each bundle holds one code object a target; the gfx1201 one is an ELF whose NT_AMDGPU_METADATA note is
# msgpack with every kernel's VGPR, SGPR, spill, LDS and scratch counts.
BUNDLE, CCOB = b"__CLANG_OFFLOAD_BUNDLE__", b"CCOB"


def _elf_sections(b):
    """(name, type, offset, size) of an ELF64 little-endian file's sections."""
    if b[:4] != b"\x7fELF" or b[4] != 2 or b[5] != 1:
        raise ValueError("not an ELF64 little-endian file")
    shoff, = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3A)
    secs = [struct.unpack_from("<IIQQQQ", b, shoff + i * shentsize) for i in range(shnum)]
    stroff = secs[shstrndx][4] if shnum else 0
    out = []
    for nm, ty, _fl, _ad, off, sz in secs:
        e = b.index(b"\0", stroff + nm)
        out.append((b[stroff + nm:e].decode("ascii", "replace"), ty, off, sz))
    return out


def _zstd(data):
    try:
        from compression import zstd   # Python 3.14
        return zstd.decompress(data)
    except ImportError:
        pass
    import shutil
    import subprocess
    if shutil.which("zstd"):
        return subprocess.run(["zstd", "-dcq"], input=data, stdout=subprocess.PIPE, check=True).stdout
    return None


def _bundles(blob):
    """Split a fatbin blob into its bundles: (kind, bytes). kind is plain or ccob."""
    out, i = [], 0
    while True:
        p, c = blob.find(BUNDLE, i), blob.find(CCOB, i)
        cand = [x for x in (p, c) if x >= 0]
        if not cand:
            return out
        j = min(cand)
        if j == p:
            n, = struct.unpack_from("<Q", blob, j + 24)
            end, k = j + 32, j + 32
            for _ in range(n):
                off, sz, idl = struct.unpack_from("<QQQ", blob, k)
                k += 24 + idl
                end = max(end, j + off + sz)
            out.append(("plain", blob[j:end]))
            i = end
        else:
            ver, = struct.unpack_from("<H", blob, j + 4)
            if ver == 1:   # no total size: up to the next bundle
                nxt = [x for x in (blob.find(BUNDLE, j + 4), blob.find(CCOB, j + 4)) if x >= 0]
                end = min(nxt) if nxt else len(blob)
            elif ver == 2:
                end = j + struct.unpack_from("<I", blob, j + 8)[0]
            else:
                end = j + struct.unpack_from("<Q", blob, j + 8)[0]
            out.append(("ccob", blob[j:end]))
            i = end


def _ccob_open(b):
    """A compressed bundle's plain bytes, or None when it is zstd and no zstd decoder is on this machine."""
    ver, meth = struct.unpack_from("<HH", b, 4)
    hdr = {1: 20, 2: 24}.get(ver, 32)
    data = b[hdr:]
    if meth == 0:
        return zlib.decompress(data)
    if meth == 1:
        return _zstd(data)
    raise ValueError(f"compressed bundle with method {meth}")


def _plain_entries(b):
    n, = struct.unpack_from("<Q", b, 24)
    k, out = 32, []
    for _ in range(n):
        off, sz, idl = struct.unpack_from("<QQQ", b, k)
        tid = b[k + 24:k + 24 + idl].decode("ascii", "replace")
        k += 24 + idl
        out.append((tid, b[off:off + sz]))
    return out


def cmd_regs_extract(args):
    """regs-extract LIB.so DIR [TARGET]: write DIR/co-N.elf for every TARGET (gfx1201) code object in LIB's bundles.
    A zstd bundle this machine can't open goes to DIR/need-N.bin; exit 3 if any did (open them in the SDK image)."""
    so, d = args[0], args[1]
    tgt = args[2] if len(args) > 2 else "gfx1201"
    os.makedirs(d, exist_ok=True)
    b = open(so, "rb").read()
    secs = {n: (o, s) for n, _t, o, s in _elf_sections(b)}
    blob = b[secs[".hip_fatbin"][0]:][:secs[".hip_fatbin"][1]] if ".hip_fatbin" in secs else b
    nco = nneed = 0
    for n, (kind, bb) in enumerate(_bundles(blob)):
        if kind == "ccob":
            plain = _ccob_open(bb)
            if plain is None:
                open(os.path.join(d, f"need-{n}.bin"), "wb").write(bb); nneed += 1
                continue
            bb = plain
        for tid, co in _plain_entries(bb):
            if tgt in tid and co[:4] == b"\x7fELF":
                open(os.path.join(d, f"co-{n}.elf"), "wb").write(co); nco += 1
    print(f"{so}: {nco} {tgt} code objects, {nneed} compressed bundles left for the SDK image"
          f"{' (no .hip_fatbin section: scanned the whole file)' if '.hip_fatbin' not in secs else ''}")
    sys.exit(3 if nneed else (0 if nco else 2))


def _mp(b, i):
    """A small msgpack reader: (value, next index)."""
    c = b[i]
    if c <= 0x7F: return c, i + 1
    if c >= 0xE0: return c - 256, i + 1
    if 0x80 <= c <= 0x8F: return _mp_map(b, i + 1, c & 15)
    if 0x90 <= c <= 0x9F: return _mp_arr(b, i + 1, c & 15)
    if 0xA0 <= c <= 0xBF: n = c & 31; return b[i + 1:i + 1 + n].decode("utf-8", "replace"), i + 1 + n
    if c == 0xC0: return None, i + 1
    if c in (0xC2, 0xC3): return c == 0xC3, i + 1
    fx = {0xCC: "B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q", 0xD0: "b", 0xD1: ">h", 0xD2: ">i", 0xD3: ">q", 0xCA: ">f", 0xCB: ">d"}
    if c in fx:
        f = fx[c]; return struct.unpack_from(f, b, i + 1)[0], i + 1 + struct.calcsize(f)
    ln = {0xD9: ">B", 0xDA: ">H", 0xDB: ">I", 0xC4: ">B", 0xC5: ">H", 0xC6: ">I"}
    if c in ln:
        f = ln[c]; n = struct.unpack_from(f, b, i + 1)[0]; j = i + 1 + struct.calcsize(f)
        v = b[j:j + n]; return (v.decode("utf-8", "replace") if c >= 0xD9 else v), j + n
    if c in (0xDC, 0xDD):
        f = ">H" if c == 0xDC else ">I"; n = struct.unpack_from(f, b, i + 1)[0]; return _mp_arr(b, i + 1 + struct.calcsize(f), n)
    if c in (0xDE, 0xDF):
        f = ">H" if c == 0xDE else ">I"; n = struct.unpack_from(f, b, i + 1)[0]; return _mp_map(b, i + 1 + struct.calcsize(f), n)
    raise ValueError(f"msgpack byte {c:#x} at {i}")


def _mp_arr(b, i, n):
    out = []
    for _ in range(n):
        v, i = _mp(b, i); out.append(v)
    return out, i


def _mp_map(b, i, n):
    out = {}
    for _ in range(n):
        k, i = _mp(b, i); v, i = _mp(b, i); out[k] = v
    return out, i


def _co_kernels(path):
    b = open(path, "rb").read()
    for _n, ty, off, sz in _elf_sections(b):
        if ty != 7:   # SHT_NOTE
            continue
        k = off
        while k + 12 <= off + sz:
            nsz, dsz, nty = struct.unpack_from("<III", b, k)
            name = b[k + 12:k + 12 + nsz].rstrip(b"\0")
            d0 = k + 12 + ((nsz + 3) & ~3)
            if name == b"AMDGPU" and nty == 32:
                md, _ = _mp(b, d0)
                return md.get("amdhsa.kernels", [])
            k = d0 + ((dsz + 3) & ~3)
    return []


KEYS = [".vgpr_count", ".sgpr_count", ".vgpr_spill_count", ".sgpr_spill_count", ".group_segment_fixed_size",
        ".private_segment_fixed_size", ".max_flat_workgroup_size", ".wavefront_size", ".uses_dynamic_stack"]


def cmd_regs_read(args):
    """regs-read DIR OUT.json: every kernel's resource counts from DIR/co-*.elf, keyed by its symbol."""
    d, out, ks = args[0], args[1], {}
    for f in sorted(os.listdir(d)):
        if f.startswith("co-") and f.endswith(".elf"):
            for k in _co_kernels(os.path.join(d, f)):
                nm = k.get(".name") or (k.get(".symbol") or "").removesuffix(".kd")
                ks[nm] = {x: k.get(x) for x in KEYS}
    json.dump(ks, open(out, "w"), indent=1, sort_keys=True)
    print(f"{len(ks)} kernels from {d}")
    sys.exit(0 if ks else 2)


# Itanium-mangled template arguments, enough for these kernels' names (ints, bools, plain and nested class names).
def _src_name(s, i):
    j = i
    while s[j].isdigit():
        j += 1
    n = int(s[i:j]); return s[j:j + n], j + n


def _mtype(s, i):
    c = s[i]
    if c.isdigit():
        nm, j = _src_name(s, i)
        if j < len(s) and s[j] == "I":
            a, j = _margs(s, j); nm += "<" + ",".join(a) + ">"
        return nm, j
    if c in "PRKVO":
        t, j = _mtype(s, i + 1); return c + t, j
    if c == "N":
        j, parts = i + 1, []
        while s[j] != "E":
            if s[j] == "I":
                a, j = _margs(s, j); parts[-1] += "<" + ",".join(a) + ">"
            else:
                t, j = _mtype(s, j); parts.append(t)
        return "::".join(parts), j + 1
    if c == "S":
        if s[i + 1] == "t":
            t, j = _mtype(s, i + 2); return "std::" + t, j
        if s[i + 1] in "abiosd":
            return s[i:i + 2], i + 2
        k = s.index("_", i); return s[i:k + 1], k + 1   # S_ or S<id>_: a substitution
    if c == "D":
        m = re.match(r"DF\d+[b_]?", s[i:])
        if m: return m.group(0), i + len(m.group(0))
        return s[i:i + 2], i + 2
    if c == "u":
        return _src_name(s, i + 1)
    if c.islower():
        return c, i + 1
    raise ValueError(f"mangled type at {i}: {s[i:i + 8]}")


def _marg(s, i):
    if s[i] == "L":
        t, j = _mtype(s, i + 1)
        k = s.index("E", j); v = s[j:k]
        if t == "b": v = "true" if v == "1" else "false"
        elif v.startswith("n"): v = "-" + v[1:]
        return v, k + 1
    if s[i] == "J":
        j, a = i + 1, []
        while s[j] != "E":
            x, j = _marg(s, j); a.append(x)
        return "{" + ",".join(a) + "}", j + 1
    return _mtype(s, i)


def _margs(s, i):
    j, a = i + 1, []
    while s[j] != "E":
        x, j = _marg(s, j); a.append(x)
    return a, j + 1


def kname(m):
    """(template name, [args]) of a mangled kernel name, or (m, None) if it isn't one this reader knows."""
    try:
        if not m.startswith("_Z"):
            return m, None
        i = 2
        if m[i] == "N":
            i += 1; nm = None
            while m[i] != "E":
                if m[i] == "I":
                    a, i = _margs(m, i)
                    if m[i] == "E": return nm, a
                else:
                    nm, i = _src_name(m, i)
            return nm, []
        nm, i = _src_name(m, i)
        if i < len(m) and m[i] == "I":
            a, _ = _margs(m, i); return nm, a
        return nm, []
    except (ValueError, IndexError):
        return m, None


GGTY = {"0": "q4_K", "1": "iq4_xs", "2": "iq2_s", "3": "iq3_s", "4": "q2_0", "5": "iq4_nl", "6": "iq3_xxs", "7": "f32", "8": "iq2_s sb2"}
UP, DOWN, DENSE = {"2", "3", "6", "8"}, {"4", "5"}, {"0", "1", "5"}


def _set(i, v):
    return lambda a: a[:i] + [v] + a[i + 1:]


def _plus(v):
    return lambda a: a + [v]


def _orbit(i, bit):
    return lambda a: a[:i] + [str(int(a[i]) | bit)] + a[i + 1:]


# switch -> rules (off template, {arg index: allowed values}, on template, off args -> on args). The forms are the
# template arguments g9-stack's launch code picks (q4g_kernels.hip: gg_i8_kernel's OPT bits kI8Early 1, kI8Tri 8,
# kI8Silu 16, kI8Nt 32; gg_gemv_kernel's PF bits 1 early, 2 next; gg_gemv_x_kernel's XF 1 regroup, 2 silu, 3 act,
# 4 pair, 8 NT; type 8 is iq2_s in sb2 super-blocks).
REGS_RULES = {
    "B2-1": [("gg_i8_kernel", {0: UP, 2: {"0"}}, "gg_i8_kernel", _set(2, "1"))],
    "B1": [("gg_i8_kernel", {0: DOWN, 2: {"0"}}, "gg_i8_kernel", _set(2, "8"))],
    "B2-2": [("gg_i8_kernel", {0: UP, 2: {"0"}}, "gg_i8_kernel", _set(2, "2"))],
    "B2-W": [("gg_i8_kernel", {0: UP, 2: {"0"}}, "gg_i8_kernel", _set(2, "4"))],
    "B6.early": [("gg_gemv_kernel", {0: DENSE, 2: {"false"}, 5: {"0"}}, "gg_gemv_kernel", _set(5, "1"))],
    "B6.next": [("gg_gemv_kernel", {0: DENSE, 2: {"false"}, 5: {"0"}}, "gg_gemv_kernel", _set(5, "2"))],
    "B6.both": [("gg_gemv_kernel", {0: DENSE, 2: {"false"}, 5: {"0"}}, "gg_gemv_kernel", _set(5, "3"))],
    "B6.early.iq4": [("gg_gemv_kernel", {0: {"1", "5"}, 2: {"false"}, 5: {"0"}}, "gg_gemv_kernel", _set(5, "1"))],
    "B6.next.iq4": [("gg_gemv_kernel", {0: {"1", "5"}, 2: {"false"}, 5: {"0"}}, "gg_gemv_kernel", _set(5, "2"))],
    "B6.both.iq4": [("gg_gemv_kernel", {0: {"1", "5"}, 2: {"false"}, 5: {"0"}}, "gg_gemv_kernel", _set(5, "3"))],
    "B14.r2": [("gg_gemv_kernel", {0: {"5"}, 1: {"1"}, 2: {"false"}, 5: {"0"}}, "gg_gemv_kernel", _set(1, "2"))],
    "B14.r3": [("gg_gemv_kernel", {0: {"5"}, 1: {"1"}, 2: {"false"}, 5: {"0"}}, "gg_gemv_kernel", _set(1, "3"))],
    "B5": [("gg_gemv_kernel", {2: {"false"}, 5: {"0"}}, "gg_gemv_x_kernel", _plus("1"))],
    "B3": [("gg_i8_kernel", {0: DOWN, 2: {"0"}}, "gg_i8_kernel", _set(2, "16")),
           ("gg_gemv_kernel", {2: {"true"}, 5: {"0"}}, "gg_gemv_x_kernel", _plus("2"))],
    "B4": [("gg_gemv_kernel", {2: {"false"}, 5: {"0"}}, "gg_gemv_x_kernel", _plus("3"))],
    "B13": [("gg_gemv_kernel", {2: {"false"}, 5: {"0"}}, "gg_gemv_x_kernel", _plus("4"))],
    "B8.moe": [("gg_i8_kernel", {2: {"0", "1"}}, "gg_i8_kernel", _orbit(2, 32))],
    "B8.dense": [("gg_gemv_kernel", {2: {"false"}, 5: {"0"}}, "gg_gemv_x_kernel", _plus("8"))],
    "B10": [("gg_i8_kernel", {0: {"2"}}, "gg_i8_kernel", _set(0, "8"))],
    # G11 (plan 0o): B19's hold forms are OPT bits 6-7 on the gate_up forms; B18, C1 and SGB are kernels of their own.
    "B19.h1": [("gg_i8_kernel", {0: UP, 2: {"0", "4"}}, "gg_i8_kernel", _orbit(2, 64))],
    "B19.h2": [("gg_i8_kernel", {0: UP, 2: {"0", "4"}}, "gg_i8_kernel", _orbit(2, 128))],
    "B19.h3": [("gg_i8_kernel", {0: UP, 2: {"0", "4"}}, "gg_i8_kernel", _orbit(2, 192))],
    "B18": [("gg_gemv_kernel", {0: DENSE, 1: {"1"}, 2: {"false"}, 3: {"t"}, 5: {"0"}}, "gg_gemv_w4_kernel", lambda a: [a[0], a[4]])],
    "C1": [("gg_i8_kernel", {2: {"0", "4", "8", "16", "24"}}, "gg_i8_cu_kernel", lambda a: a)],
    "SGB.1": [("gg_wm_kernel", {}, "gg_wm_sgb_kernel", _plus("1"))],
    "SGB.2": [("gg_wm_kernel", {}, "gg_wm_sgb_kernel", _plus("2"))],
    # HC (q4g_hc.hip): the off forms are libr4d's, not in this library, so HC.0 lists its copied forms as they are;
    # HC.1 is kernel A's <HCP, PER> = <4, 10> preload; HC.2 is the fused grid, one row a group size RG 1..8.
    "HC.0": [(k, {0: {"0"}}, k, lambda a: a) for k in ("q4g_hc_read_a_kernel", "q4g_hc_read_aw_kernel")],
    "HC.1": [(k, {0: {"0"}}, k, lambda a: ["4", "10"] + a[2:]) for k in ("q4g_hc_read_a_kernel", "q4g_hc_read_aw_kernel")],
    "HC.2": [(k, {0: {"0"}}, "q4g_hc_read_fused_kernel", (lambda rg, wr: lambda a: [str(rg), "false", "4", "10", a[2], wr])(rg, wr))
             for k, wr in (("q4g_hc_read_a_kernel", "false"), ("q4g_hc_read_aw_kernel", "true")) for rg in range(1, 9)],
}
REGS_GUESS = {   # the planner's guesses, 13 Dec, for checking against the build
    "B2-2": "about 123-154 VGPRs (README), fewer waves a SIMD", "B2-W": "about 123-154 VGPRs (README), fewer waves a SIMD",
    "B6.early": "q4_K from 64 to 99 VGPRs", "B6.next": "q4_K from 64 to 99 VGPRs", "B6.both": "q4_K from 64 to 99 VGPRs",
    "B3": "20 to 25 more registers", "B5": "20 to 25 more registers",
    "B10": "a quarter of the waves a SIMD lost", "B1": "fills idle lanes (no register claim)",
    "B6.early.iq4": "iq4_xs 88 to 71 VGPRs", "B6.next.iq4": "iq4_xs 88 to 69 VGPRs", "B6.both.iq4": "iq4_xs 88 to 81 VGPRs",
    "B14.r2": "fills idle lanes like B1", "B14.r3": "fills idle lanes like B1",
    "B19.h1": "a few more VGPRs (6 scales)", "B19.h2": "about 16 more VGPRs", "B19.h3": "about 48 more VGPRs",
    "HC.0": "Radiance's 82-83 (A), 82-83 (AW)", "HC.1": "A 96-97, AW 111-112", "HC.2": "fused 92-150, no scratch",
    "B18": "same VGPRs, twice the blocks", "C1": "same VGPRs, CU mode", "SGB.1": "VGPRs within a few", "SGB.2": "VGPRs within a few",
}
VGPR_FILES = ((1536, 24, "192 KB"), (1024, 16, "128 KB"))   # wave32 VGPRs a lane and allocation granule (LLVM's gfx11/12)
MAX_WAVES, LDS_WGP, SIMD_WGP = 16, 65536, 4


def waves_vgpr(v, total, gran):
    if not isinstance(v, int) or v <= 0:
        return MAX_WAVES
    return min(MAX_WAVES, total // (-(-v // gran) * gran))


def waves_lds(k):
    lds, wg = k.get(".group_segment_fixed_size") or 0, k.get(".max_flat_workgroup_size") or 256
    if not lds:
        return MAX_WAVES
    return min(MAX_WAVES, (LDS_WGP // lds) * -(-wg // (k.get(".wavefront_size") or 32)) // SIMD_WGP)


def waves(k, f):
    return min(waves_vgpr(k.get(".vgpr_count"), *VGPR_FILES[f][:2]), waves_lds(k))


def _klabel(t, a):
    if a and a[0] in GGTY and t.startswith("gg_"):
        a = [GGTY[a[0]]] + a[1:]
    a = ["u16" if x == "t" else x for x in a]
    return f"{t}<{', '.join(a)}>"


def _arrow(a, b):
    a = "?" if a is None else a; b = "?" if b is None else b
    return f"{a}" if a == b else f"{a} → {b}"


def cmd_regs_table(args):
    """regs-table NEW.json OLD.json|none OUT.md [SWITCH ...]: per switch, its off and on kernel forms in the new build
    side by side (VGPRs, waves a SIMD, SGPRs, spills, LDS, scratch), and the off form's VGPRs in the old build."""
    new = load(args[0]); old = load(args[1]) if args[1] != "none" else {}
    want = args[3:] or list(REGS_RULES)
    parsed = {m: kname(m) for m in new}
    by = {}
    for m, (t, a) in parsed.items():
        if a is not None:
            by[(t, tuple(a))] = m
    oldby = {}
    for m in old:
        t, a = kname(m)
        if a is not None:
            oldby[(t, tuple(a))] = m
    unk = sorted(m for m, (_t, a) in parsed.items() if a is None)
    L = ["# G9 registers and occupancy (no GPU)", "",
         f"From the built library's code-object notes: {len(new)} kernels in the new build"
         + (f", {len(old)} in the old" if old else "") + ". Waves a SIMD is the lower of the VGPR limit and the LDS "
         "limit (64 KB a WGP, the kernel's launch bound as its block), at most 16 (wave32). RDNA4's register file size "
         "is not in the notes, so the VGPR limit is given for a 192 KB file (1536 a lane, granule 24) and a 128 KB one "
         "(1024, granule 16). A form the launch code never picks is not in the build and is not listed.", "",
         "| Switch | Forms found | VGPRs off → on (largest) | Waves a SIMD 192 KB / 128 KB (lowest) | Spills on | Planner's guess |",
         "|---|---|---|---|---|---|"]
    detail = []
    for sw in want:
        rows = []
        miss = 0
        for ot, cond, nt, fn in REGS_RULES.get(sw, []):
            for (t, a), m in sorted(by.items()):
                if t != ot or any(a[i] not in v for i, v in cond.items() if i < len(a)) or any(i >= len(a) for i in cond):
                    continue
                on = by.get((nt, tuple(fn(list(a)))))
                if not on:
                    miss += 1; continue
                rows.append((t, list(a), new[m], nt, kname(on)[1], new[on], old.get(oldby.get((t, a), ""), None)))
        if not rows:
            L.append(f"| {sw} | none{f' (off forms with no on form: {miss})' if miss else ''} | | | | {REGS_GUESS.get(sw, '')} |")
            continue
        vo = max(r[2].get(".vgpr_count") or 0 for r in rows); vn = max(r[5].get(".vgpr_count") or 0 for r in rows)
        w = [(min(waves(r[2], f) for r in rows), min(waves(r[5], f) for r in rows)) for f in (0, 1)]
        sp = sum((r[5].get(".vgpr_spill_count") or 0) + (r[5].get(".sgpr_spill_count") or 0) for r in rows)
        L.append(f"| {sw} | {len(rows)} | {_arrow(vo, vn)} | {_arrow(w[0][0], w[0][1])} / {_arrow(w[1][0], w[1][1])} | {sp} | {REGS_GUESS.get(sw, '')} |")
        detail += ["", f"## {sw}" + (f" (planner: {REGS_GUESS[sw]})" if sw in REGS_GUESS else ""), "",
                   "| Off form | On form | VGPRs | Waves 192 KB | Waves 128 KB | SGPRs | Spills v/s | LDS B | Scratch B | Old build off VGPRs |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
        for t, a, ko, nt, an, kn, ok in rows:
            g = lambda k, x: k.get(x)
            detail.append("| " + " | ".join(c.replace("|", "/") for c in [
                _klabel(t, a), _klabel(nt, an), _arrow(g(ko, ".vgpr_count"), g(kn, ".vgpr_count")),
                _arrow(waves(ko, 0), waves(kn, 0)), _arrow(waves(ko, 1), waves(kn, 1)),
                _arrow(g(ko, ".sgpr_count"), g(kn, ".sgpr_count")),
                _arrow(f"{g(ko, '.vgpr_spill_count') or 0}/{g(ko, '.sgpr_spill_count') or 0}", f"{g(kn, '.vgpr_spill_count') or 0}/{g(kn, '.sgpr_spill_count') or 0}"),
                _arrow(g(ko, ".group_segment_fixed_size"), g(kn, ".group_segment_fixed_size")),
                _arrow(g(ko, ".private_segment_fixed_size"), g(kn, ".private_segment_fixed_size")),
                str(ok.get(".vgpr_count")) if ok else "not in the old build"]) + " |")
        if miss:
            detail.append(f"\nOff forms with no on form in the build (the launch code picks none for them): {miss}.")
    L += ["", "B7 (n-gram table, host side), B12 (draft window) and the drafter have no kernel of their own."]
    L += detail
    if unk:
        L += ["", f"{len(unk)} kernel names this reader couldn't split into template arguments (listed in the JSON)."]
    open(args[2], "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    cmds = {"cmp": cmd_cmp, "toks": cmd_toks, "speedgate": cmd_speedgate, "faster": cmd_faster,
            "kernel": cmd_kernel, "gbs": cmd_gbs, "table": cmd_table, "same": cmd_same, "selfbench": cmd_selfbench, "fasterany": cmd_fasterany,
            "spread": cmd_spread, "selfsweep": cmd_selfsweep, "keep": cmd_keep, "better": cmd_better, "kbench": cmd_kbench,
            "regs-extract": cmd_regs_extract, "regs-read": cmd_regs_read, "regs-table": cmd_regs_table}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(__doc__); sys.exit(64)
    cmds[sys.argv[1]](sys.argv[2:])
