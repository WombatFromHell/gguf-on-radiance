"""Where the drafter's time goes: each kernel's own time a decode step at depth 0, 1 and 2, from rocprofv3
--kernel-trace CSVs of the same build (D0 in DRAFT-COST-PLAN.md).
   python3 -I trace_diff.py d0=TRACE0.csv d1=TRACE1.csv [d2=TRACE2.csv] [d3=TRACE3.csv] [STEPS=60]
Steps are cut and own time counted exactly as tools/g9/trace_excl.py does (own time: from the later of a kernel's
start and the end of the last kernel before it, to its own end), so the columns add up to each step's busy time.
Prints, per label: span and idle a step; then by family and by kernel, own us a step at each depth and the
differences d1-d0 (what one draft costs) and d2-d1 (what a third verify row and a second draft cost) and d3-d2 (a fourth row and third draft), largest first.
A kernel absent at depth 0 is marked "draft only" (the MTP block's own kernels and the draft head show this way).
Reads the CSVs only; no GPU."""
import csv, sys, re, statistics as st, collections


def kname(n, width=110):
    n = n.replace("(anonymous namespace)::", "").strip()
    n = re.sub(r"^(void|static)\s+", "", n)
    depth = 0
    for i, ch in enumerate(n):
        if ch == "<": depth += 1
        elif ch == ">": depth -= 1
        elif ch == "(" and depth <= 0 and i > 0:
            n = n[:i]; break
    return n.strip()[:width]


def family(n):
    b = n.split("<")[0].split("::")[-1]
    return "_".join(b.split("_")[:2])


def own_times(path, steps):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append((int(r["End_Timestamp"]), int(r["Start_Timestamp"]), kname(r["Kernel_Name"])))
    rows.sort()
    times = collections.defaultdict(list)
    for e, s, n in rows: times[n].append((e - s) / 1e3)
    cand = []
    for n, v in times.items():                      # the lm_head GEMM: long calls once a step, longest median
        lo = max(v) / 2; big = [x for x in v if x >= lo]
        if len(big) >= steps + 1: cand.append((st.median(big), n, lo))
    if not cand: sys.exit(f"{path}: no kernel runs {steps + 1} times; lower STEPS")
    _, mark, lo = max(cand)
    allc = [i for i, r in enumerate(rows) if r[2] == mark and (r[0] - r[1]) / 1e3 >= lo]; tail = allc[-(4 * steps):]; m0 = max(0, len(tail) // 2 - steps // 2); cuts = tail[m0:m0 + steps + 1]
    agg = collections.defaultdict(float); calls = collections.defaultdict(int); spans, idles = [], []
    for a, b in zip(cuts, cuts[1:]):
        prev = rows[a][0]; idle = 0.0
        for e, s, n in rows[a + 1:b + 1]:
            agg[n] += max(0, e - max(prev, s)) / 1e3; calls[n] += 1
            idle += max(0, s - prev) / 1e3; prev = max(prev, e)
        spans.append((rows[b][0] - rows[a][0]) / 1e3); idles.append(idle)
    n = len(cuts) - 1
    return mark, st.median(spans), st.median(idles), {k: v / n for k, v in agg.items()}, {k: c / n for k, c in calls.items()}


args = [a for a in sys.argv[1:] if "=" in a]
steps = next((int(a) for a in sys.argv[1:] if a.isdigit()), 60)
runs = {}
for a in args:
    lab, p = a.split("=", 1); runs[lab] = own_times(p, steps)
labs = list(runs)
for lab in labs:
    mark, span, idle, own, _ = runs[lab]
    print(f"{lab}: span {span:.0f} us a step, idle {idle:.0f} us, own {sum(own.values()):.0f} us; cut at {mark[:60]}")


def table(key):
    tot = {lab: collections.defaultdict(float) for lab in labs}
    for lab in labs:
        for k, us in runs[lab][3].items(): tot[lab][key(k)] += us
    names = set().union(*[set(t) for t in tot.values()])
    def d(n, a, b): return tot[b].get(n, 0.0) - tot[a].get(n, 0.0) if a in tot and b in tot else 0.0
    order = sorted(names, key=lambda n: -max(d(n, "d0", "d1"), d(n, "d1", "d2"), d(n, "d2", "d3")))
    hdr = "".join(f"{l:>9}" for l in labs) + ("   d1-d0" if "d1" in tot else "") + ("   d2-d1" if "d2" in tot else "") + ("   d3-d2" if "d3" in tot else "")
    print(hdr + "  name")
    for n in order:
        line = "".join(f"{tot[l].get(n, 0.0):9.1f}" for l in labs)
        if "d1" in tot and "d0" in tot: line += f"{d(n, 'd0', 'd1'):+9.1f}"
        if "d2" in tot and "d1" in tot: line += f"{d(n, 'd1', 'd2'):+9.1f}"
        if "d3" in tot and "d2" in tot: line += f"{d(n, 'd2', 'd3'):+9.1f}"
        tag = "  draft only" if "d0" in tot and n not in tot["d0"] else ""
        if abs(d(n, "d0", "d1")) >= 2 or abs(d(n, "d1", "d2")) >= 2 or abs(d(n, "d2", "d3")) >= 2 or tag:
            print(f"{line}  {n}{tag}")


print("\nby family, own us a step (rows changing by 2 us or more, or draft only):")
table(family)
print("\nby kernel:")
table(lambda k: k)
