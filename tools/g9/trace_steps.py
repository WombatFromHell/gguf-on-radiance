"""Per-step launch gaps from a rocprofv3 --kernel-trace CSV (Coder decode).
   python3 -I trace_steps.py KERNEL_TRACE.csv [STEPS=60] [MARK=lmhead]
Steps are cut at each kernel whose name contains MARK (once a decode step). The default, lmhead, picks the
lm_head GEMM: the kernel whose long calls (at least half its longest) run at least STEPS + 1 times
with the longest median; only those long calls cut.
   python3 -I trace_steps.py KERNEL_TRACE.csv list     prints each kernel's calls and median us, longest first.
Prints, a step (median of the last STEPS): kernels, busy us, span us, gap us, and kernels/time under 5 and 15 us."""
import csv, sys, statistics as st, collections, re


def kname(n, width=120):
    """The kernel's own name with its template arguments: no return type, no parameter list, and
    "(anonymous namespace)::" dropped, so anonymous-namespace kernels keep their names."""
    n = n.replace("(anonymous namespace)::", "").strip()
    n = re.sub(r"^(void|static)\s+", "", n)
    depth = 0
    for i, ch in enumerate(n):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth <= 0 and i > 0:
            n = n[:i]
            break
    return n.strip()[:width]


path = sys.argv[1]
rows = []
with open(path, newline="") as f:
    for r in csv.DictReader(f):
        rows.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), kname(r["Kernel_Name"])))
rows.sort()
times = collections.defaultdict(list)
for s, e, n in rows:
    times[n].append((e - s) / 1e3)
if len(sys.argv) > 2 and sys.argv[2] == "list":
    for n, v in sorted(times.items(), key=lambda kv: -st.median(kv[1]))[:80]:
        print(f"{len(v):7d} calls {st.median(v):9.2f} us median  {n}")
    sys.exit(0)
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 60
mark = sys.argv[3] if len(sys.argv) > 3 else "lmhead"
if mark == "lmhead":
    # A name's long calls (at least half its longest): the lm_head GEMM may share a template with
    # shorter dense rows, so only its long calls mark a step.
    cand = []
    for n, v in times.items():
        lo = max(v) / 2
        big = [x for x in v if x >= lo]
        if len(big) >= steps + 1:
            cand.append((st.median(big), n, lo, len(big)))
    if not cand:
        sys.exit(f"no kernel runs {steps + 1} times; lower STEPS")
    us, mark, lo, nb = max(cand)
    print(f"cut at: {mark} ({nb} calls of {lo:.0f} us or more, {us:.0f} us median)")
    cuts = [i for i, r in enumerate(rows) if r[2] == mark and (r[1] - r[0]) / 1e3 >= lo]
else:
    cuts = [i for i, r in enumerate(rows) if mark in r[2]]
if len(cuts) < steps + 1:
    sys.exit(f"only {len(cuts)} '{mark}' kernels; lower STEPS or change MARK (see: trace_steps.py CSV list)")
cuts = cuts[-steps - 1:]
agg = collections.defaultdict(lambda: [0, 0.0]); per = []
for a, b in zip(cuts, cuts[1:]):
    w = rows[a + 1:b + 1]
    busy = sum(e - s for s, e, _ in w) / 1e3
    span = (w[-1][1] - rows[a][1]) / 1e3
    gaps = [max(0, w[i][0] - (w[i - 1][1] if i else rows[a][1])) / 1e3 for i in range(len(w))]
    d = [(e - s) / 1e3 for s, e, _ in w]
    per.append((len(w), busy, span, sum(gaps), sum(1 for x in d if x < 5), sum(x for x in d if x < 5),
                sum(1 for x in d if x < 15), sum(x for x in d if x < 15), st.median(gaps)))
    for (s, e, n) in w:
        agg[n][0] += 1; agg[n][1] += (e - s) / 1e3
med = lambda i: st.median(p[i] for p in per)
print(f"{steps} steps (median a step): {med(0):.0f} kernels, busy {med(1):.0f} us, span {med(2):.0f} us, "
      f"gaps {med(3):.0f} us (median gap {med(8):.2f} us)")
print(f"  under 5 us: {med(4):.0f} kernels, {med(5):.0f} us busy;  under 15 us: {med(6):.0f} kernels, {med(7):.0f} us busy")
print(f"  slowest step span {max(p[2] for p in per):.0f} us, fastest {min(p[2] for p in per):.0f} us")
for k, (c, us) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:40]:
    print(f"  {us/steps:8.1f} us {c/steps:6.1f} calls {us/c:7.2f} us/call  {k}")
