"""Per-step launch gaps from a rocprofv3 --kernel-trace CSV (Coder decode).
   python3 -I trace_steps.py KERNEL_TRACE.csv [STEPS=60] [MARK=logits]
Steps are cut at each kernel whose name contains MARK (once a decode step: the lm_head GEMM).
Prints, a step (median of the last STEPS): kernels, busy us, span us, gap us, and kernels/time under 5 and 15 us."""
import csv, sys, statistics as st, collections, re
path = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 60
mark = sys.argv[3] if len(sys.argv) > 3 else "logits"
rows = []
with open(path, newline="") as f:
    for r in csv.DictReader(f):
        rows.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]))
rows.sort()
cuts = [i for i, r in enumerate(rows) if mark in r[2]]
if len(cuts) < steps + 1: sys.exit(f"only {len(cuts)} '{mark}' kernels; lower STEPS or change MARK")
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
        k = re.sub(r"\(.*", "", n)[:90]; agg[k][0] += 1; agg[k][1] += (e - s) / 1e3
med = lambda i: st.median(p[i] for p in per)
print(f"{steps} steps (median a step): {med(0):.0f} kernels, busy {med(1):.0f} us, span {med(2):.0f} us, "
      f"gaps {med(3):.0f} us (median gap {med(8):.2f} us)")
print(f"  under 5 us: {med(4):.0f} kernels, {med(5):.0f} us busy;  under 15 us: {med(6):.0f} kernels, {med(7):.0f} us busy")
print(f"  slowest step span {max(p[2] for p in per):.0f} us, fastest {min(p[2] for p in per):.0f} us")
for k, (c, us) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:40]:
    print(f"  {us/steps:8.1f} us {c/steps:6.1f} calls {us/c:7.2f} us/call  {k}")
