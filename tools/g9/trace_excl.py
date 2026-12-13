"""Each kernel's own share of a decode step, from a rocprofv3 --kernel-trace CSV (Coder decode, chained launches).
   python3 -I trace_excl.py KERNEL_TRACE.csv [STEPS=60] [MARK=lmhead] [TOP=45]
With chained launches a kernel starts before the one ahead of it ends and waits, so its Start-to-End time includes
that wait and a step's durations add up to more than the step (T1: 33.5 ms in 20.3 ms). Here each kernel gets only
its own time: from the later of its start and the end of the last kernel to finish before it, to its own end. A
step's own times then add up to its span less the time no kernel runs (idle).
Steps are cut as tools/g9/trace_steps.py cuts them: MARK=lmhead (the default) picks the lm_head GEMM by itself (the
kernel whose long calls run once a step, with the longest median) and prints its choice; any other MARK cuts at
kernels whose name contains it. Names keep their template arguments, as in trace_steps.py.
Prints, a step (median over the last STEPS steps): span, idle, own time summed, then own time by family (the name
before its first '<' or '_' pair, e.g. hc_up, gg_i8, gg_gemv) and by kernel name, with calls a step and own us a call.
Reads the CSV only; no GPU."""
import csv, sys, re, statistics as st, collections


def kname(n, width=120):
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


path = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 60
mark = sys.argv[3] if len(sys.argv) > 3 else "lmhead"
top = int(sys.argv[4]) if len(sys.argv) > 4 else 45
rows = []
with open(path, newline="") as f:
    for r in csv.DictReader(f):
        rows.append((int(r["End_Timestamp"]), int(r["Start_Timestamp"]), kname(r["Kernel_Name"])))
rows.sort()                                          # by end time
times = collections.defaultdict(list)
for e, s, n in rows: times[n].append((e - s) / 1e3)
if mark == "lmhead":
    cand = []
    for n, v in times.items():
        lo = max(v) / 2; big = [x for x in v if x >= lo]
        if len(big) >= steps + 1: cand.append((st.median(big), n, lo, len(big)))
    if not cand: sys.exit(f"no kernel runs {steps + 1} times; lower STEPS")
    us, mark, lo, nb = max(cand)
    print(f"cut at: {mark} ({nb} calls of {lo:.0f} us or more, {us:.0f} us median)")
    cuts = [i for i, r in enumerate(rows) if r[2] == mark and (r[0] - r[1]) / 1e3 >= lo]
else:
    cuts = [i for i, r in enumerate(rows) if mark in r[2]]
if len(cuts) < steps + 1: sys.exit(f"only {len(cuts)} cut kernels for '{mark}'; lower STEPS or change MARK")
cuts = cuts[-steps - 1:]
agg = collections.defaultdict(lambda: [0, 0.0, 0.0]); fam = collections.defaultdict(float)
spans, idles, nk = [], [], []
for a, b in zip(cuts, cuts[1:]):
    prev = rows[a][0]; idle = 0.0
    for e, s, n in rows[a + 1:b + 1]:
        own = max(0, e - max(prev, s)) / 1e3
        idle += max(0, s - prev) / 1e3
        agg[n][0] += 1; agg[n][1] += own; agg[n][2] += (e - s) / 1e3; fam[family(n)] += own
        prev = max(prev, e)
    spans.append((rows[b][0] - rows[a][0]) / 1e3); idles.append(idle); nk.append(b - a)
span = st.median(spans)
own_tot = sum(v[1] for v in agg.values()) / steps
dur_tot = sum(v[2] for v in agg.values()) / steps
print(f"{steps} steps, median a step: span {span:.0f} us, {st.median(nk):.0f} kernels, idle {st.median(idles):.0f} us")
print(f"own time {own_tot:.0f} us a step (mean); durations sum to {dur_tot:.0f} us")
print("by family (own us a step, share of span):")
for k, us in sorted(fam.items(), key=lambda kv: -kv[1])[:20]:
    print(f"  {us/steps:8.1f} us {100*us/steps/span:5.1f} %  {k}")
print("by kernel (own us a step, share, calls a step, own us a call, duration us a call):")
for k, (c, us, du) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:top]:
    print(f"  {us/steps:8.1f} us {100*us/steps/span:5.1f} %  {c/steps:6.1f}  {us/c:7.2f}  {du/c:7.2f}  {k}")
