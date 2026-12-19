import csv, sys, re, statistics as st, collections
def kname(n, w=70):
    n = n.replace("(anonymous namespace)::", "").strip(); n = re.sub(r"^(void|static)\s+", "", n)
    d = 0
    for i, ch in enumerate(n):
        if ch == "<": d += 1
        elif ch == ">": d -= 1
        elif ch == "(" and d <= 0 and i > 0: n = n[:i]; break
    return n.strip()[:w]
path, steps = sys.argv[1], int(sys.argv[2])
rows = []
with open(path, newline="") as f:
    for r in csv.DictReader(f): rows.append((int(r["End_Timestamp"]), int(r["Start_Timestamp"]), kname(r["Kernel_Name"])))
rows.sort()
times = collections.defaultdict(list)
for e, s, n in rows: times[n].append((e - s) / 1e3)
cand = []
for n, v in times.items():
    lo = max(v) / 2; big = [x for x in v if x >= lo]
    if len(big) >= steps + 1: cand.append((st.median(big), n, lo))
_, mark, lo = max(cand)
cuts = [i for i, r in enumerate(rows) if r[2] == mark and (r[0] - r[1]) / 1e3 >= lo][-steps - 1:]
pair = collections.defaultdict(lambda: [0, 0.0]); hist = collections.Counter(); spans = []; idles = []; busy = []; pos = collections.defaultdict(float)
for a, b in zip(cuts, cuts[1:]):
    prev = rows[a][0]; t0 = prev; idle = 0; pn = rows[a][2]; segs = rows[a + 1:b + 1]
    for e, s, n in segs:
        g = (s - prev) / 1e3
        if g > 0:
            idle += g; pair[(pn, n)][0] += 1; pair[(pn, n)][1] += g
            hist["<1us" if g < 1 else "1-3us" if g < 3 else "3-10us" if g < 10 else "10-50us" if g < 50 else ">=50us"] += 1
            pos[int(10 * (s - t0) / (rows[b][0] - t0))] += g
        if e > prev: prev = e; pn = n
    spans.append((rows[b][0] - t0) / 1e3); idles.append(idle)
S = st.median(spans); I = st.median(idles)
print(f"{steps} steps: median span {S:.0f} us, idle {I:.0f} us ({100*I/S:.1f}%), busy-union {S-I:.0f} us")
print("gap size histogram (count/step, total us/step):")
tot = collections.defaultdict(float)
for (p, n), (c, t) in pair.items(): pass
print({k: round(v / steps, 1) for k, v in hist.items()})
print("idle by tenth of the step (us/step):", [round(pos[i] / steps) for i in range(10)])
print("top (previous -> next) gaps: count/step, total us/step, mean us")
for (p, n), (c, t) in sorted(pair.items(), key=lambda kv: -kv[1][1])[:16]:
    print(f"  {t/steps:6.1f} {c/steps:6.1f} {t/c:6.2f}  {p}  ->  {n}")
u = sum(t for (p, n), (c, t) in pair.items() if "R4dUnchained" in p or "R4dUnchained" in n)
uc = sum(c for (p, n), (c, t) in pair.items() if "R4dUnchained" in p or "R4dUnchained" in n)
big = sum(t for (p, n), (c, t) in pair.items() if t / c > 20)
print(f"gaps next to an R4dUnchained kernel: {uc/steps:.0f}/step, {u/steps:.0f} us/step; gaps over 20 us mean: {big/steps:.0f} us/step; rest {I-u/steps-big/steps:.0f}")
print("R4dUnchained calls/step:", round(sum(1 for r in rows[cuts[0]:cuts[-1]] if 'R4dUnchained' in r[2]) / steps))
