"""python3 -I tests/mtp_sweep_report.py SWEEP_DIR: the table of an MTP depth sweep (tests/mtp_sweep.sh)."""
import glob, json, math, statistics as st, sys
d = sys.argv[1]; R = {}
for f in sorted(glob.glob(d + "/*-r*.json")):
    j = json.load(open(f)); R.setdefault(j["config"], []).append(j)
ref = {(j["run"], p): v["text"] for j in R.get("A", []) for p, v in j["prompts"].items()}
P = ("code", "prose", "tool", "long")
print(f"{'cfg':3s} {'prompt':5s} {'tok/s median (min-max)':26s} {'ms/step':>8s} {'acc/draft':>10s} {'tok/step':>8s} {'ttft s':>7s} {'headroom':>9s} {'same as A':>10s}")
geo = {}
for c in sorted(R):
    med = []
    for p in P:
        v = [j["prompts"][p] for j in R[c] if p in j["prompts"]]
        if not v: continue
        t = [x["decode_tps"] for x in v]; m = st.median(t)
        if p != "long": med.append(m)
        steps = sum(x["steps"] for x in v); sec = sum(x["step_s"] for x in v); dr = sum(x["drafted"] for x in v); ac = sum(x["accepted"] for x in v); tk = sum(x["tokens"] for x in v)
        same = sum(x["text"] == ref.get((j["run"], p)) for j, x in ((j, j["prompts"][p]) for j in R[c] if p in j["prompts"]))
        print(f"{c:3s} {p:5s} {m:6.1f} ({min(t):5.1f}-{max(t):5.1f}) {'':8s} {1000*sec/max(steps,1):8.1f} {ac/dr if dr else 0:10.0%} {tk/max(steps,1):8.2f} {st.median(x['ttft_s'] for x in v):7.2f} {min(x['headroom_mib'] for x in v):7.0f}Mi {same}/{len(v)}")
    geo[c] = math.exp(sum(map(math.log, med)) / len(med)) if med else 0
print("\ngeomean of code/prose/tool medians (tok/s):", {c: round(g, 1) for c, g in geo.items()})
