"""Expert overlap between the verify rows of one step, from a serve log run with RADIANCE_DEBUG_ROUTING=1.
   python3 -I routing_overlap.py SERVE_LOG [TOP_K=10]
Reads Radiance's lines "routing layer L step S: U experts of N used, ..." and, per layer, the median U over the
log's steps. At depth 0 a step routes one token, so U is the top-k. At depth 1 a step routes two rows; if they
picked no expert in common U is 2 x top-k, so overlap = 2 x top-k - U (and 3 x top-k - U at depth 2). Experts both
rows use are what D4 (read once for both rows) could save. Prints per layer and the mean; nothing if the log has
no routing lines (then the trunk's GGUF router does not report, and D4's overlap needs another way)."""
import re, sys, statistics as st, collections
log, k = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10
per = collections.defaultdict(list)
pat = re.compile(r"routing layer (\d+) step (\d+): (\d+) experts of (\d+) used")
for line in open(log, errors="replace"):
    m = pat.search(line)
    if m: per[int(m.group(1))].append(int(m.group(3)))
if not per: sys.exit("no routing lines in the log")
med = {l: st.median(v) for l, v in sorted(per.items())}
mean_u = st.mean(med.values())
rows = round(mean_u / k) if mean_u > 1.2 * k else 1
print(f"{len(per)} layers, {sum(map(len, per.values()))} lines; median experts used a step, mean over layers {mean_u:.1f}")
if rows > 1:
    ov = rows * k - mean_u
    print(f"about {rows} rows a step: {ov:.1f} of {rows * k} expert reads are shared ({100 * ov / (rows * k):.0f} %)")
for l, u in med.items():
    print(f"  layer {l:3d}: {u:6.1f} used, {len(per[l])} steps")
