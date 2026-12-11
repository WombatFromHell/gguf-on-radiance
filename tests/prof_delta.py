"""Per-op device time per step from a profile-ops log (RADIANCE_PROFILE_EVERY=1): the last dump minus the one
STEPS dumps earlier (counters are cumulative). python3 -I tests/prof_delta.py LOG [STEPS=40] [FILTER]"""
import re, sys, collections
log = open(sys.argv[1], errors="replace").read().split("\n")
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 40
flt = sys.argv[3] if len(sys.argv) > 3 else ""
heads = [i for i, l in enumerate(log) if l.lstrip().startswith("calls") and "total ms" in l]
def table(h):
    t = {}
    for l in log[h + 1:]:
        m = re.match(r"\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(dev|host)\s+\S+\s+[\d.]+\s+(\S+)\s+(.*?)(\s+#\d+ .*)?$", l)
        if not m: break
        key = (m.group(5), m.group(6), m.group(7) or "")
        t[key] = (int(m.group(1)), float(m.group(2)))
    return t
a, b = table(heads[-1 - steps]), table(heads[-1])
agg = collections.defaultdict(lambda: [0, 0.0])
for k, (c, ms) in b.items():
    c0, ms0 = a.get(k, (0, 0.0))
    if c > c0:
        geo = re.sub(r"\s+", " ", k[1])
        kk = (k[0], re.search(r"type=(\w+)", geo).group(1) if "type=" in geo else "", re.search(r"N=(\d+) K=(\d+)", geo).group(0) if "N=" in geo else "")
        agg[kk][0] += c - c0; agg[kk][1] += ms - ms0
tot = sum(v[1] for v in agg.values())
print(f"{steps} steps, {tot/steps:.2f} ms op time a step")
for k, (c, ms) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
    if flt in k[0]:
        print(f"  {ms/steps:6.3f} ms {c/steps:6.1f} calls {1000*ms/c:7.1f} us  {k[0]} {k[1]} {k[2]}")
