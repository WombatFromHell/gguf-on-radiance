"""python3 -I tests/spill_count.py K.s : SGPR spill count and v_readlane/v_writelane count per gg_gemv_kernel / gg_i8_kernel instantiation."""
import re, sys
L = open(sys.argv[1]).read()
funcs = {}; cur = None
for ln in L.split("\n"):
    m = re.match(r"^(_Z\w+):", ln)
    if m: cur = m[1]; funcs[cur] = []; continue
    if cur and ln.startswith(".Lfunc_end"): cur = None; continue
    if cur: funcs[cur].append(ln)
meta = {}
for blk in re.split(r"\n  - ", L.split("amdhsa.kernels:")[-1]):
    n = re.search(r"\.symbol:\s+['\"]?(\S+?)\.kd", blk); s = re.search(r"\.sgpr_spill_count:\s+(\d+)", blk); v = re.search(r"\.vgpr_count:\s+(\d+)", blk)
    if n and s: meta[n[1].strip("'\"")] = (int(s[1]), int(v[1]) if v else 0)
tot = {"moe": [0, 0, 0], "plain": [0, 0, 0]}
for n, b in sorted(funcs.items()):
    if "gg_gemv_kernel" not in n and "gg_i8_kernel" not in n: continue
    k = "moe" if ("Lb1E" in n or "gg_i8_kernel" in n) else "plain"
    rl = sum("v_readlane" in l for l in b); wl = sum("v_writelane" in l for l in b)
    sp = meta.get(n, (0, 0))[0]
    tot[k][0] += sp; tot[k][1] += rl + wl; tot[k][2] += 1
    print(f"{k:5s} spill {sp:3d} lane-ops {rl + wl:4d} vgpr {meta.get(n, (0, 0))[1]:3d} {re.sub(r'^_ZN12_GLOBAL__N_', '', n)[:80]}")
for k, (sp, ln, c) in tot.items(): print(f"{k}: {c} kernels, mean spill {sp / max(c, 1):.1f}, mean lane-ops {ln / max(c, 1):.1f}")
