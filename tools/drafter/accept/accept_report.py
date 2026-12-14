"""accept_report.py OUT [REF_DIR]: medians per config and prompt, and whether each output matches config R's
(same run index) and, given REF_DIR (an mtp_sweep result directory, e.g. the H0 reference), that run's text."""
import glob, json, math, os, statistics, sys
out = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else None
runs = {}
for p in sorted(glob.glob(os.path.join(out, "*-r*.json"))):
    d = json.load(open(p)); runs.setdefault(d["config"], {})[d["run"]] = d["prompts"]
refs = {}
if ref:
    for p in glob.glob(os.path.join(ref, "*-r*.json")):
        d = json.load(open(p)); refs[str(d["run"])] = d["prompts"]
STD = ("code", "prose", "tool", "long")
base = {}
for cfg in sorted(runs, key=lambda c: (c != "R", c)):
    rr = runs[cfg]; names = list(next(iter(rr.values())))
    line = [f"{cfg:5s}"]; gm = []
    for n in names:
        tps = statistics.median(r[n]["decode_tps"] for r in rr.values() if n in r)
        steps = sum(r[n]["steps"] for r in rr.values() if n in r) or 1
        tok = sum(r[n]["tokens"] for r in rr.values() if n in r)
        dr = sum(r[n]["drafted"] for r in rr.values() if n in r); ac = sum(r[n]["accepted"] for r in rr.values() if n in r)
        same = all(r[n]["text"] == runs.get("R", {}).get(i, {}).get(n, {}).get("text") for i, r in rr.items() if n in r)
        sref = "" if not refs else (" =H0" if all(r[n]["text"] == refs.get(i, {}).get(n, {}).get("text") for i, r in rr.items() if n in r and n in STD) else " !H0") if n in STD else ""
        if cfg == "R": base[n] = tps
        rel = f" ({100*(tps/base[n]-1):+.1f}%)" if cfg != "R" and n in base else ""
        line.append(f"{n} {tps:.1f}{rel} tok/step {tok/steps:.2f} acc {ac/max(dr,1):.0%}{'' if same else ' !R'}{sref}")
        if n in STD: gm.append(tps)
    if len(gm) == len(STD): line.append(f"geomean(4) {math.exp(sum(map(math.log, gm))/len(gm)):.2f}")
    print("  ".join(line))
print("!R: an output differs from config R's in the same run; !H0: differs from the reference run's text.")
