"""Registers, LDS and spills of the q4g kernels as compiled, and whether two builds hold the same instructions.
   python3 -I tools/concurrency/kernel_resources.py DIR_A [DIR_B]
DIR is a folder of files that tools/concurrency/kernel_resources.sh writes for one build: NAME.elf (a gfx1201 code
object), NAME.elf.notes (llvm-readelf --notes) and NAME.elf.dis (llvm-objdump -d). For each code object it prints the
kernel families' VGPR, SGPR and spill ranges and the int8 expert kernels' VGPRs with the waves a SIMD they allow
(1536 wave32 VGPRs a SIMD, allocated in 24s, at most 16 waves: what the gfx1201 compiler reports). With DIR_B it also
compares every kernel the two builds share, instruction by instruction, with pc-relative offsets masked."""
import hashlib, os, re, subprocess, sys

FIELDS = ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size",
          "group_segment_fixed_size")

def kernels(notes):
    ks, cur = [], None
    for line in open(notes):
        if line.startswith("  - .args:"):
            cur = {}; ks.append(cur)
        m = re.match(r"\s+\.(name|%s):\s+(\S+)" % "|".join(FIELDS), line)
        if m and cur is not None: cur[m.group(1)] = m.group(2)
    names = subprocess.run(["c++filt"], input="\n".join(k.get("name", "?") for k in ks), capture_output=True,
                           text=True).stdout.split("\n")
    for k, d in zip(ks, names): k["demangled"] = d.replace("(anonymous namespace)::", "")
    return ks

def waves(v):
    return min(16, 1536 // (-(-v // 24) * 24)) if v else 0

def instrs(dis):
    out, cur = {}, None
    for line in open(dis):
        m = re.match(r"^(?:[0-9a-f]+ )?<(\S+)>:", line)
        if m: cur = m.group(1); out[cur] = []; continue
        if cur and line.strip():
            s = line.split("//")[0].strip()
            if re.match(r"s_(add|addc|sub|subb)_(u|i)32|s_getpc|s_add_co|s_add_nc", s): s = re.sub(r"0x[0-9a-f]+", "K", s)
            if s.startswith(("s_branch", "s_cbranch")): s = re.sub(r"-?\b\d+\b$", "N", s)
            out[cur].append(re.sub(r"<[^>]*>", "", s))
    return {k: hashlib.sha1("\n".join(v).encode()).hexdigest() for k, v in out.items()}

def report(d):
    for f in sorted(x for x in os.listdir(d) if x.endswith(".elf")):
        ks = kernels(os.path.join(d, f + ".notes"))
        print(f"== {d}/{f}: {len(ks)} kernels, {sum(int(k.get('vgpr_spill_count', 0)) > 0 or int(k.get('private_segment_fixed_size', 0)) > 0 for k in ks)} with spills or scratch")
        fam = {}
        for k in ks:
            n = re.sub(r"[<(].*", "", k["demangled"]).replace("void ", "")
            fam.setdefault(n, []).append(k)
        for n, v in sorted(fam.items()):
            vg = [int(k["vgpr_count"]) for k in v]; sg = [int(k["sgpr_count"]) for k in v]
            print(f"  {n:28s} {len(v):4d}  vgpr {min(vg)}-{max(vg)}  sgpr <= {max(sg)}  static lds <= "
                  f"{max(int(k['group_segment_fixed_size']) for k in v)}")
        i8 = {}
        for k in ks:
            m = re.search(r"gg_i8_kernel<(\d+), (\w+), (\d+)>", k["demangled"])
            if m: i8[(int(m.group(1)), m.group(2), int(m.group(3)))] = int(k["vgpr_count"])
        if i8:
            print("  int8 expert kernels (type, chain, form): vgpr and waves a SIMD, passes of 2 rows -> of 4 (QUAD)")
            for t in sorted(i8):
                if t[2] & 256: continue
                q = (t[0], t[1], t[2] | 256)
                print(f"    {t}  {i8[t]} ({waves(i8[t])})" + (f" -> {i8[q]} ({waves(i8[q])})" if q in i8 else ""))

def main():
    if len(sys.argv) < 2: print(__doc__); return 1
    for d in sys.argv[1:]: report(d)
    if len(sys.argv) > 2:
        a, b = sys.argv[1], sys.argv[2]
        for f in sorted(x for x in os.listdir(a) if x.endswith(".elf") and os.path.exists(os.path.join(b, x))):
            x, y = instrs(os.path.join(a, f + ".dis")), instrs(os.path.join(b, f + ".dis"))
            c = [k for k in x if k in y]; dif = [k for k in c if x[k] != y[k]]
            print(f"== {f}: {len(c)} kernels in both builds, {len(dif)} with other instructions; only in {b}: {len(set(y) - set(x))}")
            for k in dif[:10]: print("   ", k)
    return 0

if __name__ == "__main__":
    sys.exit(main())
