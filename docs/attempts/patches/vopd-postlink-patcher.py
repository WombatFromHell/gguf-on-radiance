#!/usr/bin/env python3
"""Post-link VOPD pairing for q4g_kernels.so (lever 6, step 1). Two adjacent 4-byte VALU instructions and one VOPD dual are both 8 bytes, so a legal,
independent adjacent pair is rewritten IN PLACE: no layout change, same arithmetic (each op is the same IEEE op on the same inputs; only the issue slot is shared).
  vopd_patch.py IN.so OUT.so DISASM_DIR     (DISASM_DIR holds bN.elf, the unbundled code objects, and writes bN.dis if missing)
Legality: assembler (llvm-mc gfx1201) is the authority; the bank rules only pre-filter. No pair across a branch target, none with a literal, none with vcc/exec use."""
import re,sys,os,subprocess,collections,struct
src,dst,wd=sys.argv[1:4]
MC="/opt/rocm/llvm/bin/llvm-mc"; OD="/opt/rocm/llvm/bin/llvm-objdump"
ELIG={"v_mul_f32","v_add_f32","v_sub_f32","v_subrev_f32","v_fmac_f32","v_max_f32","v_min_f32","v_mov_b32","v_add_nc_u32","v_lshlrev_b32","v_and_b32"}
line=re.compile(r"^\t(\S+)\s*(.*?)\s*// ([0-9A-F]{12}): ([0-9A-F ]+)")
vr=re.compile(r"^v(\d+)$")
def v(x):
    m=vr.match(x); return int(m[1]) if m else None
data=bytearray(open(src,"rb").read()); stats=collections.Counter(); cache={}
def section(elf):
    out=subprocess.run(["/opt/rocm/llvm/bin/llvm-readelf","-S","-W",elf],capture_output=True,text=True).stdout
    m=re.search(r"\.text\s+PROGBITS\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)",out); return int(m[1],16),int(m[2],16)
for bi in range(3):
    elf=f"{wd}/b{bi}.elf"; dis=f"{wd}/b{bi}.dis"
    if not os.path.exists(elf): continue
    if not os.path.exists(dis): open(dis,"w").write(subprocess.run([OD,"-d","--mcpu=gfx1201",elf],capture_output=True,text=True).stdout)
    eb=open(elf,"rb").read(); base=data.find(eb[:65536]); 
    assert base>=0 and data[base:base+len(eb)]==eb, f"b{bi} not found verbatim in .so"
    vma,off=section(elf)
    ins=[]; targets=set()
    for l in open(dis):
        m=line.match(l)
        if not m: 
            if l.startswith("0") and "<" in l: ins.append(None)       # symbol start: breaks adjacency
            continue
        mn,ops,addr,hexw=m[1],m[2],int(m[3],16),m[4].split()
        if mn.startswith(("s_cbranch","s_branch")) and re.fullmatch(r"-?\d+",ops.strip()): targets.add(addr+4+4*int(ops.strip()))
        ins.append((mn,ops,addr,hexw))
    cands=[]; i=0
    while i<len(ins)-1:
        a,b=ins[i],ins[i+1]; i+=1
        if a is None or b is None: continue
        ok=True; parts=[]
        for t in (a,b):
            mn,ops,addr,hexw=t
            if not mn.endswith("_e32") or len(hexw)!=1 or mn[:-4] not in ELIG: ok=False;break
            o=[x.strip() for x in ops.split(",")]
            if any(x in ("vcc","vcc_lo","exec","exec_lo","m0") or x.startswith(("0x","-","|")) for x in o[1:]): ok=False;break
            parts.append((mn[:-4],o))
        if not ok or b[2]!=a[2]+4 or b[2] in targets: continue
        (ma,oa),(mb,ob)=parts; da,db=v(oa[0]),v(ob[0])
        if da is None or db is None or da%2==db%2 or da==db: continue
        if oa[0] in ob[1:] or ob[0] in oa[1:]: continue
        if ma=="v_fmac_f32" and oa[0] in ob[1:]: continue
        s0a,s0b=v(oa[1]) if len(oa)>1 else None, v(ob[1]) if len(ob)>1 else None
        s1a,s1b=v(oa[2]) if len(oa)>2 else None, v(ob[2]) if len(ob)>2 else None
        if s0a is not None and s0b is not None and s0a%4==s0b%4: continue
        if s1a is not None and s1b is not None and s1a%4==s1b%4: continue
        cands.append((a,b,f"{ma.replace('v_','v_dual_',1)} {', '.join(oa)} :: {mb.replace('v_','v_dual_',1)} {', '.join(ob)}"))
        i+=1                                   # greedy: the pair consumes both
    # assembler verdicts, one batch, one line per candidate; errors carry the line number
    texts=sorted({c[2] for c in cands if c[2] not in cache})
    if texts:
        open(f"{wd}/pairs{bi}.s","w").write("\n".join(texts)+"\n")
        r=subprocess.run([MC,"-triple=amdgcn","-mcpu=gfx1201","-show-encoding",f"{wd}/pairs{bi}.s"],capture_output=True,text=True)
        bad={int(m[1]) for m in re.finditer(r":(\d+):\d+: error",r.stderr)}
        enc=re.findall(r"encoding: \[([0-9a-fx,]+)\]",r.stdout)
        good=[k for k in range(1,len(texts)+1) if k not in bad]; assert len(good)==len(enc),(len(good),len(enc),len(bad))
        for k,e in zip(good,enc): cache[texts[k-1]]=bytes(int(x,16) for x in e.split(","))
        for k in bad: cache[texts[k-1]]=None
    n=0
    for a,b,t in cands:
        e=cache[t]
        if e is None or len(e)!=8: stats["rejected"]+=1; continue
        fo=base+off+(a[2]-vma)
        old=bytes.fromhex("".join(w[i:i+2] for w in [a[3][0]] for i in (6,4,2,0)))+bytes.fromhex("".join(w[i:i+2] for w in [b[3][0]] for i in (6,4,2,0)))
        assert bytes(data[fo:fo+8])==old,(hex(a[2]),data[fo:fo+8].hex(),old.hex())
        data[fo:fo+8]=e; n+=1
    stats[f"b{bi}_paired"]=n; stats[f"b{bi}_candidates"]=len(cands)
open(dst,"wb").write(data); os.chmod(dst,0o755)
print(dict(stats))
