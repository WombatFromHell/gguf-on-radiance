#!/usr/bin/env python3
"""CPU-only census of dual-issue (VOPD) opportunities in the served gg_gemv_kernel instances (isa/dis.txt).
Legality rules, found with llvm-mc -mcpu=gfx1201: the two destinations differ in parity; the two src0 VGPRs differ mod 4; the two
vsrc1 VGPRs differ mod 4. Eligible: v_mul/add/sub/subrev/fmac/max/min_f32, v_mov_b32, v_cndmask_b32, v_add_nc_u32, v_lshlrev_b32, v_and_b32 (the X/Y opcode sets).
Per kernel: eligible instructions, adjacent independent eligible pairs, of those legal as allocated, and pairs found in a window of W
(reordering allowed, dependencies respected) legal as allocated / legal if registers were free to choose."""
import re,sys,collections
ELIG={"v_mul_f32","v_add_f32","v_sub_f32","v_subrev_f32","v_fmac_f32","v_max_f32","v_min_f32","v_mov_b32","v_cndmask_b32","v_add_nc_u32","v_lshlrev_b32","v_and_b32"}
W=int(sys.argv[2]) if len(sys.argv)>2 else 8
vg=re.compile(r"^v(\d+)$")
def reg(x):
    m=vg.match(x); return int(m[1]) if m else None
def parse(l):
    m=re.match(r"\s+(v_\w+?)(?:_e32|_e64)?\s+(.*?)(?:\s*//.*)?$",l)
    if not m: return None
    return m[1],[o.strip() for o in m[2].split(",")]
def ok_pair(a,b):
    (da,sa),(db,sb)=a,b
    if da is None or db is None or da%2==db%2: return False
    s0a,s0b=sa[0],sb[0]
    if s0a is not None and s0b is not None and s0a%4==s0b%4: return False
    s1a,s1b=sa[1] if len(sa)>1 else None,sb[1] if len(sb)>1 else None
    if s1a is not None and s1b is not None and s1a%4==s1b%4: return False
    return True
tot=collections.Counter(); per={}
cur=None; seq=[]
def flush():
    global seq,cur
    if cur is None: return
    c=collections.Counter(); n=len(seq)
    for i,t in enumerate(seq):
        op=t[0]
        if op not in ELIG: continue
        c["elig"]+=1
    # adjacent
    def dep(a,b):  # b depends on a / WAW
        return (a[1] is not None and (a[1] in b[4] or a[1]==b[1])) or (b[1] is not None and b[1] in a[4])
    for i in range(n-1):
        a,b=seq[i],seq[i+1]
        if a[0] in ELIG and b[0] in ELIG and not dep(a,b):
            c["adj_indep"]+=1
            if ok_pair((a[1],[a[5],a[6]]),(b[1],[b[5],b[6]])): c["adj_legal"]+=1
    used=set()
    for i in range(n):
        a=seq[i]
        if i in used or a[0] not in ELIG: continue
        for j in range(i+1,min(n,i+1+W)):
            b=seq[j]
            if j in used or b[0] not in ELIG or dep(a,b): continue
            # b must also not conflict with instructions between i and j that it would hop over
            if any(dep(seq[k],b) or dep(b,seq[k]) for k in range(i+1,j)): continue
            used|={i,j}; c["win_pairs"]+=1
            if ok_pair((a[1],[a[5],a[6]]),(b[1],[b[5],b[6]])): c["win_legal"]+=1
            break
    per[cur]=(n,c); tot.update(c); tot["instr"]+=n
    seq=[];cur=None
sym=re.compile(r"^[0-9a-f]{16} <(_ZN12_GLOBAL__N_114gg_gemv_kernel.*|_ZN12_GLOBAL__N_116gg_gemv_x_kernel.*)>:")
anysym=re.compile(r"^[0-9a-f]{16} <")
for l in open(sys.argv[1]):
    if anysym.match(l):
        flush()
        m=sym.match(l)
        if m: cur=m[1]
        continue
    if cur is None: continue
    p=parse(l)
    if not p: 
        seq.append(("other",None,[],[],set(),None,None)); continue
    op,o=p
    d=reg(o[0]) if o else None
    srcs=set(reg(x) for x in o[1:] if reg(x) is not None)
    s0=reg(o[1]) if len(o)>1 else None; s1=reg(o[2]) if len(o)>2 else None
    if op in ("v_fmac_f32",): srcs.add(d)
    seq.append((op,d,o,None,srcs,s0,s1))
flush()
print("kernel instances:",len(per))
for k in ("instr","elig","adj_indep","adj_legal","win_pairs","win_legal"): print(f"{k:10s} {tot[k]}")
big=sorted(per.items(),key=lambda kv:-kv[1][1]["win_pairs"])[:4]
for k,(n,c) in big: print(k[:90],n,dict(c))
