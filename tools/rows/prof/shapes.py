import csv,sys,re,statistics as st,collections
def kname(n,w=70):
    n=n.replace("(anonymous namespace)::","").strip(); n=re.sub(r"^(void|static)\s+","",n); d=0
    for i,ch in enumerate(n):
        if ch=="<": d+=1
        elif ch==">": d-=1
        elif ch=="(" and d<=0 and i>0: n=n[:i]; break
    return n.strip()[:w]
path,steps=sys.argv[1],60
rows=[]
for r in csv.DictReader(open(path,newline='')):
    rows.append((int(r["End_Timestamp"]),int(r["Start_Timestamp"]),kname(r["Kernel_Name"]),int(r["Grid_Size_X"]),int(r["Workgroup_Size_X"]),int(r["LDS_Block_Size"])))
rows.sort(); times=collections.defaultdict(list)
for e,s,n,*_ in rows: times[n].append((e-s)/1e3)
cand=[]
for n,v in times.items():
    lo=max(v)/2; big=[x for x in v if x>=lo]
    if len(big)>=steps+1: cand.append((st.median(big),n,lo))
_,mark,lo=max(cand)
cuts=[i for i,r in enumerate(rows) if r[2]==mark and (r[0]-r[1])/1e3>=lo][-steps-1:]
agg=collections.defaultdict(list)
for a,b in zip(cuts,cuts[1:]):
    prev=rows[a][0]
    for e,s,n,gx,wg,lds in rows[a+1:b+1]:
        own=max(0,e-max(prev,s))/1e3; prev=max(prev,e); agg[(n,gx//max(wg,1))].append((own,(e-s)/1e3))
out=[]
for (n,blocks),v in agg.items():
    out.append((sum(x[0] for x in v)/steps,len(v)/steps,st.median(x[0] for x in v),st.median(x[1] for x in v),n,blocks))
for t,c,mo,md,n,bl in sorted(out,reverse=True)[:int(sys.argv[2]) if len(sys.argv)>2 else 45]:
    print(f"{t:8.1f} us/step {c:6.1f}/step own {mo:7.2f} dur {md:7.2f} blocks {bl:6d} {n}")
