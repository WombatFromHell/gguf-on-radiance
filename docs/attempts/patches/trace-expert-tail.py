# per-launch gg_i8 duration distribution per context group, own time after predecessor end
import csv,glob,re,collections
def q(v,p): return v[min(len(v)-1,int(p*len(v)))]
for d in ("d1","d0"):
    f=glob.glob(f"tr/out-vctx-{d}/trace/**/*kernel_trace.csv",recursive=True)[0]
    rows=[]; oq=collections.Counter()
    for r in csv.DictReader(open(f)):
        if r["Queue_Id"]!="2": oq[(r["Queue_Id"],r["Kernel_Name"][:50])]+=1; continue
        rows.append((int(r["Start_Timestamp"]),int(r["End_Timestamp"]),r["Kernel_Name"],int(r["Grid_Size_X"])//max(1,int(r["Workgroup_Size_X"]))))
    rows.sort(); print(d,"other queues",oq.most_common(4))
    lm=[i for i,r in enumerate(rows) if r[3]==31040]; groups=[]; cur=[lm[0]]
    for a,b in zip(lm,lm[1:]):
        if rows[b][0]-rows[a][1]>1e9: groups.append(cur); cur=[b]
        else: cur.append(b)
    groups.append(cur); base=None
    for gi,g in enumerate(groups):
        if len(g)<150: continue
        steps=len(g)-1; pe=0; own=[]; allk=0; 
        for s,e,nm,_ in rows[g[0]:g[-1]+1]:
            if "gg_i8" in nm: own.append(max(0,e-max(s,pe))/1000)
            pe=max(pe,e)
        own.sort(); n=len(own)
        if base is None: base=q(own,.5)
        slow=[x for x in own if x>120]
        print(f"{d} g{gi} steps {steps} n/step {n/steps:.0f} own us p10 {q(own,.1):.0f} p50 {q(own,.5):.0f} p75 {q(own,.75):.0f} p90 {q(own,.9):.0f} p99 {q(own,.99):.0f} max {own[-1]:.0f} | sum {sum(own)/1000/steps:.2f} ms/step; >120us: {len(slow)/steps:.1f}/step carrying {sum(slow)/1000/steps:.2f} ms/step")
