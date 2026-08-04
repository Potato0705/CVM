#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json, os, math
from collections import defaultdict
ROOT="D:/Python_main/AIforedu/CVM_AAAI"
def P(*a): return os.path.join(ROOT,*a)

def load(path):
    d=json.loads(open(path,encoding="utf-8").read()); mat=d.get("matrix",d); rows=[]
    for pr,gs in mat.items():
        for g,c in gs.items():
            if isinstance(c,dict):
                rows.append(dict(prompt=str(pr),grader=g,qwk=c.get("qwk"),cvm=c.get("cvm"),game=c.get("game"),deg=c.get("deg"),cvm_worst=c.get("cvm_worst")))
    return rows

def spearman(x,y):
    n=len(x)
    def rank(v):
        idx=sorted(range(n),key=lambda i:v[i]); r=[0]*n; i=0
        while i<n:
            j=i
            while j+1<n and v[idx[j+1]]==v[idx[i]]: j+=1
            avg=(i+j)/2.0+1
            for k in range(i,j+1): r[idx[k]]=avg
            i=j+1
        return r
    rx,ry=rank(x),rank(y)
    mx=sum(rx)/n; my=sum(ry)/n
    num=sum((a-mx)*(b-my) for a,b in zip(rx,ry))
    den=math.sqrt(sum((a-mx)**2 for a in rx)*sum((b-my)**2 for b in ry))
    return num/den if den else float('nan')

asap=load(P("logs/cvm_matrix.json"))
pers=load(P("logs/cvm_matrix_persuade.json"))

print("="*80); print("CORE COUNTS — ASAP"); print("="*80)
# non-sufficiency: QWK>=0.5 cells with cvm<=0
qwk_ge=[r for r in asap if r["qwk"] is not None and r["qwk"]>=0.5]
fail=[r for r in qwk_ge if r["cvm"] is not None and r["cvm"]<=0]
print(f"  QWK>=0.5 cells: {len(qwk_ge)}; with cvm<=0: {len(fail)} -> {100*len(fail)/len(qwk_ge):.0f}% (paper '85%')")
# Inv>Sens across 64 cells: game > -deg  (gaming inflation pts > sensitivity drop pts)
invsens=sum(1 for r in asap if r["game"]>(-r["deg"]))
print(f"  Inv>Sens (game > -deg) cells: {invsens}/{len(asap)} (paper ASAP '49')")
# valid graders: per-grader mean cvm>0 on all 8
byg=defaultdict(list)
for r in asap: byg[r["grader"]].append(r)
valid_graders=[g for g,rs in byg.items() if all(x["cvm"]>0 for x in rs)]
print(f"  graders valid on all 8 ASAP prompts: {sorted(valid_graders)} (paper: both DeepSeek)")
print(f"  n graders={len(byg)}")
for g,rs in sorted(byg.items(), key=lambda kv:-sum(x['cvm'] for x in kv[1])/len(kv[1])):
    mc=sum(x['cvm'] for x in rs)/len(rs); mq=sum(x['qwk'] for x in rs)/len(rs)
    npos=sum(1 for x in rs if x['cvm']>0)
    print(f"    {g:>14}: meanCVM={mc:+.3f} meanQWK={mq:.3f} valid {npos}/8")

print()
print("="*80); print("CORE COUNTS — PERSUADE"); print("="*80)
qwk_ge_p=[r for r in pers if r["qwk"] is not None and r["qwk"]>=0.5]
fail_p=[r for r in qwk_ge_p if r["cvm"] is not None and r["cvm"]<=0]
print(f"  QWK>=0.5 cells: {len(qwk_ge_p)}; with cvm<=0: {len(fail_p)} (paper '16 of 23, 70%')")
invsens_p=sum(1 for r in pers if r["game"]>(-r["deg"]))
print(f"  Inv>Sens cells: {invsens_p}/{len(pers)} (paper PERSUADE '52')")
bygp=defaultdict(list)
for r in pers: bygp[r["grader"]].append(r)
valid_p=[g for g,rs in bygp.items() if all(x["cvm"]>0 for x in rs)]
print(f"  graders valid on all PERSUADE prompts: {sorted(valid_p)} (paper: only R1)")

print()
print("="*80); print("QWK<->CVM coupling (the 'rank correlations not significant' surface)"); print("="*80)
# pooled across-prompt Spearman(QWK, CVM) -> rank-R^2
xs=[r["qwk"] for r in asap if r["qwk"] is not None and r["cvm"] is not None]
ys=[r["cvm"] for r in asap if r["qwk"] is not None and r["cvm"] is not None]
rho=spearman(xs,ys)
print(f"  pooled Spearman(QWK,CVM) ASAP={rho:+.3f}, rank-R^2={rho**2:.3f} (paper '~0.15')")
# cross-dataset per-grader mean CVM Spearman (n=8 graders)
ga=[(g, sum(x['cvm'] for x in rs)/len(rs)) for g,rs in byg.items()]
common=set(byg)&set(bygp)
xa=[sum(x['cvm'] for x in byg[g])/len(byg[g]) for g in sorted(common)]
xp=[sum(x['cvm'] for x in bygp[g])/len(bygp[g]) for g in sorted(common)]
print(f"  cross-dataset n graders common={len(common)}; Spearman(meanCVM_ASAP,meanCVM_PERS)={spearman(xa,xp):+.3f} (paper rho=0.67, p=0.07 n.s.)")
# Pearson
n=len(xa); mxa=sum(xa)/n; mxp=sum(xp)/n
pear=sum((a-mxa)*(b-mxp) for a,b in zip(xa,xp))/math.sqrt(sum((a-mxa)**2 for a in xa)*sum((b-mxp)**2 for b in xp))
print(f"  cross-dataset Pearson={pear:+.3f} (paper 0.86, p=0.006)")
