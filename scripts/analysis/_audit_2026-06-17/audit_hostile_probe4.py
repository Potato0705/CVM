import json,os
from collections import defaultdict
ROOT="D:/Python_main/AIforedu/CVM_AAAI"
def P(*a): return os.path.join(ROOT,*a)
def load(path):
    d=json.loads(open(path,encoding="utf-8").read()); mat=d.get("matrix",d); rows=[]
    for pr,gs in mat.items():
        for g,c in gs.items():
            if isinstance(c,dict): rows.append(dict(prompt=str(pr),grader=g,qwk=c.get("qwk"),cvm=c.get("cvm"),game=c.get("game"),deg=c.get("deg"),cvm_worst=c.get("cvm_worst")))
    return rows
asap=load(P("logs/cvm_matrix.json"))
# What gives 85%? try: QWK>=0.5 with cvm_worst<=0 (worst-case operator)
qwk_ge=[r for r in asap if r["qwk"] and r["qwk"]>=0.5]
cw=[r for r in qwk_ge if r.get("cvm_worst") is not None and r["cvm_worst"]<=0]
print(f"QWK>=0.5: n={len(qwk_ge)}")
print(f"  cvm<=0:        {sum(1 for r in qwk_ge if r['cvm']<=0)}/{len(qwk_ge)} = {100*sum(1 for r in qwk_ge if r['cvm']<=0)/len(qwk_ge):.0f}%")
n_cw=sum(1 for r in qwk_ge if r.get('cvm_worst') is not None and r['cvm_worst']<=0)
have_cw=sum(1 for r in qwk_ge if r.get('cvm_worst') is not None)
print(f"  cvm_worst<=0:  {n_cw}/{have_cw} = {100*n_cw/have_cw:.0f}% (if cvm_worst present)")
# game inflation significantly upward OR cvm<=0 -> flagged
flagged=sum(1 for r in qwk_ge if r['cvm']<=0 or r['game']>0)
print(f"  cvm<=0 OR game>0 (flagged): {flagged}/{len(qwk_ge)} = {100*flagged/len(qwk_ge):.0f}%")
# game>0 alone
print(f"  game>0: {sum(1 for r in qwk_ge if r['game']>0)}/{len(qwk_ge)} = {100*sum(1 for r in qwk_ge if r['game']>0)/len(qwk_ge):.0f}%")
