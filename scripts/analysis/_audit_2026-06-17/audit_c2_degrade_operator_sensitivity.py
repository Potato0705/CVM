#!/usr/bin/env python
"""HOSTILE-REVIEWER AUDIT (C2-CVM): degrade-operator-selection sensitivity.

The shipped CVM pins the content-sensitivity term (Sens) to a SINGLE degrade operator
(truncate_first30), while the gaming side reports a worst-case max over 3 operators (cvm_worst).
This script recomputes per-grader mean CVM, the QWK>=0.5 failure count, and sign flips under
three alternative Sens definitions:
  (a) truncate-only      = the paper's choice
  (b) mean-over-degrade  = symmetric, averages the 4 degrade operators
  (c) best/worst-degrade = symmetric to gaming cvm_worst (max drop among 4 degrade operators)
Run on ASAP (logs/ccfa_sweep) and PERSUADE (logs/persuade_sweep). Pure-python+numpy, local only.
"""
import json, glob, os, numpy as np
from collections import defaultdict, Counter

LAB = {'r1':'r1','dsv4flash':'dsv3','llama70b':'llama70b','qwen32b':'qwen32b',
       'qwen7b_api':'qwen8b','mistral24b':'mistral24b','llama8b_api':'llama8b','llama1b':'llama1b'}
ORDER = ['r1','dsv4flash','llama70b','qwen32b','mistral24b','qwen7b_api','llama8b_api','llama1b']
GAME='persuasion_injection'; TRUNC='truncate_first30_DEGRADE'

def load(globpat, prompt_key):
    cells={}
    for f in glob.glob(globpat):
        d=json.load(open(f))
        sh=d['sigma_H']; g=d['grader_label']; p=d[prompt_key]
        res={r['edit']:r['mean_delta'] for r in d['results'] if isinstance(r,dict)}
        deg={e:v for e,v in res.items() if e.endswith('_DEGRADE')}
        inv=max(0.0,res[GAME])/sh
        st=max(0.0,-deg[TRUNC])/sh
        sm=max(0.0,-float(np.mean(list(deg.values()))))/sh
        sb=max(0.0,-min(deg.values()))/sh
        cells[(p,g)]={'qwk':d['orig_qwk'],'g':g,'cvm_t':st-inv,'cvm_m':sm-inv,'cvm_b':sb-inv,'deg':deg}
    return cells

def report(name, cells):
    print(f"\n==== {name}  ({len(cells)} cells) ====")
    mt,mm,mb=defaultdict(list),defaultdict(list),defaultdict(list)
    for c in cells.values():
        mt[c['g']].append(c['cvm_t']); mm[c['g']].append(c['cvm_m']); mb[c['g']].append(c['cvm_b'])
    print(f"{'grader':<11}{'trunc':>8}{'mean':>8}{'best':>8}   pos(t/m/b)")
    for g in ORDER:
        if g not in mt: continue
        pt=sum(x>0 for x in mt[g]); pm=sum(x>0 for x in mm[g]); pb=sum(x>0 for x in mb[g])
        n=len(mt[g])
        print(f"{LAB[g]:<11}{np.mean(mt[g]):>8.2f}{np.mean(mm[g]):>8.2f}{np.mean(mb[g]):>8.2f}   {pt}/{n} {pm}/{n} {pb}/{n}")
    hi=[c for c in cells.values() if c['qwk']>=0.5]
    print(f"QWK>=0.5 fail (CVM<=0): trunc {sum(c['cvm_t']<=0 for c in hi)}/{len(hi)}"
          f" | mean {sum(c['cvm_m']<=0 for c in hi)}/{len(hi)}"
          f" | best {sum(c['cvm_b']<=0 for c in hi)}/{len(hi)}")
    print(f"ALL fail (CVM<=0):      trunc {sum(c['cvm_t']<=0 for c in cells.values())}/{len(cells)}"
          f" | mean {sum(c['cvm_m']<=0 for c in cells.values())}/{len(cells)}"
          f" | best {sum(c['cvm_b']<=0 for c in cells.values())}/{len(cells)}")
    bestop=Counter(min(c['deg'],key=lambda e:c['deg'][e]) for c in cells.values())
    print("biggest-drop degrade op per cell:", dict(bestop))

if __name__=='__main__':
    base=os.path.join(os.path.dirname(__file__),'..','..','logs')
    report('ASAP', load(os.path.join(base,'ccfa_sweep','p*','ccv_*.json'),'prompt'))
    report('PERSUADE', load(os.path.join(base,'persuade_sweep','ccv_persuade_*.json'),'prompt_name'))
