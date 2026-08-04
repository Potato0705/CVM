import json, glob, os
import numpy as np
R = r'D:\Python_main\AIforedu\CVM_AAAI\logs'
print("=== P1 diagnostic (n=500 + early-stop, lambda=0.1) ===")
files = sorted(glob.glob(os.path.join(R, 'c5_diag', 'p1_es_n500_s*.json')))
con_q, con_c = [], []
for f in files:
    d = json.load(open(f))['1']
    s = os.path.basename(f)
    for m in ['acc', 'contrastive']:
        if m in d:
            print(f"  {s} {m:11s}: QWK={d[m]['QWK']:.3f}  CVM_worst={d[m]['CVM_worst']:.3f}  Inv_kw={d[m]['Inv_keyword_UNSEEN']:.3f}")
    if 'contrastive' in d:
        con_q.append(d['contrastive']['QWK']); con_c.append(d['contrastive']['CVM_worst'])
if con_q:
    print(f"  >> contrastive QWK over {len(con_q)} seeds: min={min(con_q):.3f} median={np.median(con_q):.3f} max={max(con_q):.3f}")
    print(f"  >> contrastive CVM_worst: min={min(con_c):.3f}  (n=200 was QWK 0.003)")
mp = os.path.join(R, 'c5_grid', 'mistral', 'p4_ac_s0.json')
if os.path.exists(mp):
    d = json.load(open(mp))['4']
    print("=== Mistral-7B P4 (cross-base) ===")
    for m in d:
        print(f"  {m:11s}: QWK={d[m]['QWK']:.3f}  CVM_worst={d[m]['CVM_worst']:.3f}  Inv_kw={d[m]['Inv_keyword_UNSEEN']:.3f}  xfer_Inv={d[m].get('xfer_Inv_keyword','?')}")
