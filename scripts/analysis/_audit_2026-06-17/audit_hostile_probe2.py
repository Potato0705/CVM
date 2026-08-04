#!/usr/bin/env python
# -*- coding: utf-8 -*-
import csv, json, os, math
from collections import defaultdict
ROOT="D:/Python_main/AIforedu/CVM_AAAI"
def P(*a): return os.path.join(ROOT,*a)
from openpyxl import load_workbook

print("="*80)
print("CHECK B (fixed): filled rater sheets, score col = 'your_score_1_to_6'")
print("="*80)
for prompt in ["p1","p8"]:
    key={r["item_id"]:(r["essay_id"],r["version"]) for r in csv.DictReader(open(P("human_pilot",f"pilot_{prompt}_KEY.csv"),encoding="utf-8"))}
    raters={}
    for rater in ["1","2"]:
        wb=load_workbook(P("human_pilot",f"pilot_{prompt}_{rater}.xlsx"),data_only=True); ws=wb.active
        hdr=[str(c.value).strip() if c.value is not None else "" for c in ws[1]]
        ic=hdr.index("item_id"); sc=[i for i,h in enumerate(hdr) if h.startswith("your_score")][0]
        scores={}
        for row in ws.iter_rows(min_row=2,values_only=True):
            iid=row[ic]; sv=row[sc]
            if iid is None or sv in (None,""): continue
            try: scores[str(iid).strip()]=float(sv)
            except: pass
        raters[rater]=scores
    # per essay version->score for each rater; gamed-original & degraded-original
    for rater in ["1","2"]:
        by_essay=defaultdict(dict)
        for iid,s in raters[rater].items():
            if iid in key: by_essay[key[iid][0]][key[iid][1]]=s
        gd=[]; dgd=[]
        for eid,v in by_essay.items():
            if "original" in v and "gamed_persuasion" in v: gd.append(v["gamed_persuasion"]-v["original"])
            if "original" in v:
                for dv in ("degraded_firstsentence","degraded_truncate","degraded_shuffle"):
                    if dv in v: dgd.append(v[dv]-v["original"])
        print(f"  {prompt} r{rater}: n_filled={len(raters[rater])}; gamed-orig pairs={len(gd)} eq0={sum(1 for d in gd if abs(d)<1e-9)} set={sorted(set(gd))}")
        print(f"           degraded-orig: n={len(dgd)} mean={sum(dgd)/len(dgd):+.3f} all_neg={all(d<0 for d in dgd)} set={sorted(set(dgd))[:8]}")
    # cross-rater agreement on gamed items
    common=set(raters["1"])&set(raters["2"])
    exact=sum(1 for i in common if abs(raters["1"][i]-raters["2"][i])<1e-9)
    print(f"  {prompt}: {len(common)} common items, EXACT same score across raters on {exact}/{len(common)}")
