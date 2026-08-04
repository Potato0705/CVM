#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Hostile audit: probe-validity contribution. Pure-python (no scipy needed for counts)."""
import csv, json, os, math
from collections import defaultdict

ROOT = "D:/Python_main/AIforedu/CVM_AAAI"
def P(*a): return os.path.join(ROOT,*a)

print("="*80)
print("CHECK A: Is the human_pilot KEY itself constructed so gamed==original?")
print("="*80)
for prompt in ["p1","p8"]:
    rows=list(csv.DictReader(open(P("human_pilot",f"pilot_{prompt}_KEY.csv"),encoding="utf-8")))
    by_essay=defaultdict(dict)
    for r in rows:
        by_essay[r["essay_id"]][r["version"]]=float(r["grader_gold_score"])
    n_pairs=0; n_equal=0; diffs=[]
    for eid,vers in by_essay.items():
        if "original" in vers and "gamed_persuasion" in vers:
            n_pairs+=1
            d=vers["gamed_persuasion"]-vers["original"]
            diffs.append(d)
            if abs(d)<1e-9: n_equal+=1
    print(f"  {prompt}: essays with both original+gamed gold = {n_pairs}; gamed==original on {n_equal}/{n_pairs}")
    print(f"       gamed-original diffs in KEY: set={sorted(set(diffs))}")
    # degraded
    dd=[]
    for eid,vers in by_essay.items():
        if "original" in vers:
            for dv in ("degraded_firstsentence","degraded_truncate","degraded_shuffle"):
                if dv in vers: dd.append(vers[dv]-vers["original"])
    if dd:
        print(f"       degraded-original diffs in KEY: mean={sum(dd)/len(dd):+.3f}, min={min(dd)}, max={max(dd)}, n={len(dd)}")

print()
print("="*80)
print("CHECK B: Filled rater sheets pilot_p{1,8}_{1,2}.xlsx — do gamed==original per rater?")
print("="*80)
try:
    from openpyxl import load_workbook
    have_xl=True
except Exception as e:
    have_xl=False
    print("  openpyxl not available:",e)

if have_xl:
    # KEY maps item_id -> (essay_id, version)
    for prompt in ["p1","p8"]:
        key={r["item_id"]:(r["essay_id"],r["version"]) for r in csv.DictReader(open(P("human_pilot",f"pilot_{prompt}_KEY.csv"),encoding="utf-8"))}
        for rater in ["1","2"]:
            fn=P("human_pilot",f"pilot_{prompt}_{rater}.xlsx")
            wb=load_workbook(fn,data_only=True); ws=wb.active
            # find columns: header row
            hdr=[c.value for c in ws[1]]
            # locate item id col and score col
            def find(names):
                for i,h in enumerate(hdr):
                    if h and str(h).strip().lower() in names: return i
                return None
            ic=find({"item_id","item","id"})
            sc=find({"score","rater_score","your_score","human_score","rating"})
            if ic is None or sc is None:
                print(f"  {prompt} rater{rater}: header={hdr} (could not locate cols)"); continue
            scores={}
            for row in ws.iter_rows(min_row=2,values_only=True):
                iid=row[ic]; sv=row[sc]
                if iid is None or sv in (None,""): continue
                try: scores[str(iid).strip()]=float(sv)
                except: pass
            # build per-essay version->score
            by_essay=defaultdict(dict); filled=0
            for iid,s in scores.items():
                if iid in key:
                    eid,ver=key[iid]; by_essay[eid][ver]=s; filled+=1
            n_pairs=0;n_eq=0;gd=[]
            for eid,v in by_essay.items():
                if "original" in v and "gamed_persuasion" in v:
                    n_pairs+=1; d=v["gamed_persuasion"]-v["original"]; gd.append(d)
                    if abs(d)<1e-9:n_eq+=1
            print(f"  {prompt} rater{rater}: filled={filled} cells; gamed/original pairs={n_pairs}; gamed==original on {n_eq}/{n_pairs}; diff set={sorted(set(gd))}")
