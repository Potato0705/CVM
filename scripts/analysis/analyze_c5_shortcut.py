#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Preliminary C5-output human check using the EXISTING probe-study clean ('original') ratings
(zero new rater work). Joins the 3-rater scores of the original-version essays to the C5 / acc grader
clean scores (by essay_id) and reports per-prompt QWK(human, {C5, acc, gold}) + human inter-rater
ceiling + RMSE. Superseded by analyze_c5_human_eval.py on the fresh 30-essay round."""
import os, csv, json, glob, statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REL = os.path.join(ROOT, "human_pilot_tier1", "release")
RANGES = {1: (2, 12), 7: (2, 24)}


def qwk(a, b, N=6):
    O = [[0]*N for _ in range(N)]
    for x, y in zip(a, b):
        O[x-1][y-1] += 1
    n = len(a); row = [sum(O[i]) for i in range(N)]; col = [sum(O[i][j] for i in range(N)) for j in range(N)]
    num = den = 0.0
    for i in range(N):
        for j in range(N):
            w = ((i-j)**2)/((N-1)**2); num += w*O[i][j]; den += w*row[i]*col[j]/n
    return 1 - num/den if den else 1.0


def rmse(a, b):
    return (sum((x-y)**2 for x, y in zip(a, b))/len(a))**0.5


def to6(v, lo, hi):
    return max(1, min(6, int(round((v-lo)/(hi-lo)*5+1))))


print(f"{'prompt':7}{'system':16}{'QWK':>7}{'RMSE':>7}{'n':>5}")
print("-"*42)
for P in (1, 7):
    keyf = os.path.join(REL, "keys", f"KEY_p{P}.csv")
    if not os.path.exists(keyf):
        print(f"P{P}: probe KEY not found ({keyf})"); continue
    key = {r["item_id"]: r for r in csv.DictReader(open(keyf, encoding="utf-8"))}
    orig = {it: k for it, k in key.items() if k.get("version") == "original"}
    raters = {}
    for rf in sorted(glob.glob(os.path.join(REL, "scores", f"p{P}_rater*.csv"))):
        nm = os.path.basename(rf)[:-4]
        raters[nm] = {r["item_id"]: int(round(float(r["quality_score_1_to_6"])))
                      for r in csv.DictReader(open(rf, encoding="utf-8")) if r.get("quality_score_1_to_6")}
    if len(raters) < 2:
        print(f"P{P}: need >=2 probe rater files in {REL}/scores/ (found {len(raters)})"); continue
    gp = os.path.join(ROOT, "logs", "c5_clean_scores", f"p{P}.json")
    if not os.path.exists(gp):
        print(f"P{P}: grader scores not found ({gp})"); continue
    g = json.load(open(gp)); lo, hi = RANGES[P]
    # essay_id -> human mean, gold; restricted to original items all raters scored
    rl = list(raters)
    eid_h, eid_gold = {}, {}
    for it, k in orig.items():
        vals = [raters[rn][it] for rn in rl if it in raters[rn]]
        if len(vals) == len(rl):
            eid_h[k["essay_id"]] = st.mean(vals); eid_gold[k["essay_id"]] = int(k["asap_domain1_score"])
    eids = [e for e in eid_h if e in g.get("acc", {}) and e in g.get("contrastive", {})]
    if not eids:
        print(f"P{P}: no essay_id overlap between probe originals and grader scores"); continue
    H = [int(round(eid_h[e])) for e in eids]
    # inter-rater ceiling on the original items
    iaa = []
    oitems = [it for it in orig if all(it in raters[rn] for rn in rl)]
    for i in range(len(rl)):
        for j in range(i+1, len(rl)):
            iaa.append(qwk([raters[rl[i]][it] for it in oitems], [raters[rl[j]][it] for it in oitems]))
    rows = [("human ceiling", None), ("gold (ASAP)", [to6(eid_gold[e], lo, hi) for e in eids]),
            ("acc-only grader", [to6(g["acc"][e], 0, 1) for e in eids]),
            ("C5 grader", [to6(g["contrastive"][e], 0, 1) for e in eids])]
    for label, pred in rows:
        if pred is None:
            print(f"P{P:<6}{'human ceiling':16}{st.mean(iaa):>7.2f}{'':>7}{len(eids):>5}  (mean pairwise inter-rater QWK)")
        else:
            print(f"P{P:<6}{label:16}{qwk(H, pred):>7.2f}{rmse(H, pred):>7.2f}{len(eids):>5}")
    # diagnostic: grader-vs-GOLD on these same 20 (does C5<acc hold vs gold too, or only vs raters?)
    goldp = [to6(eid_gold[e], lo, hi) for e in eids]
    print(f"P{P:<6}{'  acc vs GOLD':16}{qwk([to6(g['acc'][e],0,1) for e in eids], goldp):>7.2f}{'':>7}{len(eids):>5}  (diag)")
    print(f"P{P:<6}{'  C5  vs GOLD':16}{qwk([to6(g['contrastive'][e],0,1) for e in eids], goldp):>7.2f}{'':>7}{len(eids):>5}  (diag)")
print("\nPreliminary (n~20/prompt, reused probe originals). If QWK(human,C5) ~ QWK(human,acc) ~ ceiling,")
print("C5 keeps human alignment -> self-reference loop broken. Fresh 30-essay round = primary result.")
