#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Analyze the C5-output human-validation study. For each prompt, compares the C5-trained grader's
CLEAN-essay scores against humans, with the acc-only grader and ASAP gold as baselines and the human
inter-rater agreement as the ceiling. Reports QWK (ranking, quadratic) AND RMSE (absolute error;
per aes-scoring-eval, a grader can rank well yet be miscalibrated), per prompt -- never pooled.

Inputs (per prompt P in human_c5_eval/p{P}/):
  rating_sheet_p{P}_rater{1,2,3}.xlsx   (raters' filled copies; Rate tab item_id + quality_score_1_to_6)
  KEY_p{P}.csv                          (item_id -> essay_id, gold, score_range)
  ../../logs/c5_clean_scores/p{P}.json  (grader clean scores: {"acc":{eid:score01}, "contrastive":{eid:score01}})

Run:  .venv/Scripts/python.exe scripts/analysis/analyze_c5_human_eval.py
"""
import os, csv, json, glob, statistics as st
from math import comb  # noqa

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(ROOT, "human_c5_eval")
RATERS = ["rater1", "rater2", "rater3"]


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


def spearman(a, b):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0]*len(v)
        i = 0
        while i < len(v):
            j = i
            while j+1 < len(v) and v[order[j+1]] == v[order[i]]:
                j += 1
            avg = (i+j)/2.0+1
            for k in range(i, j+1):
                r[order[k]] = avg
            i = j+1
        return r
    ra, rb = rank(a), rank(b); n = len(a); ma = sum(ra)/n; mb = sum(rb)/n
    num = sum((ra[i]-ma)*(rb[i]-mb) for i in range(n))
    da = sum((x-ma)**2 for x in ra)**0.5; db = sum((x-mb)**2 for x in rb)**0.5
    return num/(da*db) if da*db else 0.0


def rmse(a, b):
    return (sum((x-y)**2 for x, y in zip(a, b))/len(a))**0.5


def to6(v, lo, hi):                       # map a value in [lo,hi] to integer 1..6
    return max(1, min(6, int(round((v-lo)/(hi-lo)*5+1))))


def load_rater(P, r):
    import openpyxl
    p = os.path.join(BASE, f"p{P}", f"rating_sheet_p{P}_{r}.xlsx")
    if not os.path.exists(p):
        return None
    ws = openpyxl.load_workbook(p, data_only=True)["Rate"]
    hdr = [c.value for c in ws[1]]; ii = hdr.index("item_id"); si = hdr.index("quality_score_1_to_6")
    out = {}
    for row in ws.iter_rows(min_row=2):
        if row[ii].value is not None and row[si].value is not None:
            out[str(row[ii].value)] = int(round(float(row[si].value)))
    return out


def main():
    print(f"{'prompt':7}{'system':16}{'QWK':>7}{'Spearman':>10}{'RMSE(1-6)':>11}{'n':>5}")
    print("-"*56)
    for P in (1, 7):
        key = {}
        kp = os.path.join(BASE, f"p{P}", f"KEY_p{P}.csv")
        if not os.path.exists(kp):
            continue
        for row in csv.DictReader(open(kp, encoding="utf-8")):
            lo, hi = (int(x) for x in row["score_range"].split("-"))
            key[row["item_id"]] = (int(row["essay_id"]), int(row["asap_domain1_gold"]), lo, hi)
        R = {r: load_rater(P, r) for r in RATERS}; R = {r: v for r, v in R.items() if v}
        if len(R) < 2:
            print(f"P{P}: need >=2 rater files (rating_sheet_p{P}_rater{{1,2,3}}.xlsx); found {len(R)}"); continue
        items = [i for i in key if all(i in R[r] for r in R)]
        # human inter-rater ceiling (mean pairwise QWK)
        rl = list(R); iaa = []
        for i in range(len(rl)):
            for j in range(i+1, len(rl)):
                iaa.append(qwk([R[rl[i]][x] for x in items], [R[rl[j]][x] for x in items]))
        hmean = {i: st.mean(R[r][i] for r in R) for i in items}            # human mean per item
        hround = {i: int(round(hmean[i])) for i in items}
        gold6 = {i: to6(key[i][1], key[i][2], key[i][3]) for i in items}   # gold mapped to 1-6
        gp = os.path.join(ROOT, "logs", "c5_clean_scores", f"p{P}.json")
        grader = json.load(open(gp)) if os.path.exists(gp) else {}
        H = [hround[i] for i in items]
        print(f"P{P:<6}{'human ceiling':16}{st.mean(iaa):>7.2f}{'':>10}{'':>11}{len(items):>5}  (mean pairwise inter-rater QWK)")
        print(f"P{P:<6}{'gold (ASAP)':16}{qwk(H,[gold6[i] for i in items]):>7.2f}{spearman(H,[gold6[i] for i in items]):>10.2f}{rmse(H,[gold6[i] for i in items]):>11.2f}{len(items):>5}")
        for label, mkey in [("acc-only grader", "acc"), ("C5 grader", "contrastive")]:
            sc = grader.get(mkey)
            if not sc:
                print(f"P{P:<6}{label:16}{'--  (run score_c5_clean on the server first)':>40}"); continue
            g6 = {i: to6(sc[str(key[i][0])], 0.0, 1.0) for i in items if str(key[i][0]) in sc}
            common = [i for i in items if i in g6]
            Hc = [hround[i] for i in common]
            print(f"P{P:<6}{label:16}{qwk(Hc,[g6[i] for i in common]):>7.2f}{spearman(Hc,[g6[i] for i in common]):>10.2f}{rmse(Hc,[g6[i] for i in common]):>11.2f}{len(common):>5}")
    print("\nReading: QWK(human, C5) far above chance and close to acc-only/gold -> no self-referential collapse.")
    print("A small consistent gap vs acc-only is a human-alignment cost, not lost accuracy (check C5-vs-gold >= acc-vs-gold).")


if __name__ == "__main__":
    main()
