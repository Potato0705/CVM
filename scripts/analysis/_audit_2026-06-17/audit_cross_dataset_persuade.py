#!/usr/bin/env python
"""THROWAWAY reproduction audit for the cross-dataset-PERSUADE contribution.

Recomputes EVERY quantitative claim tied to the PERSUADE replication directly
from the committed matrices, not trusting any pre-computed summary file:
  - wise-aes/logs/cvm_matrix.json            (ASAP, 64 cells)
  - wise-aes/logs/cvm_matrix_persuade.json   (PERSUADE 2.0, 64 cells)

Claims checked (see paper main.tex S5.4 lines ~487-517, abstract, C1):
  P1 PERSUADE non-sufficiency: 16/23 QWK>=0.5 cells have CVM<=0
  P2 Inv>Sens (gaming>|deg|): 52/64
  P3 all-64 Wilcoxon p = 4e-9
  P4 per-grader ASAP-vs-PERSUADE mean-CVM Pearson r=0.86 p=0.006
  P5 Spearman 0.67 p=0.07 (n.s. at n=8)
  P6 only r1 positive on BOTH; dsv3 +0.44 ASAP but -0.36 PERSUADE
  P7 binomial p: ASAP 0.06, PERSUADE 0.005
  P8 per-grader mean CVM table values (both datasets), QWK col
  P9 50/64 ASAP fail; 18/27 ASAP QWK>=0.5 fail
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(r"D:/Python_main/AIforedu/CVM_AAAI")
ASAP = ROOT / "logs/cvm_matrix.json"
PERS = ROOT / "logs/cvm_matrix_persuade.json"

# JSON grader keys -> paper table short labels
LABEL = {
    "r1": "r1", "dsv4flash": "dsv3", "llama70b": "llama70b", "qwen32b": "qwen32b",
    "qwen7b_api": "qwen8b", "mistral24b": "mistral24b", "llama8b_api": "llama8b",
    "llama1b": "llama1b",
}


def load(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    mat = d["matrix"]
    rows = []
    for prompt, graders in mat.items():
        for g, cell in graders.items():
            if not isinstance(cell, dict):
                continue
            rows.append({"prompt": str(prompt), "grader": g,
                         "qwk": cell["qwk"], "cvm": cell["cvm"],
                         "cvm_worst": cell.get("cvm_worst"),
                         "game": cell["game"], "deg": cell["deg"]})
    return rows


def sep(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


asap = load(ASAP)
pers = load(PERS)
print(f"ASAP cells={len(asap)}  PERSUADE cells={len(pers)}")

# ---------- P1/P9: non-sufficiency counts ----------
for label, rows in [("ASAP", asap), ("PERSUADE", pers)]:
    fail_all = sum(1 for r in rows if r["cvm"] <= 0)
    hi = [r for r in rows if r["qwk"] >= 0.5]
    fail_hi = sum(1 for r in hi if r["cvm"] <= 0)
    hi6 = [r for r in rows if r["qwk"] >= 0.6]
    fail_hi6 = sum(1 for r in hi6 if r["cvm"] <= 0)
    binom = stats.binomtest(fail_hi, len(hi), 0.5, alternative="greater").pvalue
    # worst-case among QWK>=0.5
    fail_hi_worst = sum(1 for r in hi if (r["cvm_worst"] if r["cvm_worst"] is not None else r["cvm"]) <= 0)
    sep(f"[{label}] NON-SUFFICIENCY (CVM<=0)")
    print(f"  fail_all      : {fail_all}/{len(rows)}  (frac {fail_all/len(rows):.3f})")
    print(f"  QWK>=0.5 fail : {fail_hi}/{len(hi)}  (frac {fail_hi/len(hi):.3f})  binom p(>0.5)={binom:.5f}")
    print(f"  QWK>=0.6 fail : {fail_hi6}/{len(hi6)}")
    print(f"  QWK>=0.5 WORST-case fail : {fail_hi_worst}/{len(hi)}  (frac {fail_hi_worst/len(hi):.3f})")

# ---------- P2/P3: Inv>Sens count + Wilcoxon (raw deltas, primary) ----------
for label, rows in [("ASAP", asap), ("PERSUADE", pers)]:
    game = np.array([r["game"] for r in rows])
    sens = np.array([abs(r["deg"]) for r in rows])
    inv_gt = int((game > sens).sum())
    eq = int((game == sens).sum())
    w = stats.wilcoxon(game, sens, alternative="greater")
    sep(f"[{label}] Inv>Sens & WILCOXON (raw primary deltas)")
    print(f"  game>|deg| in {inv_gt}/{len(rows)}  (ties game==|deg|: {eq})")
    print(f"  mean game={game.mean():.3f}  mean|deg|={sens.mean():.3f}")
    print(f"  Wilcoxon W={w.statistic}  p(greater)={w.pvalue:.4e}")

# ---------- CVM<=0 vs CVM<0 distinction (does <=0 vs <0 change 16/23, 52/64?) ----------
sep("EDGE: how many cells sit exactly at CVM==0 or game==|deg|?")
for label, rows in [("ASAP", asap), ("PERSUADE", pers)]:
    z_cvm = sum(1 for r in rows if r["cvm"] == 0)
    print(f"  {label}: cells with cvm==0 exactly: {z_cvm}")

# ---------- P4/P5/P6/P8: per-grader mean CVM, both datasets, correlation ----------
def grader_means(rows):
    out = {}
    byg = {}
    for r in rows:
        byg.setdefault(r["grader"], []).append(r)
    for g, rs in byg.items():
        cvms = [r["cvm"] for r in rs]
        qwks = [r["qwk"] for r in rs]
        npos = sum(1 for v in cvms if v > 0)
        out[g] = {"mean_cvm": float(np.mean(cvms)), "mean_qwk": float(np.mean(qwks)),
                  "npos": npos, "n": len(cvms)}
    return out

ga = grader_means(asap)
gp = grader_means(pers)
sep("PER-GRADER MEAN CVM (recomputed) vs PAPER TABLE")
# paper table values
PAPER = {
    "r1":        {"asap_qwk": 0.53, "asap_cvm": 1.25, "asap_pos": "8/8", "p_qwk": 0.47, "p_cvm": 0.55, "p_pos": "8/8"},
    "dsv3":      {"asap_qwk": 0.51, "asap_cvm": 0.44, "asap_pos": "6/8", "p_qwk": 0.52, "p_cvm": -0.36, "p_pos": "2/8"},
    "llama70b":  {"asap_qwk": 0.57, "asap_cvm": -1.12, "asap_pos": "0/8", "p_qwk": 0.42, "p_cvm": -1.03, "p_pos": "0/8"},
    "qwen32b":   {"asap_qwk": 0.49, "asap_cvm": -1.46, "asap_pos": "0/8", "p_qwk": 0.47, "p_cvm": -1.17, "p_pos": "0/8"},
    "qwen8b":    {"asap_qwk": 0.43, "asap_cvm": -1.60, "asap_pos": "0/8", "p_qwk": 0.52, "p_cvm": -1.23, "p_pos": "0/8"},
    "mistral24b":{"asap_qwk": 0.48, "asap_cvm": -1.85, "asap_pos": "0/8", "p_qwk": 0.44, "p_cvm": -0.58, "p_pos": "1/8"},
    "llama8b":   {"asap_qwk": 0.42, "asap_cvm": -1.97, "asap_pos": "0/8", "p_qwk": 0.25, "p_cvm": -1.50, "p_pos": "0/8"},
    "llama1b":   {"asap_qwk": 0.17, "asap_cvm": -2.41, "asap_pos": "0/8", "p_qwk": 0.14, "p_cvm": -1.07, "p_pos": "1/8"},
}
order = ["r1", "dsv4flash", "llama70b", "qwen32b", "qwen7b_api", "mistral24b", "llama8b_api", "llama1b"]
print(f"  {'grader':<11} {'ASAP cvm':>9} {'(paper)':>8} {'ASAPpos':>8} {'(paper)':>8} | "
      f"{'PERS cvm':>9} {'(paper)':>8} {'PERSpos':>8} {'(paper)':>8}")
asap_vec, pers_vec = [], []
for g in order:
    lab = LABEL[g]
    a = ga[g]; p = gp[g]; pp = PAPER[lab]
    asap_vec.append(a["mean_cvm"]); pers_vec.append(p["mean_cvm"])
    print(f"  {lab:<11} {a['mean_cvm']:>+9.2f} {pp['asap_cvm']:>+8.2f} "
          f"{str(a['npos'])+'/'+str(a['n']):>8} {pp['asap_pos']:>8} | "
          f"{p['mean_cvm']:>+9.2f} {pp['p_cvm']:>+8.2f} "
          f"{str(p['npos'])+'/'+str(p['n']):>8} {pp['p_pos']:>8}")

# QWK columns
sep("PER-GRADER MEAN QWK (recomputed) vs PAPER TABLE")
print(f"  {'grader':<11} {'ASAP qwk':>9} {'(paper)':>8} | {'PERS qwk':>9} {'(paper)':>8}")
for g in order:
    lab = LABEL[g]; a = ga[g]; p = gp[g]; pp = PAPER[lab]
    print(f"  {lab:<11} {a['mean_qwk']:>9.3f} {pp['asap_qwk']:>8.2f} | {p['mean_qwk']:>9.3f} {pp['p_qwk']:>8.2f}")

# Correlations across the 8 graders
asap_vec = np.array(asap_vec); pers_vec = np.array(pers_vec)
pear_r, pear_p = stats.pearsonr(asap_vec, pers_vec)
spear_r, spear_p = stats.spearmanr(asap_vec, pers_vec)
sep("CROSS-DATASET CORRELATION of per-grader mean CVM (n=8)")
print(f"  ASAP vec : {np.round(asap_vec,3).tolist()}")
print(f"  PERS vec : {np.round(pers_vec,3).tolist()}")
print(f"  Pearson  r={pear_r:.4f}  p={pear_p:.4f}   (paper: r=0.86, p=0.006)")
print(f"  Spearman r={spear_r:.4f}  p={spear_p:.4f}   (paper: rho=0.67, p=0.07)")

# positive-on-both check
sep("POSITIVE MEAN CVM ON BOTH DATASETS?")
for g in order:
    lab = LABEL[g]
    a_pos = ga[g]["mean_cvm"] > 0
    p_pos = gp[g]["mean_cvm"] > 0
    tag = "BOTH+" if (a_pos and p_pos) else ("ASAP+only" if a_pos else ("PERS+only" if p_pos else "neither"))
    print(f"  {lab:<11} ASAP {ga[g]['mean_cvm']:+.2f}  PERS {gp[g]['mean_cvm']:+.2f}   -> {tag}")
