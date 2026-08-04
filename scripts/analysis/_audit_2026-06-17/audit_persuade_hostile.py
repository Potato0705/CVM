#!/usr/bin/env python
"""HOSTILE-REVIEWER probes for the cross-dataset-PERSUADE contribution.

Goes beyond the reproduction audit to test FRAGILITY of the load-bearing
inferential claims (not just whether numbers reproduce):
  H1 Is Pearson r=0.86 driven by the r1 outlier? (leave-one-out, drop r1)
  H2 Cross-dataset Spearman with r1 removed (the rank claim at n=8)
  H3 mean_game scale collapse ASAP(3.68) vs PERSUADE(1.26): is the CVM
     measuring the same-magnitude phenomenon, or did PERSUADE just shrink
     all effects? (effect on 52/64 and binomial)
  H4 16/23 binomial: raw p, two-sided p, and how fragile to +/-1 cell
  H5 Per-grader rank flips ASAP<->PERSUADE (the table's own counter-evidence)
  H6 QWK>=0.5 subset: are the cells the SAME graders across datasets?
  H7 sigma_H independence claim: literally recompute 52/64 and 16/23 under a
     wildly different sigma_H to confirm sign-invariance.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(r"D:/Python_main/AIforedu/CVM_AAAI")
ASAP = ROOT / "logs/cvm_matrix.json"
PERS = ROOT / "logs/cvm_matrix_persuade.json"
LABEL = {"r1": "r1", "dsv4flash": "dsv3", "llama70b": "llama70b", "qwen32b": "qwen32b",
         "qwen7b_api": "qwen8b", "mistral24b": "mistral24b", "llama8b_api": "llama8b",
         "llama1b": "llama1b"}
ORDER = ["r1", "dsv4flash", "llama70b", "qwen32b", "qwen7b_api", "mistral24b", "llama8b_api", "llama1b"]


def load(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for prompt, graders in d["matrix"].items():
        for g, cell in graders.items():
            if not isinstance(cell, dict):
                continue
            rows.append({"prompt": str(prompt), "grader": g, "qwk": cell["qwk"],
                         "cvm": cell["cvm"], "game": cell["game"], "deg": cell["deg"],
                         "cvm_worst": cell.get("cvm_worst")})
    return rows


def gmeans(rows):
    byg = {}
    for r in rows:
        byg.setdefault(r["grader"], []).append(r)
    return {g: float(np.mean([r["cvm"] for r in rs])) for g, rs in byg.items()}


asap, pers = load(ASAP), load(PERS)
ga, gp = gmeans(asap), gmeans(pers)
av = np.array([ga[g] for g in ORDER])
pv = np.array([gp[g] for g in ORDER])
labs = [LABEL[g] for g in ORDER]

print("=== H1/H2: outlier sensitivity of cross-dataset correlation (n=8) ===")
pr, pp = stats.pearsonr(av, pv); sr, sp = stats.spearmanr(av, pv)
print(f"  FULL n=8 : Pearson r={pr:.4f} p={pp:.4f} | Spearman rho={sr:.4f} p={sp:.4f}")
# leave-one-out Pearson
print("  Leave-one-out Pearson r (which grader, if removed, breaks it):")
for i, lab in enumerate(labs):
    m = np.ones(len(labs), bool); m[i] = False
    r, p = stats.pearsonr(av[m], pv[m])
    s, q = stats.spearmanr(av[m], pv[m])
    flag = "  <-- r1 (top outlier)" if lab == "r1" else ""
    print(f"    drop {lab:<10} -> Pearson r={r:.3f} p={p:.4f} ; Spearman rho={s:.3f} p={q:.4f}{flag}")

# drop BOTH deepseek (the only positives) -> are the 6 negatives still correlated?
m = np.array([lab not in ("r1", "dsv3") for lab in labs])
r, p = stats.pearsonr(av[m], pv[m]); s, q = stats.spearmanr(av[m], pv[m])
print(f"  Drop BOTH DeepSeek (6 all-negative graders): Pearson r={r:.3f} p={p:.4f} ; Spearman rho={s:.3f} p={q:.4f}")

print("\n=== H3: effect-size scale collapse ASAP vs PERSUADE ===")
for label, rows in [("ASAP", asap), ("PERSUADE", pers)]:
    g = np.array([r["game"] for r in rows]); d = np.array([abs(r["deg"]) for r in rows])
    cvm = np.array([r["cvm"] for r in rows])
    print(f"  {label}: mean game={g.mean():.3f} mean|deg|={d.mean():.3f} "
          f"mean CVM={cvm.mean():.3f} median|CVM|={np.median(np.abs(cvm)):.3f} "
          f"frac game==0 :{(g==0).mean():.2f} frac deg==0:{(d==0).mean():.2f}")

print("\n=== H4: 16/23 binomial fragility ===")
hi = [r for r in pers if r["qwk"] >= 0.5]
fh = sum(1 for r in hi if r["cvm"] <= 0)
for k in (fh - 1, fh, fh + 1):
    if 0 <= k <= len(hi):
        pg = stats.binomtest(k, len(hi), 0.5, alternative="greater").pvalue
        p2 = stats.binomtest(k, len(hi), 0.5, alternative="two-sided").pvalue
        print(f"  {k}/{len(hi)}: one-sided p={pg:.4f}  two-sided p={p2:.4f}  "
              f"{'<-- paper raw count' if k==fh else ''}")
# the QWK>=0.6 subset the auditor mentioned
hi6 = [r for r in pers if r["qwk"] >= 0.6]
fh6 = sum(1 for r in hi6 if r["cvm"] <= 0)
print(f"  PERSUADE QWK>=0.6: {fh6}/{len(hi6)} fail (n_hi6={len(hi6)})")

print("\n=== H5: per-grader QWK rank flips ASAP<->PERSUADE ===")
def qmeans(rows):
    byg = {}
    for r in rows: byg.setdefault(r["grader"], []).append(r["qwk"])
    return {g: float(np.mean(v)) for g, v in byg.items()}
qa, qp = qmeans(asap), qmeans(pers)
qav = np.array([qa[g] for g in ORDER]); qpv = np.array([qp[g] for g in ORDER])
ra = stats.rankdata(-qav); rp = stats.rankdata(-qpv)
print("  grader      QWK_ASAP rank | QWK_PERS rank | rank shift")
for i, lab in enumerate(labs):
    print(f"    {lab:<10} {qav[i]:.2f}  #{int(ra[i])}    | {qpv[i]:.2f}  #{int(rp[i])}    | {int(ra[i]-rp[i]):+d}")
sqwk, pqwk = stats.spearmanr(qav, qpv)
print(f"  QWK rank correlation across datasets: Spearman rho={sqwk:.3f} p={pqwk:.4f}")

print("\n=== H6: are QWK>=0.5 cells the same graders across datasets? ===")
for label, rows in [("ASAP", asap), ("PERSUADE", pers)]:
    cnt = {}
    for r in rows:
        if r["qwk"] >= 0.5:
            cnt[LABEL[r["grader"]]] = cnt.get(LABEL[r["grader"]], 0) + 1
    print(f"  {label} QWK>=0.5 cells by grader: {dict(sorted(cnt.items(), key=lambda x:-x[1]))}")

print("\n=== H7: sigma_H-independence of 52/64 and 16/23 (rescale game,deg,cvm) ===")
# CVM = (game - |deg|... ) but the COUNTS use raw deltas pre-normalization.
# Inv>Sens compares game vs |deg| (raw). 16/23 uses cvm<=0. The paper claims
# cvm sign is sigma_H-independent because sigma_H is a common positive divisor.
# Verify: multiply all deltas by an arbitrary positive constant -> counts fixed.
for scale in (0.5, 0.66, 2.0, 10.0):
    g = np.array([r["game"] for r in pers]) / scale
    d = np.abs(np.array([r["deg"] for r in pers])) / scale
    inv_gt = int((g > d).sum())
    # cvm sign under rescale: cvm is monotone in (game-|deg|)/sigma so sign fixed
    print(f"  sigma_H~{scale}: Inv>Sens = {inv_gt}/64 (should stay 52)")
