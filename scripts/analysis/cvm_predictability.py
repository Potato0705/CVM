#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Can construct validity (CVM) be predicted from CHEAP proxies, or is the audit necessary?

Method-justification analysis (no API): for each audited cell (grader x prompt) we already have
CVM and QWK. We ask whether CVM---and the binary invalidity flag (CVM<=0)---can be predicted from
cheap, audit-free signals a practitioner would have *before* running the probe battery:
  * QWK (the accuracy/agreement metric AES already reports),
  * model scale (log active params),
  * model family,
  * the prompt's score-scale width.
We deliberately exclude the audit's own outputs (gaming/degradation deltas) to avoid circularity.

If these proxies predict CVM well -> a cheap screen could replace the audit. If they do NOT (low
R^2, leave-one-out invalid-flag accuracy ~ majority baseline) -> construct invalidity is *not*
forecastable from accuracy or scale, so the two-sided audit is necessary, not redundant.

Usage: python scripts/analysis/cvm_predictability.py [logs/cvm_matrix.json]
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
try:
    from scripts.analysis.validate_icar_design import PROMPT_SCORE_RANGES
except Exception:
    PROMPT_SCORE_RANGES = {}

try:
    from scipy.stats import pearsonr, spearmanr
except Exception:
    pearsonr = spearmanr = None

# cheap, audit-free covariates: active param count (B) and family
SIZE_B = {"llama1b": 1, "llama8b_api": 8, "qwen7b_api": 8, "mistral24b": 24,
          "qwen32b": 32, "llama70b": 70, "dsv4flash": 37, "r1": 37}
FAMILY = {"llama1b": "llama", "llama8b_api": "llama", "llama70b": "llama",
          "mistral24b": "mistral", "qwen32b": "qwen", "qwen7b_api": "qwen",
          "dsv4flash": "deepseek", "r1": "deepseek"}


def _corr(x, y):
    if pearsonr is None or len(x) < 3:
        return float("nan"), float("nan")
    return pearsonr(x, y)


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "logs/cvm_matrix.json"
    d = json.loads(path.read_text())
    matrix = d.get("matrix", d)
    rows = []
    for prompt, graders in matrix.items():
        width = None
        try:
            smin, smax = PROMPT_SCORE_RANGES[int(prompt)]
            width = smax - smin
        except Exception:
            pass
        for g, cell in graders.items():
            cvm, qwk = cell.get("cvm"), cell.get("qwk")
            if cvm is None or qwk is None or g not in SIZE_B:
                continue
            rows.append({"prompt": prompt, "grader": g, "cvm": float(cvm), "qwk": float(qwk),
                         "logsize": float(np.log(SIZE_B[g])), "family": FAMILY[g],
                         "range": width, "invalid": 1 if float(cvm) <= 0 else 0})
    n = len(rows)
    print(f"[cvm-predict] {path.name}: {n} cells, {len(set(r['grader'] for r in rows))} graders, "
          f"{len(set(r['prompt'] for r in rows))} prompts")
    if n < 10:
        print("[cvm-predict] too few cells"); return 1

    cvm = np.array([r["cvm"] for r in rows])
    qwk = np.array([r["qwk"] for r in rows])
    logsize = np.array([r["logsize"] for r in rows])
    invalid = np.array([r["invalid"] for r in rows])
    has_rng = all(r["range"] is not None for r in rows)
    rng = np.array([r["range"] if r["range"] is not None else np.nan for r in rows], dtype=float)

    print(f"\n=== invalidity prevalence: {invalid.mean():.0%} of cells have CVM<=0 ===")
    print("=== univariate: does CVM track any cheap proxy? ===")
    r, p = _corr(qwk, cvm);     print(f"  CVM vs QWK       : Pearson r={r:+.2f} (p={p:.3f})")
    r, p = _corr(logsize, cvm); print(f"  CVM vs log(size) : Pearson r={r:+.2f} (p={p:.3f})")
    if has_rng:
        r, p = _corr(rng, cvm); print(f"  CVM vs scale-width: Pearson r={r:+.2f} (p={p:.3f})")

    # multivariate OLS: CVM ~ 1 + qwk + logsize [+ range] + family dummies
    feats = [np.ones(n), qwk, logsize]
    names = ["intercept", "qwk", "logsize"]
    if has_rng:
        feats.append(rng); names.append("range")
    fams = sorted(set(r["family"] for r in rows))
    for fam in fams[1:]:
        feats.append(np.array([1.0 if r["family"] == fam else 0.0 for r in rows])); names.append(f"fam:{fam}")
    X = np.column_stack(feats)
    beta, *_ = np.linalg.lstsq(X, cvm, rcond=None)
    pred = X @ beta
    r2 = 1 - ((cvm - pred) ** 2).sum() / ((cvm - cvm.mean()) ** 2).sum()
    print(f"\n=== multivariate OLS  CVM ~ {' + '.join(names[1:])} ===")
    print(f"  in-sample R^2 = {r2:.2f}")

    # honest out-of-sample: leave-one-out R^2 + invalid-flag accuracy
    loo_pred = np.zeros(n)
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        b, *_ = np.linalg.lstsq(X[tr], cvm[tr], rcond=None)
        loo_pred[i] = X[i] @ b
    loo_r2 = 1 - ((cvm - loo_pred) ** 2).sum() / ((cvm - cvm.mean()) ** 2).sum()
    loo_flag_acc = float(((loo_pred <= 0) == (cvm <= 0)).mean())
    majority = max(invalid.mean(), 1 - invalid.mean())
    print(f"  leave-one-out R^2 = {loo_r2:+.2f}")
    print(f"  leave-one-out invalid-flag accuracy = {loo_flag_acc:.0%}  (majority baseline {majority:.0%})")

    verdict = ("cheap proxies DO predict CVM -> a screen could substitute for the audit"
               if loo_r2 > 0.5 and loo_flag_acc > majority + 0.15
               else "cheap proxies do NOT predict construct validity -> the two-sided audit is "
                    "necessary, not redundant (accuracy and scale carry little information about it)")
    print(f"\n=== VERDICT: {verdict} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
