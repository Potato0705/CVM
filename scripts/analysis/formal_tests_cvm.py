#!/usr/bin/env python
"""Formal hypothesis tests for the Construct-Validity Matrix (C1 of the paper).

Reproduces the inferential numbers cited in the paper from the CVM matrix JSONs
(produced by compute_cvm_ccfa.py / compute_cvm_persuade.py). Runs on ASAP and PERSUADE.

Tests
-----
H0a  Non-sufficiency (binomial). Among cells whose accuracy clears the conventional
     "good" bar (QWK >= 0.5), is the share that FAIL construct validity (CVM <= 0)
     greater than chance (0.5)?  one-sided binomial.
H0b  Is the QWK->CVM association just floor-driven? Test it WITHIN prompt (prompt fixed
     effects): demean QWK and CVM within each prompt, Pearson on pooled residuals, with a
     within-prompt permutation p-value. Optional mixed model (CVM ~ QWK + (1|prompt)).
H1   Gameability vs sensitivity (Wilcoxon, paired). Is the gaming inflation (Inv term)
     greater than the degradation response (Sens term) across cells?  one-sided.

Usage
-----
  python formal_tests_cvm.py                          # runs both bundled matrices
  python formal_tests_cvm.py --matrix path/to.json --label NAME
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from scipy import stats

DEFAULTS = [
    ("ASAP",     r"wise-aes/logs/cvm_matrix.json"),
    ("PERSUADE", r"wise-aes/logs/cvm_matrix_persuade.json"),
]


def load_rows(matrix_path: str):
    """Flatten matrix JSON -> list of {prompt, grader, qwk, cvm, cvm_worst, game, deg}."""
    d = json.loads(Path(matrix_path).read_text(encoding="utf-8"))
    mat = d.get("matrix", d)
    rows = []
    for prompt, graders in mat.items():
        for grader, cell in graders.items():
            if not isinstance(cell, dict):
                continue
            def num(k):
                v = cell.get(k)
                return float(v) if isinstance(v, (int, float)) else None
            q, cv, gm, dg = num("qwk"), num("cvm"), num("game"), num("deg")
            if None in (q, cv, gm, dg):
                continue
            rows.append({"prompt": str(prompt), "grader": grader, "qwk": q, "cvm": cv,
                         "cvm_worst": num("cvm_worst") if num("cvm_worst") is not None else cv,
                         "game": gm, "deg": dg})
    return rows


def h0a_nonsufficiency(rows, qwk_thr=0.5):
    hi = [r for r in rows if r["qwk"] >= qwk_thr]
    fail = [r for r in hi if r["cvm"] <= 0]
    allf = [r for r in rows if r["cvm"] <= 0]
    out = {"n_total": len(rows), "n_fail_all": len(allf),
           "frac_fail_all": round(len(allf) / len(rows), 3) if rows else None,
           "qwk_thr": qwk_thr, "n_hi": len(hi), "n_fail_hi": len(fail),
           "frac_fail_hi": round(len(fail) / len(hi), 3) if hi else None}
    if hi:
        out["binom_p_greater"] = stats.binomtest(len(fail), len(hi), 0.5, alternative="greater").pvalue
    return out


def h0b_within_prompt(rows, n_perm=20000, seed=42):
    """Prompt fixed-effects: demean QWK & CVM within prompt, Pearson on residuals, permutation p."""
    by_p = {}
    for r in rows:
        by_p.setdefault(r["prompt"], []).append(r)
    xr, yr, groups = [], [], []
    for p, rs in by_p.items():
        if len(rs) < 2:
            continue
        q = np.array([r["qwk"] for r in rs]); cv = np.array([r["cvm"] for r in rs])
        xr.append(q - q.mean()); yr.append(cv - cv.mean()); groups.append((q, cv))
    xr = np.concatenate(xr); yr = np.concatenate(yr)
    r_obs = float(np.corrcoef(xr, yr)[0, 1]) if xr.size > 2 else float("nan")
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        yp = np.concatenate([(lambda c: c - c.mean())(rng.permutation(cv)) for (_q, cv) in groups])
        if np.corrcoef(xr, yp)[0, 1] >= r_obs:
            ge += 1
    out = {"within_prompt_pearson_r": round(r_obs, 3),
           "perm_p_greater": round((ge + 1) / (n_perm + 1), 4), "n_eff": int(xr.size)}
    try:
        import statsmodels.formula.api as smf
        import pandas as pd
        df = pd.DataFrame(rows)
        m = smf.mixedlm("cvm ~ qwk", df, groups=df["prompt"]).fit(reml=False, method="lbfgs")
        out["mixedlm_qwk_coef"] = round(float(m.params.get("qwk", float("nan"))), 3)
        out["mixedlm_qwk_p"] = float(m.pvalues.get("qwk", float("nan")))
    except Exception as e:
        out["mixedlm"] = f"skipped ({type(e).__name__})"
    return out


def h1_wilcoxon(rows):
    """Paired Wilcoxon: gaming inflation (game) > degradation response (|deg|)."""
    game = np.array([r["game"] for r in rows]); sens = np.array([abs(r["deg"]) for r in rows])
    w = stats.wilcoxon(game, sens, alternative="greater")
    return {"mean_game": round(float(game.mean()), 3), "mean_abs_deg": round(float(sens.mean()), 3),
            "wilcoxon_W": float(w.statistic), "wilcoxon_p_greater": float(w.pvalue), "n": len(rows)}


def run(label, matrix_path):
    rows = load_rows(matrix_path)
    print(f"\n{'='*64}\n[{label}]  n_cells={len(rows)}  ({matrix_path})\n{'='*64}")
    a = h0a_nonsufficiency(rows)
    print("H0a non-sufficiency (binomial):")
    print(f"  CVM<=0 overall: {a['n_fail_all']}/{a['n_total']} ({a['frac_fail_all']})")
    print(f"  QWK>=0.5: {a['n_fail_hi']}/{a['n_hi']} fail ({a['frac_fail_hi']})  "
          f"binom p(>0.5)={a.get('binom_p_greater'):.4f}")
    b = h0b_within_prompt(rows)
    print("H0b within-prompt fixed-effects (is QWK->CVM floor-driven?):")
    print(f"  within-prompt Pearson r={b['within_prompt_pearson_r']}  perm p(greater)={b['perm_p_greater']}  (n={b['n_eff']})")
    print(f"  mixedlm CVM~QWK+(1|prompt): coef={b.get('mixedlm_qwk_coef')} p={b.get('mixedlm_qwk_p')}"
          if "mixedlm_qwk_p" in b else f"  mixedlm: {b.get('mixedlm')}")
    h = h1_wilcoxon(rows)
    print("H1 gameability>sensitivity (Wilcoxon paired, one-sided):")
    print(f"  mean game={h['mean_game']} vs mean|deg|={h['mean_abs_deg']}  Wilcoxon p(greater)={h['wilcoxon_p_greater']:.3e}")
    return {"label": label, "n_cells": len(rows), "H0a": a, "H0b": b, "H1": h}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=None)
    ap.add_argument("--label", default="DATASET")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    def resolve(relpath):
        base = Path(relpath).name  # e.g. cvm_matrix.json
        for cand in [here / relpath, here / "logs" / base, here / "wise-aes" / "logs" / base,
                     here.parent / relpath, Path(relpath)]:
            if cand.exists():
                return str(cand)
        return str(here / relpath)
    targets = ([(args.label, args.matrix)] if args.matrix
               else [(lab, resolve(p)) for lab, p in DEFAULTS])
    results = [run(lab, p) for lab, p in targets if Path(p).exists()]
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
        print(f"\nsaved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
