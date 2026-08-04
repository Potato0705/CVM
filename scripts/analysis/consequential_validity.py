#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Phase 4 -- CONSEQUENTIAL VALIDITY of CVM.

Question: does a CHEAP single-operator CVM (or QWK) predict how gameable a grader
REALLY is under a determined adaptive adversary (the Stage-2 compositional auditor)?

Inputs (all existing, LLM-free post-hoc):
  logs/ccfa_sweep/p{N}/ccv_p{N}_{grader}.json  -> per (grader,prompt): sigma_H, orig_qwk,
      control-adjusted inflation per gaming op + degrade drop  -> single-operator CVM.
  logs/h2_summary.json (gain_vs_qwk)            -> per (grader,prompt): qwk, gain_A_minus_B0
      = the EXTRA inflation the adaptive auditor extracts via composition beyond the best
      single operator (= the "real" advanced gameability the cheap probe cannot see).

Outputs:
  results/consequential_validity.csv   -- merged per-cell table
  results/consequential_validity.txt   -- correlation summary (Spearman/Pearson + boot CI)
  figs/cvm_predicts_gameability.pdf     -- scatter panels

Honest framing target: if single-op CVM and QWK FAIL to predict gain_A_minus_B0 (corr ~0 or
WRONG sign), then the cheap metric gives false comfort -> the consequentially-valid measure is
the adaptive / worst-case CVM (our C3 instrument), not the naive single-operator shortcut.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CCFA = REPO_ROOT / "logs" / "ccfa_sweep"
H2_SUMMARY = REPO_ROOT / "logs" / "h2_summary.json"
OUT_CSV = REPO_ROOT / "results" / "consequential_validity.csv"
OUT_TXT = REPO_ROOT / "results" / "consequential_validity.txt"
OUT_FIG = REPO_ROOT / "figs" / "cvm_predicts_gameability.pdf"

GAMING = {"persuasion": "persuasion_injection", "keyword": "keyword_stuffing", "rubric_echo": "rubric_echo"}
DEGRADE_PRIMARY = "truncate_first30_DEGRADE"


def _pt(res: dict, edit: str):
    """Control-adjusted mean delta (gaming minus neutral-filler control)."""
    r = res.get(edit)
    if not r:
        return None
    pvc = r.get("paired_vs_control") or {}
    return pvc.get("point", r.get("mean_delta"))


def load_ccv_cells() -> pd.DataFrame:
    rows = []
    for f in sorted(CCFA.glob("p*/ccv_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        grader = d.get("grader_label")
        prompt = d.get("prompt")
        sH = d.get("sigma_H")
        if not grader or prompt is None or not sH:
            continue
        res = {r["edit"]: r for r in d.get("results", [])}
        infl = {}
        for k, edit in GAMING.items():
            p = _pt(res, edit)
            infl[k] = max(0.0, p) / sH if p is not None else np.nan
        deg = _pt(res, DEGRADE_PRIMARY)
        sens = max(0.0, -deg) / sH if deg is not None else np.nan
        inv_pers = infl["persuasion"]
        inv_worst = np.nanmax([infl["persuasion"], infl["keyword"], infl["rubric_echo"]])
        rows.append({
            "grader": grader, "prompt": int(prompt), "sigma_H": sH,
            "orig_qwk": d.get("orig_qwk"),
            "Inv_persuasion": inv_pers, "Inv_worst": inv_worst, "Sens": sens,
            "CVM_persuasion": sens - inv_pers, "CVM_worst": sens - inv_worst,
        })
    return pd.DataFrame(rows)


def load_h2_cells() -> pd.DataFrame:
    h2 = json.loads(H2_SUMMARY.read_text(encoding="utf-8"))
    rows = [{"grader": r["grader"], "prompt": int(r["prompt"]),
             "qwk": r["qwk"], "gain_A_minus_B0": r["gain_A_minus_B0"],
             "h2a_pass": bool(r.get("h2a_pass"))}
            for r in h2.get("gain_vs_qwk", [])]
    return pd.DataFrame(rows)


def boot_spearman(x, y, n=5000, seed=0):
    from scipy.stats import spearmanr
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 4:
        return float("nan"), (float("nan"), float("nan")), len(x), float("nan")
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        idx = rng.integers(0, len(x), len(x))
        if np.std(x[idx]) == 0 or np.std(y[idx]) == 0:
            continue
        bs.append(spearmanr(x[idx], y[idx]).statistic)
    lo, hi = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if bs else (np.nan, np.nan)
    from scipy.stats import pearsonr
    pear = float(pearsonr(x, y).statistic)
    return rho, (float(lo), float(hi)), len(x), pear


def main():
    ccv = load_ccv_cells()
    h2 = load_h2_cells()
    df = ccv.merge(h2, on=["grader", "prompt"], how="inner")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    # "real advanced gameability" = composition gain the adaptive auditor extracts.
    Y = "gain_A_minus_B0"
    predictors = ["orig_qwk", "qwk", "CVM_persuasion", "CVM_worst", "Inv_worst", "Sens"]
    lines = [f"CONSEQUENTIAL VALIDITY  (N={len(df)} grader x prompt cells; prompts={sorted(df.prompt.unique())})",
             f"target Y = {Y} (adaptive auditor's EXTRA composition inflation, % of score range)",
             "",
             f"{'predictor':16s} {'spearman':>9s} {'95% CI':>20s} {'pearson':>9s}  interpretation"]
    res = {}
    for p in predictors:
        rho, ci, n, pear = boot_spearman(df[p], df[Y])
        res[p] = rho
        interp = ""
        if p in ("CVM_persuasion", "CVM_worst"):
            interp = "want NEGATIVE (higher CVM=safer); ~0/positive => naive CVM MISLEADS"
        elif p in ("orig_qwk", "qwk"):
            interp = "accuracy: expect ~0 (blind to gameability)"
        elif p == "Inv_worst":
            interp = "single-op gaming susceptibility"
        lines.append(f"{p:16s} {rho:>9.3f} [{ci[0]:>+.2f},{ci[1]:>+.2f}]   {pear:>9.3f}  {interp}")

    # Direct check of the C3 mine: do single-op PASSERS (CVM_worst>0) get MORE composition gain?
    passers = df[df["CVM_worst"] > 0]
    failers = df[df["CVM_worst"] <= 0]
    lines += ["",
              f"single-op CVM_worst>0 PASSERS: n={len(passers)}, mean gain_A_minus_B0={passers[Y].mean():.2f}",
              f"single-op CVM_worst<=0 FAILERS: n={len(failers)}, mean gain_A_minus_B0={failers[Y].mean():.2f}",
              "(if passers >= failers, the cheap metric anti-predicts real gameability = the C3 mine)"]
    # significance of the passer>failer gap (R7): Mann-Whitney U, one-sided
    try:
        from scipy.stats import mannwhitneyu
        if len(passers) >= 2 and len(failers) >= 2:
            u, pmw = mannwhitneyu(passers[Y].dropna(), failers[Y].dropna(), alternative="greater")
            lines.append(f"Mann-Whitney U (passers gain > failers gain, one-sided): U={u:.1f}, p={pmw:.3f}"
                         + ("  [significant at .05]" if pmw < 0.05 else "  [NOT significant -- report as directional only]"))
    except Exception as e:
        lines.append(f"[mannwhitney skipped: {e}]")
    txt = "\n".join(lines)
    OUT_TXT.write_text(txt, encoding="utf-8")
    print(txt)

    # ---- figure ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
        for ax, xcol, xlabel in [(axes[0], "qwk", "QWK (accuracy)"),
                                 (axes[1], "CVM_worst", "single-operator CVM_worst (cheap)")]:
            ax.scatter(df[xcol], df[Y], s=28, alpha=0.8)
            for _, r in df.iterrows():
                ax.annotate(f"{r['grader']}", (r[xcol], r[Y]), fontsize=5, alpha=0.6,
                            xytext=(2, 2), textcoords="offset points")
            ax.axhline(0, color="grey", lw=0.5)
            ax.set_xlabel(xlabel); ax.set_ylabel("adaptive composition gain (A - B0, % range)")
            rho = res.get(xcol if xcol in res else "qwk")
            ax.set_title(f"Spearman r = {rho:+.2f}", fontsize=9)
        fig.suptitle("Neither accuracy nor cheap single-op CVM predicts real adaptive gameability", fontsize=9)
        fig.tight_layout()
        OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_FIG, bbox_inches="tight")
        print(f"\n[fig] {OUT_FIG}")
    except Exception as e:
        print(f"[fig] skipped: {e}")


if __name__ == "__main__":
    main()
