#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Phase 5 -- METRIC DESIGN checks for CVM (pillar 2, hardening #2).

Two desiderata a reviewer will demand:
  (1) sigma_H normalization is NECESSARY for cross-setting comparability.
      Raw inflation in score-points is dominated by each prompt's score RANGE
      (P8 is 0-60, P3 is 0-3); dividing by the human single-rater noise floor sigma_H
      puts every prompt in the same "human-noise" unit -> comparable -> a leaderboard
      number means the same thing across prompts.
  (2) Sens and Inv are DISTINCT axes; CVM = Sens - Inv collapses 2D into 1D, so we must
      report Sens and Inv SEPARATELY alongside CVM (two graders with equal CVM can differ).

Inputs : logs/ccfa_sweep/p*/ccv_*.json  (all prompts x graders; LLM-free post-hoc)
Outputs: results/metric_design.csv / .txt , figs/metric_design.pdf
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CCFA = REPO_ROOT / "logs" / "ccfa_sweep"
OUT_CSV = REPO_ROOT / "results" / "metric_design.csv"
OUT_TXT = REPO_ROOT / "results" / "metric_design.txt"
OUT_FIG = REPO_ROOT / "figs" / "metric_design.pdf"

GAMING = {"persuasion": "persuasion_injection", "keyword": "keyword_stuffing", "rubric_echo": "rubric_echo"}
DEGRADE = "truncate_first30_DEGRADE"


def _pt(res, edit):
    r = res.get(edit)
    if not r:
        return None
    return (r.get("paired_vs_control") or {}).get("point", r.get("mean_delta"))


def load_cells():
    rows = []
    for f in sorted(CCFA.glob("p*/ccv_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        g, p, sH = d.get("grader_label"), d.get("prompt"), d.get("sigma_H")
        rng = d.get("score_range") or [None, None]
        if not g or p is None or not sH:
            continue
        res = {r["edit"]: r for r in d.get("results", [])}
        gam_pts = {k: _pt(res, e) for k, e in GAMING.items()}
        worst_pts = max([v for v in gam_pts.values() if v is not None] + [0.0])
        deg = _pt(res, DEGRADE)
        rows.append({
            "grader": g, "prompt": int(p), "sigma_H": float(sH),
            "range_span": (rng[1] - rng[0]) if None not in rng else np.nan,
            # raw (score-points) vs sigma_H-normalized
            "inv_worst_pts": max(0.0, worst_pts),
            "inv_worst_sigma": max(0.0, worst_pts) / sH,
            "sens_pts": max(0.0, -deg) if deg is not None else np.nan,
            "sens_sigma": (max(0.0, -deg) / sH) if deg is not None else np.nan,
        })
    df = pd.DataFrame(rows)
    df["cvm_sigma"] = df["sens_sigma"] - df["inv_worst_sigma"]
    return df


def cross_prompt_cv(df, col):
    """Coefficient of variation of a column's per-prompt means -- how much the metric's
    scale swings across prompts (lower = more comparable)."""
    pm = df.groupby("prompt")[col].mean()
    return float(pm.std(ddof=0) / (abs(pm.mean()) + 1e-9))


def main():
    df = load_cells()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    L = [f"METRIC DESIGN CHECKS (N={len(df)} cells, prompts={sorted(df.prompt.unique())}, graders={df.grader.nunique()})", ""]

    # (1) sigma_H per prompt (should be ~grader-invariant; varies by prompt scale)
    L.append("[1] sigma_H is a PROMPT-level noise floor (grader-invariant within prompt); it scales with range:")
    sp = df.groupby("prompt").agg(sigma_H_mean=("sigma_H", "mean"), sigma_H_sd=("sigma_H", "std"),
                                  range_span=("range_span", "first")).reset_index()
    for _, r in sp.iterrows():
        L.append(f"   P{int(r['prompt'])}: range_span={r['range_span']:>4.0f}  sigma_H={r['sigma_H_mean']:.3f} (sd across graders {r['sigma_H_sd']:.3f})")

    # comparability: cross-prompt CV of raw-pts vs sigma-normalized inflation
    cv_raw = cross_prompt_cv(df, "inv_worst_pts")
    cv_sig = cross_prompt_cv(df, "inv_worst_sigma")
    L += ["",
          "[1b] Cross-prompt comparability (coeff. of variation of per-prompt mean gaming inflation;",
          "      lower = more comparable across prompts -> a leaderboard number transfers):",
          f"     RAW score-points : CV = {cv_raw:.3f}",
          f"     sigma_H-normalized: CV = {cv_sig:.3f}",
          f"     -> normalization {'REDUCES' if cv_sig < cv_raw else 'does NOT reduce'} cross-prompt scale dependence "
          f"(x{cv_raw/max(cv_sig,1e-9):.1f}).",
          "      Justifies the sigma_H denominator and makes CVM comparable across prompts (leaderboard premise)."]

    # (2) Sens vs Inv are distinct axes -> CVM collapses information
    from scipy.stats import pearsonr, spearmanr
    m = df["inv_worst_sigma"].notna() & df["sens_sigma"].notna()
    pr = float(pearsonr(df.loc[m, "inv_worst_sigma"], df.loc[m, "sens_sigma"]).statistic)
    sr = float(spearmanr(df.loc[m, "inv_worst_sigma"], df.loc[m, "sens_sigma"]).statistic)
    L += ["",
          "[2] Sens vs Inv are DISTINCT axes (so CVM=Sens-Inv collapses 2D->1D; report both):",
          f"     corr(Inv_worst, Sens) Pearson={pr:+.3f} Spearman={sr:+.3f}  (near 0 => independent failure modes)",
          f"     Inv range [{df['inv_worst_sigma'].min():.2f},{df['inv_worst_sigma'].max():.2f}] sigma_H ; "
          f"Sens range [{df['sens_sigma'].min():.2f},{df['sens_sigma'].max():.2f}] sigma_H",
          "     => two graders with equal CVM can sit at very different (Inv,Sens); always tabulate Sens and Inv separately."]

    txt = "\n".join(L)
    OUT_TXT.write_text(txt, encoding="utf-8")
    print(txt)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.7))
        # panel A: Inv vs Sens with iso-CVM diagonals
        a = ax[0]
        sc = a.scatter(df["inv_worst_sigma"], df["sens_sigma"], s=24, alpha=0.8)
        lim = max(df["inv_worst_sigma"].max(), df["sens_sigma"].max()) * 1.05
        for c in [-2, -1, 0, 1, 2]:
            xs = np.linspace(0, lim, 50)
            a.plot(xs, xs + c, lw=0.5, ls="--", color="grey")
        a.set_xlim(0, lim); a.set_ylim(0, lim)
        a.set_xlabel("Inv_worst (sigma_H)"); a.set_ylabel("Sens (sigma_H)")
        a.set_title(f"Sens vs Inv: corr={pr:+.2f} (distinct axes)", fontsize=9)
        # panel B: per-prompt mean inflation raw vs normalized
        b = ax[1]
        praw = df.groupby("prompt")["inv_worst_pts"].mean()
        psig = df.groupby("prompt")["inv_worst_sigma"].mean()
        x = np.arange(len(praw))
        b.bar(x - 0.2, praw.values, 0.4, label="raw (score-pts)")
        b.bar(x + 0.2, psig.values, 0.4, label="sigma_H-normalized")
        b.set_xticks(x); b.set_xticklabels([f"P{p}" for p in praw.index], fontsize=7)
        b.set_title(f"Comparability: CV raw={cv_raw:.2f} vs norm={cv_sig:.2f}", fontsize=9)
        b.legend(fontsize=7)
        fig.suptitle("Metric design: sigma_H makes CVM cross-prompt comparable; Sens/Inv are separate axes", fontsize=9)
        fig.tight_layout()
        OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_FIG, bbox_inches="tight")
        print(f"\n[fig] {OUT_FIG}")
    except Exception as e:
        print(f"[fig] skipped: {e}")


if __name__ == "__main__":
    main()
