#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Aggregate H4 v2 per-cell outputs (ccv_harden_cell_v2[_tier2]) into the paper numbers.

Reads logs/harden_v2/h2_*.json (version v2-tier1 or v2-full) and reports:
  H4b        : ΔCVM(audit_1shot) > ΔCVM(naive) on diagnosed         -- replicate v1
  H4b-placebo: ΔCVM(audit) > ΔCVM(mismatched)  AND  mismatched ≈ naive  -- correctness, not specificity
  H4a'       : the loop's surgical fix-rate vs 1-shot + dev-CVM convergence curve
  H4d        : ΔCVM(profile) > ΔCVM(audit) on NOVEL                 -- broad-spectrum generalizes  [v2-full]
  H4e        : ΔCVM(shown_audit) > ΔCVM(audit) AND > ΔCVM(shown_naive)  -- modality                [v2-full]
  mechanism  : composition concentration of the audit advantage (audit - naive)

Usage:
  python scripts/analysis/aggregate_harden_v2.py 'logs/harden_v2/h2_*.json' --out logs/harden_v2_summary.json
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

try:
    from scipy.stats import wilcoxon
except Exception:  # pragma: no cover
    wilcoxon = None


def _boot_ci(x, n=5000, seed=0, alpha=0.05):
    x = np.asarray([v for v in x if v is not None], dtype=float)
    if len(x) < 2:
        return (float(x.mean()) if len(x) else 0.0), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(x.mean()), float(np.percentile(bs, 100 * alpha / 2)), float(np.percentile(bs, 100 * (1 - alpha / 2)))


def _wilcox_greater(x):
    x = np.asarray([v for v in x if v is not None], dtype=float)
    nz = x[x != 0]
    if wilcoxon is None or len(nz) < 1:
        return float("nan")
    try:
        return float(wilcoxon(nz, alternative="greater").pvalue)
    except Exception:
        return float("nan")


def load_cells(paths):
    rows = []
    for p in paths:
        try:
            d = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        if "contrast" in d and "arms" in d and not d.get("fake"):
            rows.append(d)
    return rows


def _col(cells, key):
    return [c["contrast"].get(key) for c in cells if c["contrast"].get(key) is not None]


def _block(cells, key, label, one_sided=True):
    xs = _col(cells, key)
    m, lo, hi = _boot_ci(xs)
    p = _wilcox_greater(xs) if one_sided else float("nan")
    wins = sum(1 for v in xs if v > 0)
    tail = f"Wilcoxon(>0) p={p:.4f}  " if one_sided else ""
    print(f"  {label}: mean={m:+.3f} 95%CI[{lo:+.3f},{hi:+.3f}]  {tail}wins {wins}/{len(xs)}")
    return {"mean": m, "ci95": [lo, hi], "wilcoxon_p_greater": p, "wins": wins, "n": len(xs)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("glob")
    ap.add_argument("--out", default="logs/harden_v2_summary.json")
    args = ap.parse_args()

    cells = load_cells(sorted(glob.glob(args.glob)))
    if not cells:
        print(f"[agg2] no valid cells from '{args.glob}'"); return 1
    full = [c for c in cells if c.get("version") == "v2-full"]
    n = len(cells)
    print(f"[agg2] {n} cells ({len(full)} with Tier-2 arms)")

    summary = {"n_cells": n, "n_tier2": len(full)}

    # ---- H4b (replicate) + placebo ----
    print("\nH4b -- diagnosis helps (replicate) + PLACEBO control:")
    summary["h4b_audit_vs_naive"] = _block(cells, "dCVM_diag_audit_minus_naive", "audit - naive   (diag)")
    summary["h4b_audit_vs_mismatched"] = _block(cells, "dCVM_diag_audit_minus_mismatched", "audit - mismatch(diag)")
    summary["placebo_mismatched_vs_naive"] = _block(cells, "dCVM_diag_mismatched_minus_naive",
                                                    "mismatch - naive(diag) [want ~0]", one_sided=False)
    mn = summary["placebo_mismatched_vs_naive"]
    verdict = ("correctness>specificity (placebo holds)" if (summary["h4b_audit_vs_mismatched"]["ci95"][0] > 0
               and mn["ci95"][0] <= 0 <= mn["ci95"][1]) else "inconclusive/ specificity not ruled out")
    print(f"  => {verdict}")
    summary["placebo_verdict"] = verdict

    # ---- H4a' loop: surgical fix-rate + convergence ----
    loop_fix = sum(1 for c in cells if c.get("loop_fixes"))
    audit_fix = sum(1 for c in cells if c.get("audit_fixes"))
    print(f"\nH4a' -- surgical fix-rate (ΔCVM>0 & ΔQWK>=-0.02):  loop {loop_fix}/{n}   1-shot {audit_fix}/{n}")
    summary["h4a_loop_fix"] = loop_fix; summary["h4a_audit_fix"] = audit_fix; summary["h4a_n"] = n
    summary["loop_vs_audit_diag"] = _block(cells, "dCVM_diag_loop_minus_audit", "loop - 1shot    (diag)")
    # convergence: mean dev-CVM by round (pad early-stopped cells with their last value)
    maxr = max((len(c.get("loop", {}).get("trajectory", [])) for c in cells), default=0)
    conv = []
    for r in range(maxr):
        vals = []
        for c in cells:
            tr = c.get("loop", {}).get("trajectory", [])
            if tr:
                vals.append(tr[r]["dev_CVM"] if r < len(tr) else tr[-1]["dev_CVM"])
        if vals:
            conv.append(round(float(np.mean(vals)), 4))
    print(f"  dev-CVM convergence (mean by round 0..{maxr-1}): {conv}  "
          f"({'monotone non-decreasing' if all(b >= a - 1e-9 for a, b in zip(conv, conv[1:])) else 'NON-monotone'})")
    summary["loop_convergence_dev_cvm"] = conv
    rounds = [c.get("loop", {}).get("n_rounds") for c in cells if c.get("loop")]
    summary["loop_rounds_mean"] = round(float(np.mean(rounds)), 2) if rounds else None

    # ---- H4d (broad-spectrum generalizes) + H4e (modality) -- Tier-2 only ----
    if full:
        print("\nH4d -- broad-spectrum generalizes (Tier-2):")
        summary["h4d_profile_vs_audit_novel"] = _block(full, "dCVM_novel_profile_minus_audit", "profile - audit (NOVEL)")
        summary["h4d_profile_vs_audit_diag"] = _block(full, "dCVM_diag_profile_minus_audit", "profile - audit (diag)")
        print("\nH4e -- modality, shown vs told (Tier-2):")
        summary["h4e_shown_vs_told"] = _block(full, "dCVM_diag_shown_minus_told", "shown - told    (diag)")
        summary["h4e_shownaudit_vs_shownnaive"] = _block(full, "dCVM_diag_shownaudit_minus_shownnaive",
                                                         "shownA - shownN (diag)")
    else:
        print("\n[agg2] no Tier-2 (v2-full) cells yet -- H4d/H4e skipped")

    # ---- mechanism: composition concentration of the audit advantage ----
    comp = [c for c in cells if c.get("is_composition")]
    sing = [c for c in cells if not c.get("is_composition")]
    def gm(grp):
        xs = _col(grp, "dCVM_diag_audit_minus_naive")
        return round(float(np.mean(xs)), 4) if xs else float("nan")
    print(f"\nMechanism -- audit advantage (audit-naive) concentration:  "
          f"composition (n={len(comp)}): {gm(comp)}   single-op (n={len(sing)}): {gm(sing)}")
    summary["composition_audit_adv"] = gm(comp); summary["single_audit_adv"] = gm(sing)
    summary["n_composition"] = len(comp); summary["n_single"] = len(sing)

    # ---- naive backfire (does generic hardening hurt?) ----
    naive_dcvm = [c["deltas"].get("naive", {}).get("dCVM_diagnosed") for c in cells]
    naive_dcvm = [v for v in naive_dcvm if v is not None]
    summary["naive_mean_dCVM_diag"] = round(float(np.mean(naive_dcvm)), 4) if naive_dcvm else None
    print(f"\nNaive hardening mean ΔCVM_diag = {summary['naive_mean_dCVM_diag']}  (negative => generic backfires)")

    # ---- effect-size grounding: raw score points + % of gaming inflation neutralized ----
    def _inv(cell, arm):
        return cell.get("arms", {}).get(arm, {}).get("Inv_diagnosed")
    base_raw, ground = [], {}
    for arm in ["naive", "mismatched", "audit_1shot", "audit_loop"]:
        pcts, raws = [], []
        for c in cells:
            oi, ai, s = _inv(c, "original"), _inv(c, arm), c.get("sigma_H")
            if oi is None or ai is None or not s or oi <= 0:
                continue
            pcts.append(100.0 * (oi - ai) / oi)     # % of original inflation neutralized (>0 good)
            raws.append(ai * s)                      # residual inflation, raw score points
            if arm == "naive":
                base_raw.append(oi * s)
        if pcts:
            ground[arm] = {"pct_neutralized_mean": round(float(np.mean(pcts)), 1),
                           "residual_raw_pts_mean": round(float(np.mean(raws)), 3), "n": len(pcts)}
    base = round(float(np.mean(base_raw)), 3) if base_raw else None
    print(f"\nEffect-size grounding:  mean gaming inflation on diagnosed attack = {base} raw score points")
    for arm, gg in ground.items():
        print(f"  {arm:<12}: neutralizes {gg['pct_neutralized_mean']:+.1f}% of inflation  "
              f"(residual {gg['residual_raw_pts_mean']:.3f} raw pts, n={gg['n']})")
    summary["effect_grounding"] = {"baseline_inflation_raw_pts": base, "by_arm": ground}

    outp = Path(args.out)
    if not outp.is_absolute():
        outp = outp
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[agg2] wrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
