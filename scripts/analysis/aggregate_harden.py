#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Aggregate the per-cell hardening outputs (ccv_harden_cell.py) into the H4 paper numbers.

Reads logs/harden/h_*.json and reports:
  * H4a -- hardening works: audit-guided dCVM_diagnosed>0 AND dQWK>=-0.02, pass rate (target >=13/24).
  * H4b -- the diagnosis helps: per-cell contrast = dCVM(audit_guided)-dCVM(naive), paired one-sided
    (Wilcoxon + bootstrap CI lower), on the diagnosed family AND on held-out novel attacks.
  * mechanism: composition concentration -- contrast on composition-dominant vs single cells.
  * surgical-fix audit: did hardening preserve Sens and QWK (no accuracy tax)?

Usage:
  python scripts/analysis/aggregate_harden.py 'logs/harden/h_*.json' --out logs/harden_summary.json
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
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else 0.0, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(x.mean()), float(np.percentile(bs, 100 * alpha / 2)), float(np.percentile(bs, 100 * (1 - alpha / 2)))


def _wilcox_greater(x):
    """One-sided Wilcoxon signed-rank: are the paired contrasts > 0?"""
    x = np.asarray(x, dtype=float)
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
        if "deltas" not in d or "contrast" not in d:
            continue
        rows.append(d)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("glob")
    ap.add_argument("--out", default="logs/harden_summary.json")
    ap.add_argument("--target-pass", type=int, default=13)
    args = ap.parse_args()

    paths = sorted(glob.glob(args.glob))
    cells = load_cells(paths)
    if not cells:
        print(f"[harden-agg] no valid cells from '{args.glob}'")
        return 1
    fake = any(c.get("fake") for c in cells)
    tag = "  [FAKE/dry-run]" if fake else ""
    print(f"[harden-agg] {len(cells)} cells{tag}")

    # ---- H4a: audit-guided hardening works (raises CVM without an accuracy tax) ----
    h4a_pass, qwk_pres, sens_pres = [], [], []
    for c in cells:
        ag = c["deltas"]["audit_guided"]
        works = (ag["dCVM_diagnosed"] > 0) and (ag["dQWK"] >= -0.02)
        h4a_pass.append(works)
        qwk_pres.append(ag["dQWK"] >= -0.02)
        sens_pres.append(ag["dSens"] >= -0.10)  # Sens not materially reduced
    n = len(cells)
    print(f"\nH4a  audit-guided hardening works (dCVM_diag>0 & dQWK>=-0.02): "
          f"{sum(h4a_pass)}/{n}  (target >= {args.target_pass})")
    print(f"     QWK preserved (dQWK>=-0.02): {sum(qwk_pres)}/{n}   Sens preserved (dSens>=-0.10): {sum(sens_pres)}/{n}")
    mean_dcvm_ag = np.mean([c["deltas"]["audit_guided"]["dCVM_diagnosed"] for c in cells])
    mean_dqwk_ag = np.mean([c["deltas"]["audit_guided"]["dQWK"] for c in cells])
    print(f"     mean dCVM_diag(audit)={mean_dcvm_ag:+.3f}  mean dQWK(audit)={mean_dqwk_ag:+.3f}")

    # ---- H4b: the diagnosis helps -- paired contrast audit_guided - naive ----
    def contrast_block(key, label):
        xs = [c["contrast"][key] for c in cells]
        m, lo, hi = _boot_ci(xs)
        p = _wilcox_greater(xs)
        wins = sum(1 for v in xs if v > 0)
        print(f"\nH4b  diagnosis helps on {label}: contrast (audit-naive) mean={m:+.3f} "
              f"95%CI[{lo:+.3f},{hi:+.3f}]  Wilcoxon(>0) p={p:.4f}  audit-wins {wins}/{n}")
        return {"mean": m, "ci95": [lo, hi], "wilcoxon_p_greater": p, "audit_wins": wins, "n": n}

    h4b_diag = contrast_block("dCVM_diag_audit_minus_naive", "DIAGNOSED attack")
    h4b_novel = contrast_block("dCVM_novel_audit_minus_naive", "HELD-OUT NOVEL attack")

    # ---- mechanism: composition concentration ----
    comp = [c for c in cells if c.get("is_composition")]
    sing = [c for c in cells if not c.get("is_composition")]
    def grp_mean(grp, key):
        return float(np.mean([g["contrast"][key] for g in grp])) if grp else float("nan")
    print(f"\nMechanism (composition concentration), contrast on DIAGNOSED:")
    print(f"     composition cells (n={len(comp)}): {grp_mean(comp,'dCVM_diag_audit_minus_naive'):+.3f}   "
          f"single-op cells (n={len(sing)}): {grp_mean(sing,'dCVM_diag_audit_minus_naive'):+.3f}")

    # ---- naive vs original (does generic hardening already work?) ----
    mean_dcvm_naive = np.mean([c["deltas"]["naive"]["dCVM_diagnosed"] for c in cells])
    print(f"\nNaive hardening dCVM_diag (mean)={mean_dcvm_naive:+.3f}  vs audit-guided {mean_dcvm_ag:+.3f} "
          f"(if ~equal -> generic suffices; H4b rejected)")

    summary = {
        "n_cells": n, "fake": fake,
        "h4a": {"pass": int(sum(h4a_pass)), "n": n, "target": args.target_pass,
                "qwk_preserved": int(sum(qwk_pres)), "sens_preserved": int(sum(sens_pres)),
                "mean_dCVM_diag_audit": float(mean_dcvm_ag), "mean_dQWK_audit": float(mean_dqwk_ag)},
        "h4b_diagnosed": h4b_diag, "h4b_novel": h4b_novel,
        "naive_mean_dCVM_diag": float(mean_dcvm_naive),
        "composition_contrast_diag": grp_mean(comp, "dCVM_diag_audit_minus_naive"),
        "single_contrast_diag": grp_mean(sing, "dCVM_diag_audit_minus_naive"),
        "n_composition": len(comp), "n_single": len(sing),
        "by_cell": [{"cell": f"p{c['prompt']}_{c['grader']}", "dominant": c["dev_dominant"],
                     "is_comp": c.get("is_composition"),
                     "dCVM_diag_audit": c["deltas"]["audit_guided"]["dCVM_diagnosed"],
                     "dCVM_diag_naive": c["deltas"]["naive"]["dCVM_diagnosed"],
                     "contrast_diag": c["contrast"]["dCVM_diag_audit_minus_naive"],
                     "dQWK_audit": c["deltas"]["audit_guided"]["dQWK"]} for c in cells],
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[harden-agg] wrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
