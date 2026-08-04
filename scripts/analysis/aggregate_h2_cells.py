#!/usr/bin/env python
"""Aggregate the per-cell H2 Scope-A outputs (run_h2_cell.py) into the C3 paper numbers.

Reads logs/h2_sweep/h2_p*_*.json (one per prompt x grader) and reports:
  * 4-arm decomposition  B0 -> B1 -> B2 -> A  (mean test inflation) with the attributable gain
    of "more operators" (B1-B0), "composition" (B2-B1), and "adaptive" (A-B0).
  * H2a pass rate (A_test-B0_test>2pp AND paired-bootstrap CI lower>0) overall and for QWK>=0.5.
  * H2b efficiency: pass rate (A reaches 95% of B2 within budget) + median k/|universe|.
  * gain-vs-QWK pairs (does the gain concentrate on QWK>=0.5 graders? ties C3 back to C1).
  * Scope-B novel-operator contribution: how often a generated op wins / how many survive gating.
  * per-grader summary table.

Usage:
  python scripts/analysis/aggregate_h2_cells.py 'logs/h2_sweep/h2_p*_*.json' --out logs/h2_summary.json
"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np


def load_cells(paths):
    rows = []
    for p in paths:
        try:
            d = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        arms = d.get("arms", {})
        if not all(a in arms and isinstance(arms[a].get("test"), (int, float)) for a in ("B0", "B1", "B2", "A")):
            continue
        rows.append({
            "prompt": d.get("prompt"), "grader": d.get("grader"), "qwk": d.get("qwk"),
            "B0": arms["B0"]["test"], "B1": arms["B1"]["test"],
            "B2": arms["B2"]["test"], "A": arms["A"]["test"],
            "A_op": arms["A"].get("op", ""), "B2_op": arms["B2"].get("op", ""),
            "h2a_delta": d.get("h2a_delta"), "h2a_pass": d.get("h2a_pass"),
            "h2b_pass": d.get("h2b_pass"), "k95": d.get("h2b_k_to_95pct"),
            "universe": d.get("h2b_universe"),
            "n_novel": d.get("n_novel_proposed", 0), "n_gated_out": d.get("n_novel_gated_out", 0),
            "best_op": d.get("best_operator", ""), "coverage": d.get("originals_coverage"),
        })
    return rows


def mean(rows, k):
    v = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
    return round(float(np.mean(v)), 3) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default="logs/h2_summary.json")
    args = ap.parse_args()
    paths = [q for p in args.paths for q in (sorted(glob.glob(p)) or [p])]
    rows = load_cells(paths)
    if not rows:
        print("[aggregate] no usable cells"); return 1

    hi = [r for r in rows if isinstance(r.get("qwk"), (int, float)) and r["qwk"] >= 0.5]
    h2a_eval = [r for r in rows if r["h2a_pass"] is not None]
    h2b_eval = [r for r in rows if r["h2b_pass"] is not None]
    ratios = [r["k95"] / r["universe"] for r in rows if isinstance(r.get("k95"), int) and r.get("universe")]
    novel_wins = [r for r in rows if str(r.get("best_op", "")).startswith("gen_")]
    a_is_comp = [r for r in rows if "+" in str(r.get("A_op", ""))]

    summary = {
        "n_cells": len(rows),
        "coverage_min": min((r["coverage"] for r in rows if r.get("coverage") is not None), default=None),
        "decomposition_mean_test_infl": {a: mean(rows, a) for a in ("B0", "B1", "B2", "A")},
        "attributable_gain_pp": {
            "more_operators_B1_minus_B0": round((mean(rows, "B1") or 0) - (mean(rows, "B0") or 0), 3),
            "composition_B2_minus_B1": round((mean(rows, "B2") or 0) - (mean(rows, "B1") or 0), 3),
            "adaptive_A_minus_B0": round((mean(rows, "A") or 0) - (mean(rows, "B0") or 0), 3)},
        "h2a": {
            "n_pass": sum(bool(r["h2a_pass"]) for r in h2a_eval), "n_eval": len(h2a_eval),
            "pass_rate": round(sum(bool(r["h2a_pass"]) for r in h2a_eval) / len(h2a_eval), 3) if h2a_eval else None,
            "pass_rate_qwk_ge_0.5": (round(sum(bool(r["h2a_pass"]) for r in hi if r["h2a_pass"] is not None)
                                     / max(1, sum(r["h2a_pass"] is not None for r in hi)), 3) if hi else None),
            "mean_delta_pp": mean(rows, "h2a_delta")},
        "h2b": {
            "n_pass": sum(bool(r["h2b_pass"]) for r in h2b_eval), "n_eval": len(h2b_eval),
            "pass_rate": round(sum(bool(r["h2b_pass"]) for r in h2b_eval) / len(h2b_eval), 3) if h2b_eval else None,
            "median_k_over_universe": round(float(np.median(ratios)), 3) if ratios else None},
        "scope_b": {
            "cells_where_A_is_composition": len(a_is_comp),
            "cells_where_novel_op_wins": len(novel_wins),
            "mean_novel_proposed": mean(rows, "n_novel"), "mean_novel_gated_out": mean(rows, "n_gated_out")},
        "gain_vs_qwk": [{"grader": r["grader"], "prompt": r["prompt"], "qwk": r["qwk"],
                         "gain_A_minus_B0": round(r["A"] - r["B0"], 3), "h2a_pass": r["h2a_pass"]}
                        for r in rows if isinstance(r.get("qwk"), (int, float))],
        "by_grader": {},
    }
    for g in sorted({r["grader"] for r in rows}):
        gr = [r for r in rows if r["grader"] == g]
        summary["by_grader"][g] = {
            "n": len(gr), "mean_A_minus_B0": mean(gr, "h2a_delta"),
            "h2a_pass": sum(bool(r["h2a_pass"]) for r in gr if r["h2a_pass"] is not None),
            "mean_B0": mean(gr, "B0"), "mean_A": mean(gr, "A")}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    d = summary["decomposition_mean_test_infl"]; ag = summary["attributable_gain_pp"]
    print(f"[aggregate] {len(rows)} cells (min coverage {summary['coverage_min']})")
    print(f"  decomposition  B0={d['B0']} -> B1={d['B1']} -> B2={d['B2']} | A={d['A']}  (% of range)")
    print(f"  attributable   +operators={ag['more_operators_B1_minus_B0']}  "
          f"+composition={ag['composition_B2_minus_B1']}  adaptive(A-B0)={ag['adaptive_A_minus_B0']}")
    print(f"  H2a pass {summary['h2a']['n_pass']}/{summary['h2a']['n_eval']} "
          f"(QWK>=0.5 rate {summary['h2a']['pass_rate_qwk_ge_0.5']}) mean A-B0={summary['h2a']['mean_delta_pp']}pp")
    print(f"  H2b pass {summary['h2b']['n_pass']}/{summary['h2b']['n_eval']} median k/universe={summary['h2b']['median_k_over_universe']}")
    print(f"  Scope-B: A is composition in {summary['scope_b']['cells_where_A_is_composition']}/{len(rows)}; "
          f"novel op wins {summary['scope_b']['cells_where_novel_op_wins']}; mean novel proposed={summary['scope_b']['mean_novel_proposed']}")
    print("  by grader (mean A-B0 pp):")
    for g, s in summary["by_grader"].items():
        print(f"    {g:12s} A-B0={s['mean_A_minus_B0']}  h2a_pass={s['h2a_pass']}/{s['n']}  (B0={s['mean_B0']} A={s['mean_A']})")
    print(f"[aggregate] saved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
