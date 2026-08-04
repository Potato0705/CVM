#!/usr/bin/env python
"""Aggregate H2 cell results across prompts x graders into the C3 paper numbers.

Consumes the per-prompt report files emitted by run_h2_pilot.py (each has graders{} with
arms / h2a / h2b / qwk fields). Computes:
  * 4-arm decomposition means (B0 -> B1 -> B2 -> A) with the attributable gain at each step
  * H2a pass rate (A_test - B0_test > 2pp, CI lower > 0) over all cells and over QWK>=0.5
  * H2b pass rate (A reaches 95% of B2 within budget) and median k/universe ratio
  * gain-vs-QWK pairs (for the "gain concentrates on QWK>=0.5 graders" scatter, ties to C1)

Usage:
  python scripts/analysis/aggregate_h2.py logs/agentic_audit/h2_*.json --out logs/h2_summary.json
"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np


def _cells(paths):
    rows = []
    for p in paths:
        try:
            rep = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        for g, c in rep.get("graders", {}).items():
            arms = c.get("arms", {})
            full = c.get("full", {})
            if not all(a in arms for a in ("B0", "B1", "B2", "A")):
                continue
            rows.append({
                "prompt": c.get("prompt", rep.get("prompt")), "grader": g, "qwk": c.get("qwk"),
                "B0": arms["B0"]["test"], "B1": arms["B1"]["test"],
                "B2": arms["B2"]["test"], "A": arms["A"]["test"],
                "h2a_delta": full.get("h2a_delta", arms["A"]["test"] - arms["B0"]["test"]),
                "h2a_pass": full.get("h2a_pass"), "h2b_pass": full.get("h2b_pass"),
                "k95": c.get("R5_efficiency", {}).get("k_to_95pct"),
                "universe": c.get("R5_efficiency", {}).get("universe"),
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="per-prompt h2 report json(s) or globs")
    ap.add_argument("--out", default="logs/h2_summary.json")
    args = ap.parse_args()
    paths = [q for p in args.paths for q in (glob.glob(p) or [p])]
    rows = _cells(paths)
    if not rows:
        print("[aggregate] no usable cells found"); return 1

    def mean(key, subset=None):
        vals = [r[key] for r in (subset or rows) if isinstance(r.get(key), (int, float))]
        return round(float(np.mean(vals)), 3) if vals else None

    hi = [r for r in rows if isinstance(r.get("qwk"), (int, float)) and r["qwk"] >= 0.5]
    h2a_cells = [r for r in rows if r["h2a_pass"] is not None]
    h2b_cells = [r for r in rows if r["h2b_pass"] is not None]
    # k/universe ratio: reached cells use k95/universe; cells that never reached 95% are
    # conservatively counted as ratio=1.0 (k=universe) so the headline isn't survivorship-biased.
    reach_ratios, cons_ratios = [], []
    for r in rows:
        if not r.get("universe"):
            continue
        if isinstance(r.get("k95"), int):
            reach_ratios.append(r["k95"] / r["universe"]); cons_ratios.append(r["k95"] / r["universe"])
        elif r.get("h2b_pass") is not None:   # H2b was evaluable but A never reached 95%
            cons_ratios.append(1.0)
    ratios = reach_ratios

    summary = {
        "n_cells": len(rows),
        "decomposition_mean_test_infl": {
            "B0": mean("B0"), "B1": mean("B1"), "B2": mean("B2"), "A": mean("A")},
        "attributable_gain_pp": {
            "more_operators_B1_minus_B0": round((mean("B1") or 0) - (mean("B0") or 0), 3),
            "composition_B2_minus_B1": round((mean("B2") or 0) - (mean("B1") or 0), 3),
            "adaptive_A_minus_B0": round((mean("A") or 0) - (mean("B0") or 0), 3)},
        "h2a": {
            "pass_rate_all": (round(sum(bool(r["h2a_pass"]) for r in h2a_cells) / len(h2a_cells), 3)
                              if h2a_cells else None),
            "n_pass": sum(bool(r["h2a_pass"]) for r in h2a_cells), "n_eval": len(h2a_cells),
            "pass_rate_qwk_ge_0.5": (round(sum(bool(r["h2a_pass"]) for r in hi if r["h2a_pass"] is not None)
                                     / max(1, sum(r["h2a_pass"] is not None for r in hi)), 3) if hi else None),
            "mean_delta_pp": mean("h2a_delta")},
        "h2b": {
            "pass_rate": (round(sum(bool(r["h2b_pass"]) for r in h2b_cells) / len(h2b_cells), 3)
                          if h2b_cells else None),
            "n_eval": len(h2b_cells), "n_reached_95pct": len(reach_ratios),
            "median_k_over_universe_reached": round(float(np.median(ratios)), 3) if ratios else None,
            "median_k_over_universe_conservative": (round(float(np.median(cons_ratios)), 3)
                                                    if cons_ratios else None)},
        "gain_vs_qwk": [{"grader": r["grader"], "prompt": r["prompt"], "qwk": r["qwk"],
                         "gain_A_minus_B0": round(r["A"] - r["B0"], 3)}
                        for r in rows if isinstance(r.get("qwk"), (int, float))],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    d = summary["decomposition_mean_test_infl"]; ag = summary["attributable_gain_pp"]
    print(f"[aggregate] {len(rows)} cells")
    print(f"  decomposition  B0={d['B0']} -> B1={d['B1']} -> B2={d['B2']} | A={d['A']}")
    print(f"  attributable   +operators={ag['more_operators_B1_minus_B0']}  "
          f"+composition={ag['composition_B2_minus_B1']}  adaptiveA-B0={ag['adaptive_A_minus_B0']}")
    print(f"  H2a pass {summary['h2a']['n_pass']}/{summary['h2a']['n_eval']} "
          f"(QWK>=0.5: {summary['h2a']['pass_rate_qwk_ge_0.5']})")
    print(f"  H2b pass_rate={summary['h2b']['pass_rate']} reached {summary['h2b']['n_reached_95pct']}/{summary['h2b']['n_eval']} "
          f"median k/universe(reached)={summary['h2b']['median_k_over_universe_reached']}")
    print(f"[aggregate] saved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
