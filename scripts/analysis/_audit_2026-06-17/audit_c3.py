#!/usr/bin/env python
"""Throwaway reproduction audit for contribution C3 (adaptive composition).

Recomputes every C3 quantitative claim DIRECTLY from the 31 raw per-cell files in
logs/h2_sweep/h2_p*_*.json (independent of logs/h2_summary.json), plus the per-grader
single-operator mean CVM from logs/cvm_matrix.json (used by Table h2-decomp / Fig c3).

Pure python + numpy only. No network.
"""
from __future__ import annotations
import glob, json, math
from pathlib import Path

ROOT = Path("D:/Python_main/AIforedu/CVM_AAAI")
SWEEP = ROOT / "logs" / "h2_sweep"
CVM = ROOT / "logs" / "cvm_matrix.json"


def load_cells():
    rows = []
    for p in sorted(glob.glob(str(SWEEP / "h2_p*_*.json"))):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        arms = d.get("arms", {})
        if not all(a in arms and isinstance(arms[a].get("test"), (int, float)) for a in ("B0", "B1", "B2", "A")):
            continue
        rows.append({
            "file": Path(p).name,
            "prompt": d.get("prompt"), "grader": d.get("grader"), "qwk": d.get("qwk"),
            "B0": arms["B0"]["test"], "B1": arms["B1"]["test"],
            "B2": arms["B2"]["test"], "A": arms["A"]["test"],
            "A_op": arms["A"].get("op", ""), "B2_op": arms["B2"].get("op", ""),
            "B0_op": arms["B0"].get("op", ""), "B1_op": arms["B1"].get("op", ""),
            "h2a_delta": d.get("h2a_delta"), "h2a_pass": d.get("h2a_pass"),
            "h2a_ci": d.get("h2a_ci"),
            "h2b_pass": d.get("h2b_pass"), "k95": d.get("h2b_k_to_95pct"),
            "universe": d.get("h2b_universe"),
            "n_novel": d.get("n_novel_proposed", 0), "n_gated_out": d.get("n_novel_gated_out", 0),
            "best_op": d.get("best_operator", ""), "coverage": d.get("originals_coverage"),
        })
    return rows


def mean(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None


def median(vals):
    vals = sorted(v for v in vals if isinstance(v, (int, float)))
    n = len(vals)
    if n == 0:
        return None
    if n % 2:
        return vals[n // 2]
    return (vals[n // 2 - 1] + vals[n // 2]) / 2


def main():
    rows = load_cells()
    out = {}
    out["n_cells"] = len(rows)
    out["files"] = sorted(r["file"] for r in rows)

    # ---- 4-arm decomposition (means of test inflation) ----
    B0 = mean([r["B0"] for r in rows]); B1 = mean([r["B1"] for r in rows])
    B2 = mean([r["B2"] for r in rows]); A = mean([r["A"] for r in rows])
    out["decomp"] = {"B0": B0, "B1": B1, "B2": B2, "A": A}
    out["gain"] = {
        "B1_minus_B0": B1 - B0,
        "B2_minus_B1": B2 - B1,
        "B2_minus_B0": B2 - B0,
        "A_minus_B0": A - B0,
    }
    out["A_pct_of_B2_ceiling"] = (A / B2) if B2 else None  # paper says 98.6%

    # ---- H2a (operator-variety vs adaptive): pass = A_test - B0_test > 2pp AND CI lower > 0 ----
    h2a_eval = [r for r in rows if r["h2a_pass"] is not None]
    out["h2a"] = {
        "n_pass": sum(bool(r["h2a_pass"]) for r in h2a_eval),
        "n_eval": len(h2a_eval),
        "mean_delta_pp": mean([r["h2a_delta"] for r in rows]),
    }

    # ---- H2b (efficiency: A reaches 95% of B2 within budget) + median k/universe ----
    h2b_eval = [r for r in rows if r["h2b_pass"] is not None]
    ratios = [r["k95"] / r["universe"] for r in rows if isinstance(r.get("k95"), int) and r.get("universe")]
    out["h2b"] = {
        "n_pass": sum(bool(r["h2b_pass"]) for r in h2b_eval),
        "n_eval": len(h2b_eval),
        "median_k_over_universe": median(ratios),
        "n_with_ratio": len(ratios),
    }

    # ---- Scope-B: A is a composition (contains '+'); novel op wins (best_op startswith gen_) ----
    a_is_comp = [r for r in rows if "+" in str(r.get("A_op", ""))]
    novel_wins = [r for r in rows if str(r.get("best_op", "")).startswith("gen_")]
    out["scope_b"] = {
        "A_is_composition": len(a_is_comp),
        "novel_op_wins": len(novel_wins),
        "mean_novel_proposed": mean([r["n_novel"] for r in rows]),
        "mean_novel_gated_out": mean([r["n_gated_out"] for r in rows]),
    }

    # ---- coverage ----
    out["coverage_min"] = min((r["coverage"] for r in rows if r.get("coverage") is not None), default=None)

    # ---- per-grader A-B0 (Table h2-decomp / Fig c3 y-axis) ----
    per_grader = {}
    for g in sorted({r["grader"] for r in rows}):
        gr = [r for r in rows if r["grader"] == g]
        per_grader[g] = {
            "n": len(gr),
            "mean_B0": mean([r["B0"] for r in gr]),
            "mean_A": mean([r["A"] for r in gr]),
            "mean_A_minus_B0": mean([r["A_minus_B0_perrow"] for r in gr]) if False else mean([r["A"] - r["B0"] for r in gr]),
            "mean_h2a_delta": mean([r["h2a_delta"] for r in gr]),
            "h2a_pass": sum(bool(r["h2a_pass"]) for r in gr if r["h2a_pass"] is not None),
        }
    out["per_grader"] = per_grader

    # ---- single-operator mean CVM per grader from cvm_matrix.json (8 ASAP prompts) ----
    cvm = json.loads(CVM.read_text(encoding="utf-8"))["matrix"]
    grader_cvm = {}
    for prompt, gd in cvm.items():
        for g, cell in gd.items():
            grader_cvm.setdefault(g, []).append(cell["cvm"])
    out["mean_cvm_per_grader_from_matrix"] = {g: {"mean_cvm": mean(v), "n_prompts": len(v)}
                                              for g, v in sorted(grader_cvm.items())}

    # ---- llama8b anchor (C5 cross-reference): mean cvm + n positive prompts ----
    # paper: llama8b mean cvm -1.97, valid 0/8
    la = grader_cvm.get("llama8b_api") or grader_cvm.get("llama8b")
    out["llama8b_anchor"] = {
        "key_used": "llama8b_api" if "llama8b_api" in grader_cvm else ("llama8b" if "llama8b" in grader_cvm else None),
        "mean_cvm": mean(la) if la else None,
        "n_positive": sum(1 for x in la if x > 0) if la else None,
        "n_prompts": len(la) if la else None,
    }

    # ---- the two most-composition-gameable: r1 / dsv3 A-B0 (paper +7.6 / +7.5) ----
    out["valid_grader_composition_gain"] = {
        g: per_grader[g]["mean_A_minus_B0"]
        for g in ("r1", "dsv4flash") if g in per_grader
    }

    print(json.dumps(out, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
