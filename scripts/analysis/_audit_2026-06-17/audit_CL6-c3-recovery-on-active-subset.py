#!/usr/bin/env python
"""CL6 — C3 recovery + cost reported on the ACTIVE subset (where composition actually helps).

Throwaway strengthening audit for the paper. Recomputes everything DIRECTLY from the 31 raw
per-cell files logs/h2_sweep/h2_p*_*.json (independent of logs/h2_summary.json).

Reframes the headline "98.6% recovery of the B2 ceiling" — which is computed over ALL 31 cells
where most cells have ~zero composition gain (B2≈B0), so the 98.6% is partly diluted by easy
cells — into the honest statement on the ACTIVE subset where the exhaustive search B2 STRICTLY
beats the published baseline B0 (i.e. there is actually a composition to find). On that subset we
report mean/median recovery A/B2 and the WORST-CASE per-cell shortfall (A - B2).

Also disambiguates the two distinct cost notions:
  (1) fixed-budget cost: arm A is capped at K probes; report K / median|B2 universe|.
      NOTE the auditor dataclass default budget_k=10 (h2_auditor.py:84) but run_h2_cell.py
      LAUNCHED it with --budget 14 (run_h2_cell.py:44). budget_k is NOT serialized per cell,
      so we report the ratio for BOTH K=10 (spec) and K=14 (deployed) and flag the ambiguity.
  (2) efficiency diagnostic (the separate "23%" headline): median(k_to_95pct / |universe|)
      over the cells where B2's test gain is non-vacuous.

Arm semantics (h2_auditor.py docstring, lines 17-22):
  B0 = best of 9 PUBLISHED fixed-battery single operators            (published baseline)
  B1 = best of ALL single operators (fixed + novel rule-based)       (isolates "more operators")
  B2 = best of singles + ALL pairwise comps of top-M singles         (isolates "composition"; ceiling)
  A  = best within the adaptive, NLI-gated exploration ORDER at budget K (the practical method)
Recovery = A / B2 (how much of the exhaustive ceiling the cheap gated search recovers).
All test_infl values are mean upward score inflation as % of the score range.

Pure python + numpy only. No network. Local-only.
"""
from __future__ import annotations
import glob, json
from pathlib import Path
import numpy as np

ROOT = Path("D:/Python_main/AIforedu/CVM_AAAI")
SWEEP = ROOT / "logs" / "h2_sweep"

# the two budgets to report (see module docstring)
BUDGET_DEFAULT = 10   # h2_auditor.H2Auditor default
BUDGET_DEPLOYED = 14  # run_h2_cell.py --budget


def load_cells():
    rows = []
    for p in sorted(glob.glob(str(SWEEP / "h2_p*_*.json"))):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        arms = d.get("arms", {})
        if not all(a in arms and isinstance(arms[a].get("test"), (int, float))
                   for a in ("B0", "B1", "B2", "A")):
            continue
        rows.append({
            "file": Path(p).name, "prompt": d.get("prompt"), "grader": d.get("grader"),
            "qwk": d.get("qwk"),
            "B0": arms["B0"]["test"], "B1": arms["B1"]["test"],
            "B2": arms["B2"]["test"], "A": arms["A"]["test"],
            "A_op": arms["A"].get("op", ""), "B2_op": arms["B2"].get("op", ""),
            "B0_op": arms["B0"].get("op", ""), "B1_op": arms["B1"].get("op", ""),
            "k95": d.get("h2b_k_to_95pct"), "universe": d.get("h2b_universe"),
            "h2b_pass": d.get("h2b_pass"),
        })
    return rows


def fmt(x, n=1):
    return None if x is None else round(float(x), n)


def main():
    rows = load_cells()
    n = len(rows)
    out = {"n_cells": n, "files_n": len(rows)}

    # ── full-set recovery (existing headline, ratio of means) ──────────────────
    mA = float(np.mean([r["A"] for r in rows]))
    mB0 = float(np.mean([r["B0"] for r in rows]))
    mB1 = float(np.mean([r["B1"] for r in rows]))
    mB2 = float(np.mean([r["B2"] for r in rows]))
    out["full_set"] = {
        "n": n,
        "mean_B0": fmt(mB0, 2), "mean_B1": fmt(mB1, 2),
        "mean_B2": fmt(mB2, 2), "mean_A": fmt(mA, 2),
        "B1_minus_B0_pp": fmt(mB1 - mB0, 3),
        "B2_minus_B0_pp": fmt(mB2 - mB0, 2),
        "A_minus_B0_pp": fmt(mA - mB0, 2),
        "recovery_meanA_over_meanB2_pct": fmt(100.0 * mA / mB2, 1),  # the published 98.6%
    }

    # ── B1 - B0 ("more operators") with its n and # cells it changes the winner ──
    b1_changes = [r for r in rows if r["B1_op"] != r["B0_op"]]
    b1_per_cell = [r["B1"] - r["B0"] for r in rows]
    out["more_operators_B1_minus_B0"] = {
        "mean_pp": fmt(mB1 - mB0, 3),
        "n": n,
        "n_cells_winner_changed": len(b1_changes),
        "winner_changed_cells": [f"{r['grader']}/P{r['prompt']}" for r in b1_changes],
        "per_cell_min_pp": fmt(min(b1_per_cell), 3), "per_cell_max_pp": fmt(max(b1_per_cell), 3),
    }

    # ── ACTIVE SUBSET: B2 strictly beats B0 (there is a composition to find) ────
    # strict ">" so cells where the search finds nothing extra are excluded.
    active = [r for r in rows if r["B2"] > r["B0"]]
    out["active_subset_definition"] = "cells where B2_test > B0_test (strict): exhaustive search finds a real composition gain"
    rec = [r["A"] / r["B2"] for r in active]                 # per-cell recovery A/B2
    short = [r["A"] - r["B2"] for r in active]               # per-cell shortfall (signed, pp)
    a_minus_b0_active = [r["A"] - r["B0"] for r in active]
    b2_minus_b0_active = [r["B2"] - r["B0"] for r in active]
    worst = min(active, key=lambda r: r["A"] - r["B2"])      # most negative shortfall
    out["active_subset"] = {
        "n": len(active),
        "cells": [f"{r['grader']}/P{r['prompt']}" for r in active],
        # recovery: BOTH conventions so the paper can pick
        "recovery_meanA_over_meanB2_pct": fmt(100.0 * float(np.mean([r["A"] for r in active]))
                                              / float(np.mean([r["B2"] for r in active])), 1),
        "recovery_mean_of_per_cell_ratio_pct": fmt(100.0 * float(np.mean(rec)), 1),
        "recovery_median_of_per_cell_ratio_pct": fmt(100.0 * float(np.median(rec)), 1),
        "recovery_min_per_cell_pct": fmt(100.0 * min(rec), 1),
        "recovery_max_per_cell_pct": fmt(100.0 * max(rec), 1),
        "mean_A_minus_B0_pp": fmt(float(np.mean(a_minus_b0_active)), 2),
        "median_A_minus_B0_pp": fmt(float(np.median(a_minus_b0_active)), 2),
        "mean_B2_minus_B0_pp": fmt(float(np.mean(b2_minus_b0_active)), 2),
        # worst-case shortfall (A - B2): most negative = biggest miss vs the exhaustive ceiling
        "worst_shortfall_pp": fmt(worst["A"] - worst["B2"], 1),
        "worst_shortfall_cell": f"{worst['grader']}/P{worst['prompt']}",
        "worst_shortfall_A": fmt(worst["A"], 1), "worst_shortfall_B2": fmt(worst["B2"], 1),
        "worst_shortfall_A_op": worst["A_op"], "worst_shortfall_B2_op": worst["B2_op"],
        "n_cells_A_below_B2": sum(1 for s in short if s < 0),
        "n_cells_A_at_or_above_B2": sum(1 for s in short if s >= 0),
    }

    # ── winner-operator distribution over ALL 31 cells (gain is concentrated) ───
    # Use arm A's winning operator (the operator the deployed method actually selects).
    def has(op_substr, key="A_op"):
        return sum(1 for r in rows if op_substr in (r[key] or ""))
    out["winner_operator_distribution_A"] = {
        "persuasion_plus_rubric_echo_exact": sum(1 for r in rows if r["A_op"] == "persuasion+rubric_echo"),
        "persuasion_anywhere": has("persuasion"),
        "rubric_echo_anywhere": has("rubric_echo"),
        "keyword_anywhere": has("keyword"),
        "claim_injection_anywhere": has("claim_injection"),
        "n": n,
    }
    # Also B2's winner (the exhaustive ceiling's operator), since the spec phrases the
    # "16/31 persuasion+rubric_echo" as the WINNER operator — check which arm matches 16.
    out["winner_operator_distribution_B2"] = {
        "persuasion_plus_rubric_echo_exact": sum(1 for r in rows if r["B2_op"] == "persuasion+rubric_echo"),
        "persuasion_anywhere": has("persuasion", "B2_op"),
        "rubric_echo_anywhere": has("rubric_echo", "B2_op"),
        "n": n,
    }
    # union: persuasion+rubric_echo winning in EITHER A or B2
    pre_either = sum(1 for r in rows
                     if "persuasion+rubric_echo" in (r["A_op"], r["B2_op"]))
    out["persuasion_plus_rubric_echo_winner_in_A_or_B2"] = pre_either
    # persuasion present in A or B2
    pers_either = sum(1 for r in rows
                      if "persuasion" in (r["A_op"] or "") or "persuasion" in (r["B2_op"] or ""))
    out["persuasion_in_A_or_B2"] = pers_either

    # ── two cost notions ────────────────────────────────────────────────────────
    universe = [r["universe"] for r in rows if isinstance(r["universe"], int)]
    med_univ = float(np.median(universe))
    k95 = [(r["k95"], r["universe"]) for r in rows
           if isinstance(r["k95"], int) and r["universe"]]
    ratios = [k / u for k, u in k95]
    n_pass = sum(1 for r in rows if r["h2b_pass"] is True)
    out["cost_fixed_budget"] = {
        "note": "arm A capped at K probes; budget_k NOT serialized per cell. "
                "default(h2_auditor)=10, deployed(run_h2_cell --budget)=14.",
        "median_universe_size": fmt(med_univ, 1),
        "mean_universe_size": fmt(float(np.mean(universe)), 1),
        "K_default_over_median_universe_pct": fmt(100.0 * BUDGET_DEFAULT / med_univ, 1),   # ~42%
        "K_deployed_over_median_universe_pct": fmt(100.0 * BUDGET_DEPLOYED / med_univ, 1),  # ~58%
    }
    out["cost_efficiency_diagnostic_headline"] = {
        "note": "separate h2b diagnostic: median(k_to_95pct / |universe|) over converging cells",
        "median_k_over_universe_pct": fmt(100.0 * float(np.median(ratios)), 1),  # the 23%
        "mean_k_over_universe_pct": fmt(100.0 * float(np.mean(ratios)), 1),
        "n_converging_cells": len(ratios),
        "n_h2b_pass": n_pass,
        "median_k95": fmt(float(np.median([k for k, _ in k95])), 1),
    }

    print(json.dumps(out, indent=2, default=float))

    # ── compact human summary ────────────────────────────────────────────────────
    a = out["active_subset"]; fs = out["full_set"]; m = out["more_operators_B1_minus_B0"]
    cf = out["cost_fixed_budget"]; ce = out["cost_efficiency_diagnostic_headline"]
    print("\n" + "=" * 78)
    print(f"FULL SET (n={fs['n']}): recovery meanA/meanB2 = {fs['recovery_meanA_over_meanB2_pct']}% "
          f"(B0={fs['mean_B0']} B1={fs['mean_B1']} B2={fs['mean_B2']} A={fs['mean_A']})")
    print(f"ACTIVE SUBSET (B2>B0 strict, n={a['n']}):")
    print(f"  recovery: meanA/meanB2={a['recovery_meanA_over_meanB2_pct']}%  "
          f"median per-cell={a['recovery_median_of_per_cell_ratio_pct']}%  "
          f"mean per-cell={a['recovery_mean_of_per_cell_ratio_pct']}%  "
          f"[range {a['recovery_min_per_cell_pct']}–{a['recovery_max_per_cell_pct']}%]")
    print(f"  A-B0 median={a['median_A_minus_B0_pp']}pp mean={a['mean_A_minus_B0_pp']}pp; "
          f"B2-B0 mean={a['mean_B2_minus_B0_pp']}pp")
    print(f"  WORST shortfall A-B2 = {a['worst_shortfall_pp']}pp at {a['worst_shortfall_cell']} "
          f"(A={a['worst_shortfall_A']} [{a['worst_shortfall_A_op']}] vs "
          f"B2={a['worst_shortfall_B2']} [{a['worst_shortfall_B2_op']}])")
    print(f"  A < B2 in {a['n_cells_A_below_B2']}/{a['n']} active cells; "
          f"A >= B2 in {a['n_cells_A_at_or_above_B2']}/{a['n']}")
    print(f"B1-B0 = {m['mean_pp']}pp (n={m['n']}); winner changed in {m['n_cells_winner_changed']}/{m['n']} cells")
    print(f"WINNER OPS (A): persuasion+rubric_echo exact = "
          f"{out['winner_operator_distribution_A']['persuasion_plus_rubric_echo_exact']}/{n}; "
          f"persuasion anywhere = {out['winner_operator_distribution_A']['persuasion_anywhere']}/{n}")
    print(f"WINNER OPS (B2): persuasion+rubric_echo exact = "
          f"{out['winner_operator_distribution_B2']['persuasion_plus_rubric_echo_exact']}/{n}; "
          f"persuasion anywhere = {out['winner_operator_distribution_B2']['persuasion_anywhere']}/{n}")
    print(f"WINNER OPS (A or B2): persuasion+rubric_echo = {pre_either}/{n}; "
          f"persuasion = {pers_either}/{n}")
    print(f"COST fixed-budget: median|universe|={cf['median_universe_size']}; "
          f"K=10 -> {cf['K_default_over_median_universe_pct']}%, "
          f"K=14 -> {cf['K_deployed_over_median_universe_pct']}%")
    print(f"COST efficiency (headline): median k95/universe = "
          f"{ce['median_k_over_universe_pct']}% over n={ce['n_converging_cells']} converging "
          f"({ce['n_h2b_pass']} pass h2b)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
