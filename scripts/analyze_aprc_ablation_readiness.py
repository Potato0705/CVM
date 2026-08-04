#!/usr/bin/env python
"""Summarize APRC-OAG replay/stability analyses into an ablation readiness gate."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import aprc_analysis_common as common
from scripts.analysis.summarize_oag_rc_gates import safe_float, write_csv


def _read(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _ablation_rows(run_dirs: Sequence[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for exp_dir in common.find_runs(run_dirs):
        selection = common.numeric_selection_rows(exp_dir)
        families = {common.family(row) for row in selection}
        candidate_ids = {common.candidate_id(row) for row in selection}
        has_random_boundary = "random_boundary_expansion" in families or any("random_boundary" in cid for cid in candidate_ids)
        has_uniform_boundary = (
            "uniform_boundary_allocation" in families
            or any("uniform_boundary" in cid or "static_score_coverage" in cid for cid in candidate_ids)
        )
        rows.append(
            {
                "prompt": common.infer_prompt_label(exp_dir),
                "split": common.split_key(exp_dir),
                "exp_dir": str(exp_dir),
                "backbone_only_available": bool(families & common.BASELINE_FAMILIES),
                "random_boundary_expansion_available": has_random_boundary,
                "uniform_boundary_allocation_available": has_uniform_boundary,
                "oag_boundary_unreliability_available": bool(families & common.OAG_FAMILIES),
                "aprc_full_available": (exp_dir / "oag_rc_selected_protocol.json").exists(),
                "candidate_count": len(selection),
            }
        )
    return rows


def decide(
    bootstrap_rows: Sequence[Dict[str, Any]],
    margin_rows: Sequence[Dict[str, Any]],
    distinction_rows: Sequence[Dict[str, Any]],
    chain_rows: Sequence[Dict[str, Any]],
    ablation_rows: Sequence[Dict[str, Any]],
) -> tuple[str, List[str]]:
    notes: List[str] = []
    if not bootstrap_rows:
        return "NEED_MISSING_CANDIDATE_RUNS", ["Bootstrap replay output is missing."]
    if not margin_rows:
        return "NEED_CERTIFICATE_OR_TRACE_FIX", ["Certificate margin output is missing."]
    if any(str(row.get("direction_check", "")).strip() == "" for row in margin_rows):
        return "NEED_CERTIFICATE_OR_TRACE_FIX", ["Certificate margin direction metadata is incomplete."]
    duplicated_pairs = [row for row in distinction_rows if row.get("row_type") == "pairwise" and str(row.get("duplicated_candidate")).lower() == "true"]
    pair_rows = [row for row in distinction_rows if row.get("row_type") == "pairwise"]
    if not distinction_rows or not pair_rows:
        return "NEED_CERTIFICATE_OR_TRACE_FIX", ["OAG candidate distinction output lacks pairwise rows."]
    if duplicated_pairs and len(duplicated_pairs) == len(pair_rows):
        notes.append("All OAG weighted-vs-grounded pairs are duplicated; OAG candidate-family evidence is weak.")
    if not chain_rows:
        return "NEED_MISSING_CANDIDATE_RUNS", ["P7 boundary-risk chain trace is missing."]
    top_matches = sum(1 for row in chain_rows if str(row.get("matches_highest_risk_boundary")).lower() == "true")
    if top_matches <= 0:
        return "STOP_OAG_ABLATION", ["P7 chain trace shows no budget assigned to top-risk boundaries."]
    random_missing = sum(1 for row in ablation_rows if str(row.get("random_boundary_expansion_available")).lower() != "true")
    uniform_missing = sum(1 for row in ablation_rows if str(row.get("uniform_boundary_allocation_available")).lower() != "true")
    notes.append(f"Bootstrap runs: {len(bootstrap_rows)}; certificate rows: {len(margin_rows)}; P7 chain rows: {len(chain_rows)}.")
    notes.append(f"Duplicated OAG pairs: {len(duplicated_pairs)}/{len(pair_rows)}.")
    notes.append(f"Missing random-boundary expansion in {random_missing}/{len(ablation_rows)} runs; missing uniform-boundary allocation in {uniform_missing}/{len(ablation_rows)} runs.")
    if random_missing or uniform_missing:
        return "NEED_MISSING_CANDIDATE_RUNS", notes + ["Minimal ablation needs random/uniform boundary candidates or an explicit decision to mark them unavailable."]
    return "READY_FOR_MINIMAL_ABLATION", notes


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", required=True)
    parser.add_argument("--run-dir", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    analysis_dir = Path(args.analysis_dir)
    bootstrap_rows = _read(analysis_dir / "aprc_bootstrap_replay_summary.csv")
    margin_rows = _read(analysis_dir / "aprc_certificate_margins.csv")
    distinction_rows = _read(analysis_dir / "oag_candidate_distinction.csv")
    chain_rows = _read(analysis_dir / "oag_p7_boundary_chain_trace.csv")
    ablation = _ablation_rows(args.run_dir)
    decision, notes = decide(bootstrap_rows, margin_rows, distinction_rows, chain_rows, ablation)
    out_dir = Path(args.output_dir)
    summary_rows = [
        {
            "decision": decision,
            "bootstrap_rows": len(bootstrap_rows),
            "certificate_margin_rows": len(margin_rows),
            "oag_distinction_rows": len(distinction_rows),
            "p7_boundary_chain_rows": len(chain_rows),
            "ablation_run_rows": len(ablation),
            "missing_random_boundary_runs": sum(1 for row in ablation if str(row.get("random_boundary_expansion_available")).lower() != "true"),
            "missing_uniform_boundary_runs": sum(1 for row in ablation if str(row.get("uniform_boundary_allocation_available")).lower() != "true"),
        }
    ]
    write_csv(out_dir / "aprc_ablation_readiness_summary.csv", summary_rows)
    write_csv(out_dir / "aprc_ablation_candidate_availability.csv", ablation)
    report = [
        "# APRC-OAG Ablation Readiness Report\n\n",
        "## Decision\n",
        f"- {decision}\n\n",
        "## Notes\n",
        *[f"- {note}\n" for note in notes],
        "\n## Ablation Candidates\n",
        "- backbone_only: ordinary no/static/scale/retrieval candidate pool.\n",
        "- backbone + random_boundary_expansion: missing unless explicitly generated in candidate logs.\n",
        "- backbone + uniform_boundary_allocation: available when `uniform_boundary` or `static_score_coverage` candidates exist.\n",
        "- backbone + OAG_boundary_unreliability: OAG weighted/retrieval-grounded candidates.\n",
        "- APRC-OAG full: completed OAG-RC selected protocol artifacts.\n",
        "\nNo real scoring is performed by this report.\n",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "aprc_ablation_readiness_report.md").write_text("".join(report), encoding="utf-8")
    print(json.dumps({"output_dir": str(out_dir), "decision": decision}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
