#!/usr/bin/env python
"""Compare weighted-local and retrieval-grounded OAG candidates."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import aprc_analysis_common as common  # noqa: E402
from scripts.analysis.summarize_oag_rc_gates import read_csv_rows, safe_float, write_csv  # noqa: E402


def _top_boundaries(candidate_path: Path, limit: int = 4) -> tuple[str, str]:
    rows = read_csv_rows(candidate_path / "boundary_unreliability.csv")
    rows = sorted(rows, key=lambda row: safe_float(row.get("unreliability_score")), reverse=True)
    edge_ids = [str(row.get("edge_id")) for row in rows[:limit]]
    return json.dumps(edge_ids, ensure_ascii=False), json.dumps([safe_float(row.get("unreliability_score")) for row in rows[:limit]])


def _allocated_edges(candidate_path: Path) -> str:
    rows = read_csv_rows(candidate_path / "boundary_budget_allocation.csv")
    edges = [row.get("edge_id") for row in rows if row.get("edge_id")]
    return json.dumps(edges, ensure_ascii=False)


def analyze_run(exp_dir: Path, posthoc_paths: Sequence[Path]) -> List[Dict[str, Any]]:
    rows = common.numeric_selection_rows(exp_dir)
    posthoc = common.load_posthoc(exp_dir, posthoc_paths)
    selected_id = common.selected_candidate_id(exp_dir)
    out: List[Dict[str, Any]] = []
    oag_rows = [row for row in rows if common.is_oag_family(common.family(row))]
    for row in oag_rows:
        cid = common.candidate_id(row)
        cdir = common.candidate_dir(exp_dir, row)
        ids = common.parse_jsonish_list(row.get("anchor_ids"))
        scores = common.parse_jsonish_list(row.get("anchor_scores"))
        test = common.test_metrics(cid, exp_dir, posthoc)
        top_edges, edge_scores = _top_boundaries(cdir)
        out.append(
            {
                "row_type": "candidate",
                "prompt": common.infer_prompt_label(exp_dir),
                "split": common.split_key(exp_dir),
                "exp_dir": str(exp_dir),
                "candidate_id": cid,
                "candidate_family": common.family(row),
                "anchor_ids": json.dumps(ids, ensure_ascii=False),
                "anchor_scores": json.dumps(scores, ensure_ascii=False),
                "selected_boundaries": top_edges,
                "selected_boundary_scores": edge_scores,
                "allocated_boundary_budget": _allocated_edges(cdir),
                "anchor_jaccard_to_pair": "",
                "score_distribution_difference": "",
                "token_cost": row.get("anchor_token_cost", ""),
                "v_sel_qwk": row.get("val_sel_qwk", ""),
                "test_qwk": test.get("test_qwk", ""),
                "test_mae": test.get("test_mae", ""),
                "test_sci": test.get("test_sci", ""),
                "test_range_coverage": test.get("test_range_coverage", ""),
                "test_score_tv": test.get("test_score_tv", ""),
                "test_high_recall": test.get("test_high_recall", ""),
                "test_max_recall": test.get("test_max_recall", ""),
                "selected_by_aprc": cid == selected_id,
                "certificate_pass": row.get("oag_rc_risk_certificate_pass", ""),
                "reject_reasons": row.get("oag_rc_risk_reject_reasons", ""),
                "duplicated_candidate": "",
                "duplicate_explanation": "",
            }
        )
    weighted = [row for row in oag_rows if common.is_weighted_oag(common.family(row))]
    grounded = [row for row in oag_rows if common.is_retrieval_grounded_oag(common.family(row))]
    for left in weighted:
        for right in grounded:
            left_ids = common.parse_jsonish_list(left.get("anchor_ids"))
            right_ids = common.parse_jsonish_list(right.get("anchor_ids"))
            left_scores = common.parse_jsonish_list(left.get("anchor_scores"))
            right_scores = common.parse_jsonish_list(right.get("anchor_scores"))
            jac = common.jaccard(left_ids, right_ids)
            score_diff = common.jaccard(left_scores, right_scores)
            out.append(
                {
                    "row_type": "pairwise",
                    "prompt": common.infer_prompt_label(exp_dir),
                    "split": common.split_key(exp_dir),
                    "exp_dir": str(exp_dir),
                    "candidate_id": f"{common.candidate_id(left)}__vs__{common.candidate_id(right)}",
                    "candidate_family": "weighted_local_vs_retrieval_grounded",
                    "anchor_ids": "",
                    "anchor_scores": "",
                    "selected_boundaries": "",
                    "allocated_boundary_budget": "",
                    "anchor_jaccard_to_pair": jac,
                    "score_distribution_difference": 1.0 - score_diff,
                    "token_cost": "",
                    "v_sel_qwk": "",
                    "test_qwk": "",
                    "certificate_pass": "",
                    "reject_reasons": "",
                    "duplicated_candidate": jac >= 0.999,
                    "candidate_relation": "converged_candidate" if jac >= 0.999 else "distinct_candidate",
                    "duplicate_explanation": "identical anchors; inspect trace to determine if data constraints made paths converge" if jac >= 0.999 else "distinct anchor sets",
                }
            )
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True)
    parser.add_argument("--posthoc-csv", action="append", default=[])
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    run_roots = [Path(item) for item in args.run_dir]
    posthoc = common.collect_default_posthoc_paths(run_roots, args.posthoc_csv)
    rows: List[Dict[str, Any]] = []
    for exp_dir in common.find_runs(args.run_dir):
        rows.extend(analyze_run(exp_dir, posthoc))
    out_dir = Path(args.output_dir)
    write_csv(out_dir / "oag_candidate_distinction.csv", rows)
    duplicates = sum(1 for row in rows if row.get("row_type") == "pairwise" and str(row.get("duplicated_candidate")).lower() == "true")
    pairs = sum(1 for row in rows if row.get("row_type") == "pairwise")
    notes = [
        f"OAG rows and pairwise comparisons: {len(rows)}.",
        f"Duplicated weighted-vs-grounded pairs: {duplicates}/{pairs}.",
        "A duplicated pair is reported explicitly and is not counted as independent OAG evidence.",
    ]
    common.write_md_table(out_dir / "oag_candidate_distinction.md", "OAG Candidate Distinction", rows, notes)
    print(json.dumps({"output_dir": str(out_dir), "rows": len(rows), "duplicated_pairs": duplicates, "pairs": pairs}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
