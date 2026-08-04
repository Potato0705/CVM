#!/usr/bin/env python
"""Trace P7 OAG boundary risk to allocation, anchors, and behavior."""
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


def _row_by_id(rows: Sequence[Dict[str, Any]], cid: str) -> Dict[str, Any]:
    return next((row for row in rows if common.candidate_id(row) == cid), {})


def _backbone(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    for cid in ["retrieval_k9", "scale_ladder_k9", "static_seed42_k9"]:
        row = _row_by_id(rows, cid)
        if row:
            return row
    return next((row for row in rows if common.family(row) in common.BASELINE_FAMILIES), {})


def _anchor_ids_for_edge(trace_rows: Sequence[Dict[str, Any]], edge_id: str) -> tuple[List[Any], List[Any]]:
    lower: List[Any] = []
    upper: List[Any] = []
    for row in trace_rows:
        if str(row.get("edge_id")) != str(edge_id):
            continue
        role = str(row.get("role", ""))
        if "lower" in role:
            lower.append(row.get("anchor_id") or row.get("essay_id"))
        elif "upper" in role:
            upper.append(row.get("anchor_id") or row.get("essay_id"))
    return lower, upper


def analyze_run(exp_dir: Path, posthoc_paths: Sequence[Path]) -> List[Dict[str, Any]]:
    if common.infer_prompt_label(exp_dir) != "P7":
        return []
    rows = common.numeric_selection_rows(exp_dir)
    posthoc = common.load_posthoc(exp_dir, posthoc_paths)
    backbone = _backbone(rows)
    backbone_test = common.test_metrics(common.candidate_id(backbone), exp_dir, posthoc)
    out: List[Dict[str, Any]] = []
    for row in rows:
        if not common.is_oag_family(common.family(row)):
            continue
        cid = common.candidate_id(row)
        cdir = common.candidate_dir(exp_dir, row)
        boundary_rows = sorted(
            read_csv_rows(cdir / "boundary_unreliability.csv"),
            key=lambda item: safe_float(item.get("unreliability_score")),
            reverse=True,
        )[:5]
        allocation_rows = read_csv_rows(cdir / "boundary_budget_allocation.csv")
        trace_rows: List[Dict[str, Any]] = []
        trace_path = cdir / "anchor_selection_trace.jsonl"
        if trace_path.exists():
            with trace_path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        trace_rows.append(json.loads(line))
        candidate_test = common.test_metrics(cid, exp_dir, posthoc)
        allocated_edges = {str(item.get("edge_id")) for item in allocation_rows if item.get("edge_id")}
        for rank, boundary in enumerate(boundary_rows, start=1):
            edge_id = str(boundary.get("edge_id") or "")
            lower_ids, upper_ids = _anchor_ids_for_edge(trace_rows, edge_id)
            matched = edge_id in allocated_edges
            out.append(
                {
                    "prompt": "P7",
                    "split": common.split_key(exp_dir),
                    "exp_dir": str(exp_dir),
                    "candidate_id": cid,
                    "candidate_family": common.family(row),
                    "boundary_rank": rank,
                    "edge_id": edge_id,
                    "lower_score": boundary.get("lower_score", ""),
                    "upper_score": boundary.get("upper_score", ""),
                    "unreliability_score": boundary.get("unreliability_score", ""),
                    "boundary_error_rate": boundary.get("boundary_error_rate", ""),
                    "local_mae": boundary.get("local_mae", ""),
                    "bootstrap_instability": boundary.get("bootstrap_instability", ""),
                    "compression_penalty": boundary.get("compression_penalty", ""),
                    "allocated_budget_to_boundary": matched,
                    "selected_lower_anchor_ids": json.dumps(lower_ids, ensure_ascii=False),
                    "selected_upper_anchor_ids": json.dumps(upper_ids, ensure_ascii=False),
                    "matches_highest_risk_boundary": matched and rank <= 3,
                    "backbone_candidate": common.candidate_id(backbone),
                    "val_sel_qwk_delta_vs_backbone": safe_float(row.get("val_sel_qwk")) - safe_float(backbone.get("val_sel_qwk")),
                    "val_sel_high_recall_delta_vs_backbone": safe_float(row.get("val_sel_high_recall")) - safe_float(backbone.get("val_sel_high_recall")),
                    "val_sel_range_delta_vs_backbone": safe_float(row.get("val_sel_range_coverage")) - safe_float(backbone.get("val_sel_range_coverage")),
                    "val_sel_tv_delta_vs_backbone": safe_float(backbone.get("val_sel_score_tv")) - safe_float(row.get("val_sel_score_tv")),
                    "test_qwk_delta_vs_backbone": safe_float(candidate_test.get("test_qwk")) - safe_float(backbone_test.get("test_qwk")),
                    "test_high_recall_delta_vs_backbone": safe_float(candidate_test.get("test_high_recall")) - safe_float(backbone_test.get("test_high_recall")),
                    "test_range_delta_vs_backbone": safe_float(candidate_test.get("test_range_coverage")) - safe_float(backbone_test.get("test_range_coverage")),
                    "test_tv_delta_vs_backbone": safe_float(backbone_test.get("test_score_tv")) - safe_float(candidate_test.get("test_score_tv")),
                    "test_not_collapse": safe_float(candidate_test.get("test_qwk")) >= 0.35 and safe_float(candidate_test.get("test_range_coverage")) >= 0.30,
                    "certificate_pass": row.get("oag_rc_risk_certificate_pass", ""),
                    "reject_reasons": row.get("oag_rc_risk_reject_reasons", ""),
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
    write_csv(out_dir / "oag_p7_boundary_chain_trace.csv", rows)
    allocated = sum(1 for row in rows if str(row.get("allocated_budget_to_boundary")).lower() == "true")
    top_match = sum(1 for row in rows if str(row.get("matches_highest_risk_boundary")).lower() == "true")
    notes = [
        f"P7 boundary-chain rows: {len(rows)}.",
        f"Allocated boundary rows: {allocated}; top-3 high-risk matches: {top_match}.",
        "Positive TV delta means candidate reduced score-TV relative to the backbone.",
    ]
    common.write_md_table(out_dir / "oag_p7_boundary_chain_trace.md", "P7 OAG Boundary-Risk Chain Trace", rows, notes)
    print(json.dumps({"output_dir": str(out_dir), "rows": len(rows), "allocated_rows": allocated}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

