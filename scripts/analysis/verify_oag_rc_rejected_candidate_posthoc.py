#!/usr/bin/env python
"""Verify whether an OAG-RC risk-rejected candidate was actually unsafe on test.

This is a post-selection attribution script. It only reads completed experiment
artifacts: one OAG-RC run containing ``oag_rc_selection.csv`` and one separately
run posthoc candidate directory containing normal anchor-budget outputs. It does
not rescore essays, change the selected protocol, or write into the source run.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.summarize_oag_rc_gates import (
    infer_prompt_label,
    load_json,
    read_csv_rows,
    safe_float,
    write_csv,
)


TEST_METRIC_KEYS = {
    "test_qwk": ("test_qwk", "qwk"),
    "mae": ("mae",),
    "high_recall": ("high_recall", "high_score_recall"),
    "max_recall": ("max_recall", "max_score_recall"),
    "SCI": ("SCI", "score_compression_index"),
    "range_coverage": ("range_coverage",),
    "score_TV": ("score_TV", "score_distribution_tv"),
}


def _first_existing_json(*paths: Path) -> Dict[str, Any]:
    for path in paths:
        if path.exists():
            return load_json(path)
    return {}


def _find_posthoc_method_dir(posthoc_run_dir: Path, method_hint: Optional[str] = None) -> Path:
    if (posthoc_run_dir / "run_summary.json").exists():
        return posthoc_run_dir
    candidates = sorted(path for path in posthoc_run_dir.iterdir() if path.is_dir())
    if method_hint:
        hinted = [path for path in candidates if method_hint in path.name]
        if hinted:
            return hinted[0]
    with_summary = [path for path in candidates if (path / "run_summary.json").exists()]
    if with_summary:
        return with_summary[0]
    with_metrics = [path for path in candidates if (path / "score_boundary_metrics.json").exists()]
    if with_metrics:
        return with_metrics[0]
    raise FileNotFoundError(f"No completed posthoc method directory found under {posthoc_run_dir}")


def _metric(payload: Dict[str, Any], metrics: Dict[str, Any], key: str) -> Any:
    for source in (payload, metrics):
        for alias in TEST_METRIC_KEYS[key]:
            if alias in source and source[alias] not in (None, ""):
                return source[alias]
    return ""


def _selected_row(rc_run_dir: Path) -> Dict[str, Any]:
    summary = load_json(rc_run_dir / "run_summary.json")
    selected = load_json(rc_run_dir / "oag_rc_selected_protocol.json")
    selected_id = str(summary.get("oag_rc_selected_candidate_id") or selected.get("candidate_id") or "")
    rows = read_csv_rows(rc_run_dir / "oag_rc_selection.csv")
    return next((row for row in rows if str(row.get("candidate_id")) == selected_id), {})


def _rejected_row(rc_run_dir: Path, rejected_candidate_id: str) -> Dict[str, Any]:
    rows = read_csv_rows(rc_run_dir / "oag_rc_selection.csv")
    row = next((row for row in rows if str(row.get("candidate_id")) == rejected_candidate_id), None)
    if row is None:
        available = ", ".join(str(item.get("candidate_id")) for item in rows)
        raise ValueError(f"Rejected candidate {rejected_candidate_id!r} not found. Available: {available}")
    return row


def build_posthoc_comparison(
    *,
    rc_run_dir: Path,
    posthoc_run_dir: Path,
    rejected_candidate_id: str,
    posthoc_method_hint: Optional[str] = None,
) -> List[Dict[str, Any]]:
    method_dir = _find_posthoc_method_dir(posthoc_run_dir, posthoc_method_hint)
    rc_summary = load_json(rc_run_dir / "run_summary.json")
    rc_selected = _selected_row(rc_run_dir)
    rejected = _rejected_row(rc_run_dir, rejected_candidate_id)
    posthoc_summary = load_json(method_dir / "run_summary.json")
    posthoc_metrics = _first_existing_json(method_dir / "score_boundary_metrics.json")
    prompt = infer_prompt_label(rc_run_dir)

    selected_row: Dict[str, Any] = {
        "prompt": prompt,
        "row_type": "rc_selected",
        "candidate_id": rc_summary.get("oag_rc_selected_candidate_id") or rc_selected.get("candidate_id"),
        "candidate_family": rc_selected.get("candidate_family"),
        "source_dir": str(rc_run_dir),
        "selected_by_rc": True,
        "risk_certificate_pass": rc_selected.get("oag_rc_risk_certificate_pass"),
        "risk_reject_reasons": rc_selected.get("oag_rc_risk_reject_reasons"),
        "val_sel_qwk": rc_selected.get("val_sel_qwk"),
        "val_diag_qwk": rc_selected.get("val_diag_qwk"),
        "val_sel_range_coverage": rc_selected.get("val_sel_range_coverage"),
        "test_qwk": rc_summary.get("test_qwk"),
        "mae": rc_summary.get("mae"),
        "high_recall": rc_summary.get("high_recall"),
        "max_recall": rc_summary.get("max_recall"),
        "SCI": rc_summary.get("SCI"),
        "range_coverage": rc_summary.get("range_coverage"),
        "score_TV": rc_summary.get("score_TV"),
    }
    rejected_row: Dict[str, Any] = {
        "prompt": prompt,
        "row_type": "risk_rejected_posthoc",
        "candidate_id": rejected_candidate_id,
        "candidate_family": rejected.get("candidate_family"),
        "source_dir": str(method_dir),
        "selected_by_rc": False,
        "risk_certificate_pass": rejected.get("oag_rc_risk_certificate_pass"),
        "risk_reject_reasons": rejected.get("oag_rc_risk_reject_reasons"),
        "val_sel_qwk": rejected.get("val_sel_qwk"),
        "val_diag_qwk": rejected.get("val_diag_qwk"),
        "val_sel_range_coverage": rejected.get("val_sel_range_coverage"),
        "test_qwk": _metric(posthoc_summary, posthoc_metrics, "test_qwk"),
        "mae": _metric(posthoc_summary, posthoc_metrics, "mae"),
        "high_recall": _metric(posthoc_summary, posthoc_metrics, "high_recall"),
        "max_recall": _metric(posthoc_summary, posthoc_metrics, "max_recall"),
        "SCI": _metric(posthoc_summary, posthoc_metrics, "SCI"),
        "range_coverage": _metric(posthoc_summary, posthoc_metrics, "range_coverage"),
        "score_TV": _metric(posthoc_summary, posthoc_metrics, "score_TV"),
    }
    delta = safe_float(rejected_row["test_qwk"]) - safe_float(selected_row["test_qwk"])
    rejected_row["posthoc_test_qwk_minus_rc_selected"] = delta
    rejected_row["risk_guard_supported_by_test"] = delta < 0.0
    selected_row["posthoc_test_qwk_minus_rc_selected"] = 0.0
    selected_row["risk_guard_supported_by_test"] = ""
    return [selected_row, rejected_row]


def write_report(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    selected = next((row for row in rows if row.get("row_type") == "rc_selected"), {})
    rejected = next((row for row in rows if row.get("row_type") == "risk_rejected_posthoc"), {})
    delta = safe_float(rejected.get("posthoc_test_qwk_minus_rc_selected"))
    supported = str(rejected.get("risk_guard_supported_by_test"))
    if delta < -0.02:
        decision = "RISK_GUARD_SUPPORTED"
    elif delta > 0.02:
        decision = "RISK_GUARD_TOO_CONSERVATIVE"
    else:
        decision = "RISK_GUARD_INCONCLUSIVE_NEAR_TIE"
    lines = [
        "# OAG-RC Rejected Candidate Posthoc Verification\n\n",
        "## Decision\n",
        f"- {decision}\n",
        f"- Posthoc rejected candidate test QWK minus RC-selected test QWK: {delta:.4f}\n",
        f"- risk_guard_supported_by_test: {supported}\n\n",
        "## Interpretation\n",
        "This is post-selection analysis only. It must not be used to change the selected protocol in the completed run. A supported guard means the validation-only risk certificate correctly blocked an OAG candidate that looked strong on V_sel but transferred poorly to test.\n\n",
        "## Comparison\n",
        "| row | candidate | family | risk pass | reject reasons | V_sel QWK | V_diag QWK | V_sel range | test QWK | MAE | high recall | SCI | range | TV |\n",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for row in rows:
        lines.append(
            "| {row_type} | {candidate_id} | {family} | {risk_pass} | {reasons} | {val_sel:.4f} | {val_diag:.4f} | {val_range:.4f} | {test:.4f} | {mae:.4f} | {high:.4f} | {sci:.4f} | {range_cov:.4f} | {tv:.4f} |\n".format(
                row_type=row.get("row_type", ""),
                candidate_id=row.get("candidate_id", ""),
                family=row.get("candidate_family", ""),
                risk_pass=row.get("risk_certificate_pass", ""),
                reasons=str(row.get("risk_reject_reasons", "")).replace("|", "/"),
                val_sel=safe_float(row.get("val_sel_qwk")),
                val_diag=safe_float(row.get("val_diag_qwk")),
                val_range=safe_float(row.get("val_sel_range_coverage")),
                test=safe_float(row.get("test_qwk")),
                mae=safe_float(row.get("mae")),
                high=safe_float(row.get("high_recall")),
                sci=safe_float(row.get("SCI")),
                range_cov=safe_float(row.get("range_coverage")),
                tv=safe_float(row.get("score_TV")),
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rc-run-dir", required=True, help="Completed OAG-RC run directory.")
    parser.add_argument("--posthoc-run-dir", required=True, help="Completed posthoc rejected-candidate run root or method dir.")
    parser.add_argument("--rejected-candidate-id", required=True)
    parser.add_argument("--posthoc-method-hint", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)
    rc_run_dir = Path(args.rc_run_dir)
    posthoc_run_dir = Path(args.posthoc_run_dir)
    output_dir = Path(args.output_dir) if args.output_dir else rc_run_dir / "posthoc_analysis"
    rows = build_posthoc_comparison(
        rc_run_dir=rc_run_dir,
        posthoc_run_dir=posthoc_run_dir,
        rejected_candidate_id=args.rejected_candidate_id,
        posthoc_method_hint=args.posthoc_method_hint,
    )
    write_csv(output_dir / "oag_rc_rejected_candidate_posthoc.csv", rows)
    write_report(output_dir / "oag_rc_rejected_candidate_posthoc.md", rows)
    print(json.dumps({"output_dir": str(output_dir), "rows": rows}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
