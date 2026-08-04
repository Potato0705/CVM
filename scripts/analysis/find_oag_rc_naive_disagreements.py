#!/usr/bin/env python
"""Find cases where naive V_sel selection disagrees with OAG-RC.

This script is log-only. It reads ``oag_rc_selection.csv`` and
``oag_rc_selected_protocol.json`` to identify candidates that a naive
highest-V_sel-QWK selector would choose but the risk certificate rejects. It
does not rescore essays or modify any experiment artifact.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.summarize_oag_rc_gates import (  # noqa: E402
    find_oag_rc_runs,
    infer_prompt_label,
    load_json,
    read_csv_rows,
    safe_float,
    write_csv,
)


def _risk_pass(row: Dict[str, Any]) -> bool:
    value = row.get("oag_rc_risk_certificate_pass", "")
    return value is True or str(value).lower() in {"true", "1", "yes"}


def summarize_disagreement(exp_dir: Path) -> Dict[str, Any]:
    rows = read_csv_rows(exp_dir / "oag_rc_selection.csv")
    selected = load_json(exp_dir / "oag_rc_selected_protocol.json")
    run_summary = load_json(exp_dir / "run_summary.json")
    selected_id = str(selected.get("candidate_id") or run_summary.get("oag_rc_selected_candidate_id") or "")
    selected_row = next((row for row in rows if str(row.get("candidate_id")) == selected_id), {})
    naive_row = max(rows, key=lambda row: safe_float(row.get("val_sel_qwk")), default={})
    disagreement = str(naive_row.get("candidate_id", "")) != selected_id
    rejected_by_risk = disagreement and not _risk_pass(naive_row)
    suggested_posthoc_method = ""
    family = str(naive_row.get("candidate_family", ""))
    if rejected_by_risk and "ordinal_boundary" in family:
        suggested_posthoc_method = "ordinal_anchor_graph_k_anchor"
    return {
        "prompt": infer_prompt_label(exp_dir),
        "exp_dir": str(exp_dir),
        "rc_selected_candidate": selected_id,
        "rc_selected_family": selected_row.get("candidate_family", ""),
        "rc_selected_val_sel_qwk": selected_row.get("val_sel_qwk", ""),
        "rc_selected_test_qwk": run_summary.get("test_qwk", ""),
        "naive_val_sel_candidate": naive_row.get("candidate_id", ""),
        "naive_val_sel_family": naive_row.get("candidate_family", ""),
        "naive_val_sel_qwk": naive_row.get("val_sel_qwk", ""),
        "naive_val_diag_qwk": naive_row.get("val_diag_qwk", ""),
        "naive_val_sel_range_coverage": naive_row.get("val_sel_range_coverage", ""),
        "naive_risk_certificate_pass": naive_row.get("oag_rc_risk_certificate_pass", ""),
        "naive_risk_reject_reasons": naive_row.get("oag_rc_risk_reject_reasons", ""),
        "naive_minus_rc_val_sel_qwk": safe_float(naive_row.get("val_sel_qwk")) - safe_float(selected_row.get("val_sel_qwk")),
        "naive_disagrees_with_rc": bool(disagreement),
        "naive_rejected_by_risk_certificate": bool(rejected_by_risk),
        "suggested_posthoc_method": suggested_posthoc_method,
    }


def write_report(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    disagreements = [row for row in rows if row.get("naive_disagrees_with_rc") in {True, "True", "true"}]
    risk_rejected = [row for row in rows if row.get("naive_rejected_by_risk_certificate") in {True, "True", "true"}]
    lines = [
        "# OAG-RC Naive-vs-Risk Disagreement Replay\n\n",
        "## Summary\n",
        f"- Runs analyzed: {len(rows)}\n",
        f"- Naive V_sel disagrees with RC in {len(disagreements)}/{len(rows)} runs.\n",
        f"- Naive winner is risk-rejected in {len(risk_rejected)}/{len(rows)} runs.\n",
        "- Use this report to choose targeted posthoc runs only for risk-rejected disagreement cases; do not use posthoc test results for protocol selection.\n\n",
        "## Disagreements\n",
        "| prompt | RC selected | RC test QWK | naive V_sel winner | naive V_sel QWK | risk pass | reject reasons | suggested posthoc method |\n",
        "|---|---|---:|---|---:|---|---|---|\n",
    ]
    for row in disagreements:
        lines.append(
            "| {prompt} | {rc} | {test:.4f} | {naive} | {val:.4f} | {risk} | {reasons} | {method} |\n".format(
                prompt=row.get("prompt", ""),
                rc=row.get("rc_selected_candidate", ""),
                test=safe_float(row.get("rc_selected_test_qwk")),
                naive=row.get("naive_val_sel_candidate", ""),
                val=safe_float(row.get("naive_val_sel_qwk")),
                risk=row.get("naive_risk_certificate_pass", ""),
                reasons=str(row.get("naive_risk_reject_reasons", "")).replace("|", "/"),
                method=row.get("suggested_posthoc_method", ""),
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True, help="OAG-RC run directory or root containing runs.")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)
    run_dirs = find_oag_rc_runs([Path(p) for p in args.run_dir])
    out_dir = Path(args.output_dir) if args.output_dir else Path(args.run_dir[0]) / "analysis"
    rows = [summarize_disagreement(path) for path in run_dirs]
    write_csv(out_dir / "oag_rc_naive_disagreements.csv", rows)
    write_report(out_dir / "oag_rc_naive_disagreements.md", rows)
    print(json.dumps({"n_runs": len(rows), "output_dir": str(out_dir)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
