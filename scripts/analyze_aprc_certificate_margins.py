#!/usr/bin/env python
"""Compute auditable APRC certificate margins from completed candidate rows."""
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
from scripts import run_anchor_budget_experiment as runner  # noqa: E402
from scripts.analysis.summarize_oag_rc_gates import safe_float, safe_int, write_csv  # noqa: E402


def _parent_row(rows: Sequence[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    if not rows:
        return {}
    base_k = min([safe_int(row.get("anchor_count") or row.get("k")) for row in rows if safe_int(row.get("anchor_count") or row.get("k")) > 0] or [9])
    parent, _reason = runner.select_oag_risk_controlled_parent(rows, config=config, base_k=base_k)
    return parent


def _sci_alignment(value: Any) -> float:
    return 1.0 - abs(1.0 - safe_float(value))


def analyze_run(exp_dir: Path) -> List[Dict[str, Any]]:
    rows = common.numeric_selection_rows(exp_dir)
    config = common.load_config(exp_dir)
    parent = _parent_row(rows, config)
    selected_id = common.selected_candidate_id(exp_dir)
    min_range = runner._oag_rc_scale_risk_min_range(config)  # type: ignore[attr-defined]
    cfg = config.get("anchor_budget", {}).get("oag_risk_controlled", {})
    max_gap = float(cfg.get("dynamic_parent_max_diag_sel_qwk_gap", cfg.get("max_diag_sel_qwk_gap", 1.0)))
    token_budget = float(cfg.get("selection_objective", {}).get("token_budget_normalizer", 10000.0))
    out: List[Dict[str, Any]] = []
    for row in rows:
        cid = common.candidate_id(row)
        reasons = row.get("oag_rc_risk_reject_reasons", "")
        parent_sci = parent.get("val_sel_sci", parent.get("score_compression_index", 1.0))
        out.append(
            {
                "prompt": common.infer_prompt_label(exp_dir),
                "split": common.split_key(exp_dir),
                "exp_dir": str(exp_dir),
                "candidate_id": cid,
                "candidate_family": common.family(row),
                "qwk_margin": safe_float(row.get("bootstrap_qwk_lower")),
                "diag_sel_gap_margin": max_gap - abs(safe_float(row.get("val_sel_qwk")) - safe_float(row.get("val_diag_qwk"))),
                "mae_margin": safe_float(parent.get("val_sel_mae")) - safe_float(row.get("val_sel_mae")),
                "sci_margin": _sci_alignment(row.get("val_sel_sci")) - _sci_alignment(parent_sci),
                "range_margin": safe_float(row.get("val_sel_range_coverage")) - min_range,
                "score_tv_margin": safe_float(parent.get("val_sel_score_tv")) - safe_float(row.get("val_sel_score_tv")),
                "high_recall_margin": safe_float(row.get("val_sel_high_recall")) - safe_float(parent.get("val_sel_high_recall")),
                "token_margin": token_budget - safe_float(row.get("anchor_token_cost")),
                "certificate_pass": row.get("oag_rc_risk_certificate_pass"),
                "reject_reasons": reasons,
                "selected_by_aprc": cid == selected_id,
                "selected_by_naive_vsel": cid == common.candidate_id(common.selected_by_naive(rows)),
                "direction_check": "SCI closeness-to-one; score_TV/MAE lower-better; QWK/high/range higher-better",
            }
        )
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    out_dir = Path(args.output_dir)
    rows: List[Dict[str, Any]] = []
    for exp_dir in common.find_runs(args.run_dir):
        rows.extend(analyze_run(exp_dir))
    write_csv(out_dir / "aprc_certificate_margins.csv", rows)
    risky = [row for row in rows if str(row.get("certificate_pass")).lower() != "true" or safe_float(row.get("diag_sel_gap_margin")) < 0]
    notes = [
        f"Candidate rows analyzed: {len(rows)}.",
        f"High-risk or rejected rows: {len(risky)}.",
        "Margin directions checked: SCI is closeness to 1.0; score TV and MAE are lower-better; QWK/high recall/range are higher-better.",
    ]
    common.write_md_table(out_dir / "aprc_certificate_margins.md", "APRC Certificate Margins", rows, notes)
    print(json.dumps({"output_dir": str(out_dir), "rows": len(rows), "risky_rows": len(risky)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

