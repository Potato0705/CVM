"""Verify ICAR audit-isolation artifacts before real GPU experiments.

This verifier is intentionally local and LLM-free. It checks that dry-check and
pilot outputs are consistent with an audit-clean split:

- V_diag, V_sel_decision, and V_audit are reconstructed from the run config.
- V_sel_decision and V_audit are disjoint and match logged hashes.
- estimated scoring calls match the documented formula.
- audit metrics are absent in fake mode and present only when real audit scoring
  has actually produced selected-protocol audit predictions.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_anchor_budget_experiment import load_asap_split  # noqa: E402
from scripts.run_icar_pilot import load_round0_config, split_validation_for_icar  # noqa: E402


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value) == ""


def require(condition: bool, message: str, failures: List[str]) -> None:
    if not condition:
        failures.append(message)


def verify_dry_check(dry_dir: Path, expected_audit_ratio: float, failures: List[str]) -> pd.DataFrame:
    path = dry_dir / "real_dry_check.csv"
    require(path.exists(), f"missing dry-check csv: {path}", failures)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    required = {
        "candidate_file",
        "fold",
        "prompt",
        "seed",
        "val_sel_full_n",
        "val_diag_n",
        "val_sel_n",
        "val_audit_n",
        "val_diag_ids_hash",
        "val_sel_ids_hash",
        "val_audit_ids_hash",
        "audit_ratio",
        "ready_proposals",
        "estimated_candidate_scoring_calls",
        "estimated_selected_audit_calls",
        "estimated_scoring_calls",
        "missing_parent_anchor_ids",
    }
    require(required.issubset(df.columns), f"dry-check csv missing columns: {sorted(required - set(df.columns))}", failures)
    if not required.issubset(df.columns):
        return df

    for row in df.to_dict("records"):
        label = f"P{int(row['prompt'])}/seed{int(row['seed'])}"
        audit_ratio = float(row["audit_ratio"])
        require(abs(audit_ratio - expected_audit_ratio) < 1e-9, f"{label}: audit_ratio mismatch", failures)
        smoke_mode = bool(row.get("smoke_mode", False))
        if not smoke_mode:
            require(int(row["val_sel_n"]) + int(row["val_audit_n"]) == int(row["val_sel_full_n"]), f"{label}: val_sel split sizes do not add up", failures)
        else:
            require(int(row["val_sel_n"]) + int(row["val_audit_n"]) <= int(row["val_sel_full_n"]), f"{label}: smoke val_sel split exceeds full size", failures)
        require(int(row["val_audit_n"]) > 0 if expected_audit_ratio > 0 else int(row["val_audit_n"]) == 0, f"{label}: unexpected audit size", failures)
        scored_proposals = int(row.get("ready_proposals_to_score", row["ready_proposals"]))
        expected_candidate_calls = scored_proposals * (int(row["val_diag_n"]) + int(row["val_sel_n"]))
        require(int(row["estimated_candidate_scoring_calls"]) == expected_candidate_calls, f"{label}: candidate call estimate mismatch", failures)
        require(int(row["estimated_selected_audit_calls"]) == int(row["val_audit_n"]), f"{label}: selected audit call estimate mismatch", failures)
        expected_selected_audit_calls = int(row["val_audit_n"])
        expected_main_track_audit_calls = int(row["val_audit_n"]) if "estimated_main_track_audit_calls" in df.columns else 0
        if "estimated_main_track_audit_calls" in df.columns:
            require(int(row["estimated_main_track_audit_calls"]) == expected_main_track_audit_calls, f"{label}: main-track audit call estimate mismatch", failures)
        expected_baseline_audit_calls = int(row["val_audit_n"]) * 2 if "estimated_baseline_audit_calls" in df.columns else 0
        if "estimated_baseline_audit_calls" in df.columns:
            require(int(row["estimated_baseline_audit_calls"]) == expected_baseline_audit_calls, f"{label}: baseline audit call estimate mismatch", failures)
        require(int(row["estimated_scoring_calls"]) == expected_candidate_calls + expected_selected_audit_calls + expected_main_track_audit_calls + expected_baseline_audit_calls, f"{label}: total call estimate mismatch", failures)
        require(str(row["missing_parent_anchor_ids"]) in ("[]", ""), f"{label}: parent anchors missing from train split", failures)

        cand_path = Path(str(row["candidate_file"]))
        config = load_round0_config(cand_path)
        score_min = int(config["data"]["score_min"])
        score_max = int(config["data"]["score_max"])
        _, val, _ = load_asap_split(config, fold=int(row["fold"]))
        val_diag, val_sel, val_audit, meta = split_validation_for_icar(
            val,
            score_min,
            score_max,
            audit_ratio=audit_ratio,
        )
        diag_ids = {int(x["essay_id"]) for x in val_diag}
        sel_ids = {int(x["essay_id"]) for x in val_sel}
        audit_ids = {int(x["essay_id"]) for x in val_audit}
        require(not (diag_ids & sel_ids), f"{label}: V_diag overlaps V_sel_decision", failures)
        require(not (diag_ids & audit_ids), f"{label}: V_diag overlaps V_audit", failures)
        require(not (sel_ids & audit_ids), f"{label}: V_sel_decision overlaps V_audit", failures)
        require(meta["val_diag_ids_hash"] == str(row["val_diag_ids_hash"]), f"{label}: V_diag hash mismatch", failures)
        require(meta["val_sel_ids_hash"] == str(row["val_sel_ids_hash"]), f"{label}: V_sel_decision hash mismatch", failures)
        require(meta["val_audit_ids_hash"] == str(row["val_audit_ids_hash"]), f"{label}: V_audit hash mismatch", failures)
    return df


def verify_pilot(
    pilot_dir: Path,
    expected_audit_ratio: float,
    expect_real_audit: bool,
    require_agentic_trace: bool,
    failures: List[str],
) -> pd.DataFrame:
    path = pilot_dir / "icar_pilot_summary.csv"
    require(path.exists(), f"missing pilot summary csv: {path}", failures)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    required = {
        "prompt",
        "seed",
        "audit_ratio",
        "val_diag_n",
        "val_sel_n",
        "val_audit_n",
        "validation_replayed_for_audit_split",
        "selected_candidate",
        "selected_val_audit_qwk",
    }
    require(required.issubset(df.columns), f"pilot summary missing columns: {sorted(required - set(df.columns))}", failures)
    if not required.issubset(df.columns):
        return df

    for row in df.to_dict("records"):
        label = f"P{int(row['prompt'])}/seed{int(row['seed'])}"
        require(abs(float(row["audit_ratio"]) - expected_audit_ratio) < 1e-9, f"{label}: pilot audit_ratio mismatch", failures)
        require(bool(row["validation_replayed_for_audit_split"]) is (expected_audit_ratio > 0), f"{label}: replay flag mismatch", failures)
        require(int(row["val_audit_n"]) > 0 if expected_audit_ratio > 0 else int(row["val_audit_n"]) == 0, f"{label}: pilot audit size mismatch", failures)
        if expect_real_audit:
            require(not is_blank(row["selected_val_audit_qwk"]), f"{label}: missing real audit QWK", failures)
        else:
            require(is_blank(row["selected_val_audit_qwk"]), f"{label}: fake run unexpectedly has audit QWK", failures)

    audit_rows = read_jsonl(pilot_dir / "icar_selected_audit_predictions.jsonl")
    expected_audit_rows = int(df["val_audit_n"].sum()) if expect_real_audit else 0
    require(len(audit_rows) == expected_audit_rows, f"selected audit prediction row count mismatch: got {len(audit_rows)}, expected {expected_audit_rows}", failures)
    trace_path = pilot_dir / "icar_agentic_trace.jsonl"
    require((not require_agentic_trace) or trace_path.exists(), f"missing agentic trace: {trace_path}", failures)
    if trace_path.exists():
        trace_rows = read_jsonl(trace_path)
        require(len(trace_rows) == int(df["n_icar_proposals"].sum()) if "n_icar_proposals" in df.columns else True, f"agentic trace row count mismatch: got {len(trace_rows)}", failures)
        for row in trace_rows:
            label = f"{row.get('run_id', 'unknown')} / {row.get('candidate_id', 'unknown')}"
            for key in [
                "parent_candidate_id",
                "failure_trigger",
                "repair_operator",
                "anchor_ids_before",
                "anchor_ids_after",
                "structural_checks",
                "certificate",
            ]:
                require(key in row, f"{label}: trace missing {key}", failures)
    return df


def write_report(out_dir: Path, failures: Sequence[str], dry_rows: int, pilot_rows: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "passed": not failures,
        "n_failures": len(failures),
        "failures": list(failures),
        "dry_rows": int(dry_rows),
        "pilot_rows": int(pilot_rows),
    }
    (out_dir / "audit_gate_verification.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# ICAR Audit Gate Verification",
        "",
        f"- passed: {not failures}",
        f"- dry rows: {dry_rows}",
        f"- pilot rows: {pilot_rows}",
        f"- failures: {len(failures)}",
    ]
    if failures:
        lines.extend(["", "## Failures", *[f"- {x}" for x in failures]])
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-check-dir", type=Path, required=True)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--audit-ratio", type=float, default=0.2)
    parser.add_argument("--expect-real-audit", action="store_true")
    parser.add_argument("--require-agentic-trace", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    failures: List[str] = []
    dry_df = verify_dry_check(args.dry_check_dir, args.audit_ratio, failures)
    pilot_df = verify_pilot(args.pilot_dir, args.audit_ratio, args.expect_real_audit, args.require_agentic_trace, failures)

    out_dir = args.output_dir or (REPO_ROOT / "logs" / "icar_audit_gate" / f"{args.pilot_dir.name}_verification")
    write_report(out_dir, failures, len(dry_df), len(pilot_df))
    print(f"[ICAR audit gate] output={out_dir}")
    if failures:
        for failure in failures:
            print(f"[FAIL] {failure}")
        return 2
    print(f"[PASS] dry_rows={len(dry_df)} pilot_rows={len(pilot_df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
