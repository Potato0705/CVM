#!/usr/bin/env python
"""Compare risk-controlled protocol selection with and without OAG candidates.

The script is log-only. It replays the validation-side OAG-RC selection over
existing ``oag_rc_selection.csv`` rows and never rescores essays or changes an
experiment artifact. It is designed for the RC-OAG claim: does adding the
ordinal-anchor-graph candidate change the selected protocol or improve the
validation-side risk certificate beyond no-anchor/static/retrieval candidates?
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import run_anchor_budget_experiment as runner
from scripts.analysis.summarize_oag_rc_gates import (
    find_oag_rc_runs,
    infer_prompt_label,
    load_json,
    read_csv_rows,
    safe_float,
    safe_int,
    write_csv,
)


BASELINE_FAMILIES = {"no_anchor_backbone", "static_backbone", "retrieval_backbone"}
OAG_ANCHOR_FAMILIES = {"ordinal_boundary_budget"}
OAG_COMPILED_FAMILIES = {
    "ordinal_boundary_instruction_budget",
    "retrieval_grounded_ordinal_boundary_instruction_budget",
}
OAG_RETRIEVAL_GROUNDED_FAMILIES = {"retrieval_grounded_ordinal_boundary_budget"}


def _as_numeric_rows(rows: Sequence[Dict[str, str]]) -> List[Dict[str, Any]]:
    numeric: List[Dict[str, Any]] = []
    int_keys = {"k", "anchor_count", "anchor_selection_seed", "anchor_token_cost", "prompt_tokens", "completion_tokens", "representation_tokens"}
    float_prefixes = ("val_", "bootstrap_", "oag_rc_", "diag_")
    for row in rows:
        out: Dict[str, Any] = dict(row)
        for key, value in row.items():
            if key in int_keys:
                out[key] = safe_int(value)
            elif key.startswith(float_prefixes):
                if key.endswith("_pass") or key.endswith("_eligible_initial"):
                    out[key] = str(value).lower() in {"true", "1", "yes"}
                elif key.endswith("_reasons"):
                    out[key] = value
                else:
                    out[key] = safe_float(value)
        numeric.append(out)
    return numeric


def _load_config(exp_dir: Path) -> Dict[str, Any]:
    for path in [exp_dir / "config.yaml", exp_dir.parent / "config.yaml", exp_dir.parent / "config.yaml.json"]:
        if path.exists():
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".json":
                return json.loads(text)
            import yaml

            return yaml.safe_load(text)
    return {}


def _replay_selection(rows: Sequence[Dict[str, Any]], config: Dict[str, Any], *, base_k: int = 9) -> Tuple[Dict[str, Any], str]:
    if not rows:
        return {}, "no_candidates"
    selected, _parent, reason = runner.choose_oag_risk_controlled_candidate(rows, config=config, base_k=base_k)
    return selected, reason


def _row_by_candidate(rows: Sequence[Dict[str, Any]], candidate_id: str) -> Dict[str, Any]:
    return next((row for row in rows if str(row.get("candidate_id")) == str(candidate_id)), {})


def _family(row: Dict[str, Any]) -> str:
    return str(row.get("candidate_family") or "")


def _risk_pass_count(rows: Sequence[Dict[str, Any]]) -> int:
    count = 0
    for row in rows:
        value = row.get("oag_rc_risk_certificate_pass", "")
        if value is True or str(value).lower() in {"true", "1", "yes"}:
            count += 1
    return count


def summarize_contribution(exp_dir: Path) -> Dict[str, Any]:
    raw_rows = read_csv_rows(exp_dir / "oag_rc_selection.csv")
    rows = _as_numeric_rows(raw_rows)
    config = _load_config(exp_dir)
    selected_payload = load_json(exp_dir / "oag_rc_selected_protocol.json")
    run_summary = load_json(exp_dir / "run_summary.json")
    prompt = infer_prompt_label(exp_dir)

    base_k = 9
    if rows:
        positive_k = [safe_int(row.get("anchor_count") or row.get("k")) for row in rows if safe_int(row.get("anchor_count") or row.get("k")) > 0]
        if positive_k:
            base_k = min(positive_k)

    baseline_rows = [row for row in rows if _family(row) in BASELINE_FAMILIES]
    with_oag_rows = [row for row in rows if _family(row) in (BASELINE_FAMILIES | OAG_ANCHOR_FAMILIES)]
    with_retrieval_grounded_rows = [
        row for row in rows if _family(row) in (BASELINE_FAMILIES | OAG_ANCHOR_FAMILIES | OAG_RETRIEVAL_GROUNDED_FAMILIES)
    ]
    compiled_rows = [row for row in rows if _family(row) in OAG_COMPILED_FAMILIES]

    baseline_sel, baseline_reason = _replay_selection(baseline_rows, config, base_k=base_k)
    with_oag_sel, with_oag_reason = _replay_selection(with_oag_rows, config, base_k=base_k)
    with_grounded_sel, with_grounded_reason = _replay_selection(with_retrieval_grounded_rows, config, base_k=base_k)

    best_oag_val = max([safe_float(row.get("val_sel_qwk")) for row in with_oag_rows if _family(row) in OAG_ANCHOR_FAMILIES] or [0.0])
    best_baseline_val = max([safe_float(row.get("val_sel_qwk")) for row in baseline_rows] or [0.0])
    best_compiled_val = max([safe_float(row.get("val_sel_qwk")) for row in compiled_rows] or [0.0])
    selected_id = str(selected_payload.get("candidate_id") or run_summary.get("oag_rc_selected_candidate_id") or "")

    return {
        "prompt": prompt,
        "exp_dir": str(exp_dir),
        "actual_selected_candidate": selected_id,
        "actual_selected_family": _family(_row_by_candidate(rows, selected_id)),
        "actual_test_qwk": run_summary.get("test_qwk"),
        "actual_mae": run_summary.get("mae"),
        "actual_high_recall": run_summary.get("high_recall"),
        "actual_sci": run_summary.get("SCI"),
        "actual_score_tv": run_summary.get("score_TV"),
        "baseline_selected_candidate": baseline_sel.get("candidate_id"),
        "baseline_selected_family": _family(baseline_sel),
        "baseline_selected_reason": baseline_reason,
        "baseline_val_sel_qwk": baseline_sel.get("val_sel_qwk"),
        "baseline_objective": baseline_sel.get("oag_rc_objective"),
        "with_oag_selected_candidate": with_oag_sel.get("candidate_id"),
        "with_oag_selected_family": _family(with_oag_sel),
        "with_oag_selected_reason": with_oag_reason,
        "with_oag_val_sel_qwk": with_oag_sel.get("val_sel_qwk"),
        "with_oag_objective": with_oag_sel.get("oag_rc_objective"),
        "with_oag_changes_decision": baseline_sel.get("candidate_id") != with_oag_sel.get("candidate_id"),
        "with_grounded_selected_candidate": with_grounded_sel.get("candidate_id"),
        "with_grounded_selected_family": _family(with_grounded_sel),
        "with_grounded_changes_decision": baseline_sel.get("candidate_id") != with_grounded_sel.get("candidate_id"),
        "best_baseline_val_sel_qwk": best_baseline_val,
        "best_oag_anchor_val_sel_qwk": best_oag_val,
        "best_oag_minus_best_baseline_val_sel_qwk": best_oag_val - best_baseline_val,
        "best_compiled_val_sel_qwk": best_compiled_val,
        "compiled_candidate_count": len(compiled_rows),
        "risk_certificate_pass_count": _risk_pass_count(rows),
        "candidate_count": len(rows),
    }


def write_report(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    changed = sum(1 for row in rows if row.get("with_oag_changes_decision") in {True, "True", "true"})
    oag_better = sum(1 for row in rows if safe_float(row.get("best_oag_minus_best_baseline_val_sel_qwk")) > 0.0)
    compiled_bad = sum(
        1
        for row in rows
        if safe_float(row.get("best_compiled_val_sel_qwk"), default=-999.0) < safe_float(row.get("best_baseline_val_sel_qwk"))
        and safe_int(row.get("compiled_candidate_count")) > 0
    )
    lines = [
        "# RC-OAG Contribution Replay\n\n",
        "## Decision Context\n",
        f"- Runs analyzed: {len(rows)}\n",
        f"- Adding OAG-anchor-only changed the RC decision in {changed}/{len(rows)} runs.\n",
        f"- The best OAG-anchor-only candidate beat the best baseline on V_sel in {oag_better}/{len(rows)} runs.\n",
        f"- Compiled boundary-instruction candidates underperformed the best baseline in {compiled_bad}/{len(rows)} runs with compiled candidates.\n",
        "\n## Interpretation\n",
        "If OAG-anchor-only rarely changes the selected protocol, the main claim should emphasize risk-certified protocol selection and use OAG as a conditional boundary-grounding candidate. If it changes selection and improves validation-side risk without test collapse, the ordinal graph component has independent contribution.\n\n",
        "## Replay Table\n",
        "| prompt | baseline RC | with OAG RC | changed | best OAG - best baseline V_sel | actual selected | actual test QWK |\n",
        "|---|---|---|---:|---:|---|---:|\n",
    ]
    for row in rows:
        lines.append(
            "| {prompt} | {baseline_selected_candidate} | {with_oag_selected_candidate} | {changed} | {delta:.4f} | {actual_selected_candidate} | {test:.4f} |\n".format(
                prompt=row.get("prompt", ""),
                baseline_selected_candidate=row.get("baseline_selected_candidate", ""),
                with_oag_selected_candidate=row.get("with_oag_selected_candidate", ""),
                changed=row.get("with_oag_changes_decision"),
                delta=safe_float(row.get("best_oag_minus_best_baseline_val_sel_qwk")),
                actual_selected_candidate=row.get("actual_selected_candidate", ""),
                test=safe_float(row.get("actual_test_qwk")),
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
    rows = [summarize_contribution(path) for path in run_dirs]
    write_csv(out_dir / "rc_oag_contribution_replay.csv", rows)
    write_report(out_dir / "rc_oag_contribution_replay.md", rows)
    print(json.dumps({"n_runs": len(rows), "output_dir": str(out_dir)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
