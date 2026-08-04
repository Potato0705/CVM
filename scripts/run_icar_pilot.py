"""ICAR pilot runner.

The default mode is a local fake-scoring pilot that validates the full ICAR
control flow without calling an LLM. It consumes Round-0 APRC-OAG logs,
generates round-1 repair proposals, assigns deterministic proxy metrics, and
reuses the APRC-OAG certificate selector.

The output schema mirrors OAG-RC candidate rows so the same manifest can be
extended to real GPU scoring.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.validate_icar_design import (  # noqa: E402
    DEFAULT_LOG_ROOT,
    PROMPT_SCORE_RANGES,
    best_expanded_reference,
    failure_profile,
    parse_jsonish_list,
    parse_run_meta,
    read_json,
    read_jsonl,
    repair_proposals,
    safe_float,
    same_budget_parent,
    select_candidate_for_run,
)
from scripts.run_anchor_budget_experiment import (  # noqa: E402
    AnchorRecord,
    annotate_oag_risk_certificate_rows,
    bootstrap_metric_stability,
    choose_oag_risk_controlled_candidate,
    instruction_from_config,
    load_asap_split,
    load_config,
    metrics_from_scored_rows,
    oag_risk_controlled_selection_objective,
    score_items,
    token_len,
)
from scripts.bapr_repair import (  # noqa: E402
    id_list_hash,
    score_distribution,
    score_slot_for,
    score_slot_labels,
    split_val_diag_sel,
)
from scripts.run_icar_dry_run import (  # noqa: E402
    candidate_files_for,
    existing_prompt_anchor_ids,
    validate_proposal,
)


DEFAULT_OUTPUT_ROOT = REPO_ROOT / "logs" / "icar_pilot"


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def dataframe_report_table(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return "```csv\n" + df.to_csv(index=False).strip() + "\n```"


def score_hist(scores: Sequence[Any]) -> Dict[str, int]:
    hist: Dict[str, int] = {}
    for score in scores:
        key = str(int(score))
        hist[key] = hist.get(key, 0) + 1
    return dict(sorted(hist.items(), key=lambda item: int(item[0])))


def candidate_k(row: Dict[str, Any], default: int = 0) -> int:
    try:
        return int(row.get("k") or row.get("anchor_count") or default or 0)
    except Exception:
        return int(default or 0)


def candidate_ids_and_scores(row: Dict[str, Any]) -> Tuple[List[int], List[int]]:
    ids = [int(x) for x in parse_jsonish_list(row.get("anchor_ids"))]
    scores = [int(x) for x in parse_jsonish_list(row.get("anchor_scores"))]
    return ids, scores


def candidate_metric_snapshot(row: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    keys = [
        "qwk",
        "mae",
        "high_recall",
        "max_recall",
        "sci",
        "range_coverage",
        "score_tv",
    ]
    return {key: row.get(f"{prefix}_{key}") for key in keys}


def choose_main_track_candidate(
    rows: Sequence[Dict[str, Any]],
    *,
    config: Dict[str, Any],
    base_k: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """Select within the same-budget k track, excluding expanded candidates."""
    same_budget_rows = [row for row in rows if candidate_k(row, default=base_k) == int(base_k)]
    if not same_budget_rows:
        return {}, {}, "no_same_budget_candidates"
    selected, parent, reason = choose_oag_risk_controlled_candidate(same_budget_rows, config=config, base_k=base_k)
    return selected, parent, f"main_track_{reason}"


def build_agentic_trace_rows(
    *,
    meta: Dict[str, Any],
    parent: Dict[str, Any],
    proposals: Sequence[Dict[str, Any]],
    merged_rows: Sequence[Dict[str, Any]],
    selected: Dict[str, Any],
    main_track_selected: Dict[str, Any],
    selected_reason: str,
    main_track_reason: str,
    audit_metrics: Dict[str, Any],
    main_track_audit_metrics: Dict[str, Any],
) -> List[Dict[str, Any]]:
    candidate_by_id = {str(row.get("candidate_id")): row for row in merged_rows}
    parent_ids, parent_scores = candidate_ids_and_scores(parent)
    selected_id = str(selected.get("candidate_id", ""))
    main_track_id = str(main_track_selected.get("candidate_id", ""))
    trace_rows: List[Dict[str, Any]] = []
    for proposal in proposals:
        candidate_id = str(proposal.get("proposal_id"))
        candidate = candidate_by_id.get(candidate_id, {})
        after_ids = [int(x) for x in proposal.get("anchor_ids", [])]
        after_scores = [int(x) for x in proposal.get("anchor_scores", [])]
        is_selected = candidate_id == selected_id
        is_main_track_selected = candidate_id == main_track_id
        trace_rows.append(
            {
                "run_id": f"p{meta['prompt']}_fold{meta['fold']}_seed{meta['seed']}_round1",
                "prompt": int(meta["prompt"]),
                "fold": int(meta["fold"]),
                "seed": int(meta["seed"]),
                "candidate_id": candidate_id,
                "round": 1,
                "parent_candidate_id": parent.get("candidate_id"),
                "failure_trigger": proposal.get("parent_failures", []),
                "repair_operator": proposal.get("failure"),
                "anchor_ids_before": parent_ids,
                "anchor_ids_after": after_ids,
                "anchor_score_hist_before": score_hist(parent_scores),
                "anchor_score_hist_after": score_hist(after_scores),
                "structural_checks": proposal.get("checks", {}),
                "val_diag_metrics": candidate_metric_snapshot(candidate, "val_diag"),
                "val_sel_decision_metrics": candidate_metric_snapshot(candidate, "val_sel"),
                "certificate": {
                    "status": "safe" if bool(candidate.get("oag_rc_risk_certificate_pass", False)) else "unsafe",
                    "objective": candidate.get("oag_rc_objective"),
                    "diag_sel_gap": candidate.get("oag_rc_diag_sel_gap"),
                    "diag_consistency_pass": candidate.get("oag_rc_diag_consistency_pass"),
                    "scale_risk_pass": candidate.get("oag_rc_scale_risk_pass"),
                    "rejection_reasons": parse_jsonish_list(candidate.get("oag_rc_risk_reject_reasons")),
                },
                "selected": bool(is_selected),
                "selected_reason": selected_reason if is_selected else "",
                "main_track_selected": bool(is_main_track_selected),
                "main_track_selected_reason": main_track_reason if is_main_track_selected else "",
                "audit_metrics_after_freeze": audit_metrics if is_selected else {},
                "main_track_audit_metrics_after_freeze": main_track_audit_metrics if is_main_track_selected else {},
            }
        )
    return trace_rows


def summarize_run(run: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "prompt": run["prompt"],
        "seed": run["seed"],
        "round0_selected_candidate": run["round0_selected_candidate"],
        "round0_selected_k": run["round0_selected_k"],
        "same_budget_parent": run["same_budget_parent"],
        "audit_ratio": run["audit_ratio"],
        "val_diag_n": run["val_diag_n"],
        "val_sel_n": run["val_sel_n"],
        "val_audit_n": run["val_audit_n"],
        "validation_replayed_for_audit_split": run["validation_replayed_for_audit_split"],
        "smoke_mode": run["smoke_mode"],
        "smoke_max_items_per_split": run["smoke_max_items_per_split"],
        "max_ready_proposals_per_run": run["max_ready_proposals_per_run"],
        "failures": ";".join(run["failures"]),
        "n_icar_proposals": run["n_icar_proposals"],
        "merged_candidate_count": run["merged_candidate_count"],
        "selected_candidate": run["selected_candidate"],
        "selected_is_icar": run["selected_is_icar"],
        "selected_reason": run["selected_reason"],
        "selected_k": run["selected_k"],
        "selected_val_sel_qwk": run["selected_val_sel_qwk"],
        "selected_objective": run["selected_objective"],
        "main_track_candidate": run["main_track_candidate"],
        "main_track_is_icar": run["main_track_is_icar"],
        "main_track_reason": run["main_track_reason"],
        "main_track_k": run["main_track_k"],
        "main_track_val_sel_qwk": run["main_track_val_sel_qwk"],
        "main_track_objective": run["main_track_objective"],
        "selected_val_audit_qwk": run["selected_audit_metrics"].get("val_audit_qwk"),
        "selected_val_audit_mae": run["selected_audit_metrics"].get("val_audit_mae"),
        "selected_val_audit_high_recall": run["selected_audit_metrics"].get("val_audit_high_recall"),
        "main_track_val_audit_qwk": run["main_track_audit_metrics"].get("val_audit_qwk"),
        "main_track_val_audit_mae": run["main_track_audit_metrics"].get("val_audit_mae"),
        "main_track_val_audit_high_recall": run["main_track_audit_metrics"].get("val_audit_high_recall"),
        "round0_val_audit_qwk": run["round0_audit_metrics"].get("val_audit_qwk"),
        "round0_val_audit_mae": run["round0_audit_metrics"].get("val_audit_mae"),
        "same_budget_parent_val_audit_qwk": run["same_budget_parent_audit_metrics"].get("val_audit_qwk"),
        "same_budget_parent_val_audit_mae": run["same_budget_parent_audit_metrics"].get("val_audit_mae"),
        "selected_vs_round0_val_audit_qwk_delta": (
            None
            if run["selected_audit_metrics"].get("val_audit_qwk") is None
            or run["round0_audit_metrics"].get("val_audit_qwk") is None
            else float(run["selected_audit_metrics"]["val_audit_qwk"]) - float(run["round0_audit_metrics"]["val_audit_qwk"])
        ),
        "selected_vs_parent_val_audit_qwk_delta": (
            None
            if run["selected_audit_metrics"].get("val_audit_qwk") is None
            or run["same_budget_parent_audit_metrics"].get("val_audit_qwk") is None
            else float(run["selected_audit_metrics"]["val_audit_qwk"]) - float(run["same_budget_parent_audit_metrics"]["val_audit_qwk"])
        ),
        "main_track_vs_round0_val_audit_qwk_delta": (
            None
            if run["main_track_audit_metrics"].get("val_audit_qwk") is None
            or run["round0_audit_metrics"].get("val_audit_qwk") is None
            else float(run["main_track_audit_metrics"]["val_audit_qwk"]) - float(run["round0_audit_metrics"]["val_audit_qwk"])
        ),
        "main_track_vs_parent_val_audit_qwk_delta": (
            None
            if run["main_track_audit_metrics"].get("val_audit_qwk") is None
            or run["same_budget_parent_audit_metrics"].get("val_audit_qwk") is None
            else float(run["main_track_audit_metrics"]["val_audit_qwk"]) - float(run["same_budget_parent_audit_metrics"]["val_audit_qwk"])
        ),
    }


def write_pilot_outputs(
    *,
    out_dir: Path,
    runs: Sequence[Dict[str, Any]],
    score_mode: str,
    audit_ratio: float,
    smoke_max_items_per_split: int,
    max_ready_proposals_per_run: int,
    partial: bool = False,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = [row for run in runs for row in run["candidate_rows"]]
    icar_rows = [row for run in runs for row in run["icar_rows"]]
    proposal_rows = [row for run in runs for row in run["ready_proposals"]]
    audit_prediction_rows = [row for run in runs for row in run["audit_prediction_rows"]]
    main_track_audit_prediction_rows = [row for run in runs for row in run.get("main_track_audit_prediction_rows", [])]
    baseline_audit_prediction_rows = [row for run in runs for row in run["baseline_audit_prediction_rows"]]
    agentic_trace_rows = [row for run in runs for row in run["agentic_trace_rows"]]
    unique_icar_banks = {
        (str(row.get("icar_prompt", "")), str(row.get("icar_seed", "")), str(row.get("icar_bank_signature", "")))
        for row in icar_rows
    }
    unique_prompt_banks = {
        (str(row.get("icar_prompt", "")), str(row.get("icar_bank_signature", "")))
        for row in icar_rows
    }
    write_jsonl(out_dir / "icar_merged_candidates.jsonl", all_rows)
    write_jsonl(out_dir / "icar_round1_candidates.jsonl", icar_rows)
    write_jsonl(out_dir / "icar_ready_proposals.jsonl", proposal_rows)
    write_jsonl(out_dir / "icar_agentic_trace.jsonl", agentic_trace_rows)
    write_jsonl(out_dir / "icar_selected_audit_predictions.jsonl", audit_prediction_rows)
    write_jsonl(out_dir / "icar_main_track_audit_predictions.jsonl", main_track_audit_prediction_rows)
    write_jsonl(out_dir / "icar_baseline_audit_predictions.jsonl", baseline_audit_prediction_rows)
    summary_rows = [summarize_run(run) for run in runs]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "icar_pilot_summary.csv", index=False)
    (out_dir / "icar_pilot_summary.json").write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    report = [
        f"# ICAR Pilot {score_mode.title()}-Scoring Run",
        "",
        f"- status: {'partial checkpoint' if partial else 'complete'}",
        f"- runs: {len(runs)}",
        f"- ICAR round-1 candidates: {len(icar_rows)}",
        f"- agentic trace rows: {len(agentic_trace_rows)}",
        f"- unique ICAR banks by prompt signature: {len(unique_prompt_banks)}",
        f"- unique ICAR banks by seed signature: {len(unique_icar_banks)}",
        f"- ICAR selected runs: {int(summary_df['selected_is_icar'].sum()) if len(summary_df) else 0}",
        f"- audit ratio: {float(audit_ratio):.3f}",
        f"- Round-0 validation replayed for audit split: {bool(audit_ratio > 0.0)}",
        f"- selected audit prediction rows: {len(audit_prediction_rows)}",
        f"- main-track audit prediction rows: {len(main_track_audit_prediction_rows)}",
        f"- baseline audit prediction rows: {len(baseline_audit_prediction_rows)}",
        f"- smoke mode: {bool(smoke_max_items_per_split > 0 or max_ready_proposals_per_run > 0)}",
        f"- smoke max items per split: {int(smoke_max_items_per_split)}",
        f"- max ready proposals per run: {int(max_ready_proposals_per_run)}",
        "",
        "## Summary",
        dataframe_report_table(summary_df) if len(summary_df) else "(no completed runs yet)",
        "",
        (
            "This is a control-flow validation only. The metric values are deterministic structural proxies, not LLM scoring results."
            if score_mode == "fake"
            else "This run scored ICAR proposals on V_diag/V_sel with the configured local LLM. Test labels are not used."
        ),
    ]
    (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    return summary_df


def split_sel_audit(
    val_sel_full: Sequence[Dict[str, Any]],
    score_min: int,
    score_max: int,
    audit_ratio: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Split the selection partition into decision and monitor-only audit sets."""

    if audit_ratio <= 0.0:
        decision = sorted(val_sel_full, key=lambda x: int(x["essay_id"]))
        return decision, [], {
            "val_sel_decision_ids_hash": id_list_hash([int(x["essay_id"]) for x in decision]),
            "val_audit_ids_hash": id_list_hash([]),
            "val_sel_decision_n": len(decision),
            "val_audit_n": 0,
            "val_audit_ratio": 0.0,
            "val_audit_score_distribution": score_distribution([], score_min, score_max),
            "val_audit_slot_distribution": {},
        }

    by_slot: Dict[str, List[Dict[str, Any]]] = {slot: [] for slot in score_slot_labels(score_min, score_max)}
    for item in sorted(
        val_sel_full,
        key=lambda x: (
            score_slot_for(int(x["domain1_score"]), score_min, score_max),
            int(x["domain1_score"]),
            int(x["essay_id"]),
        ),
    ):
        by_slot.setdefault(score_slot_for(int(item["domain1_score"]), score_min, score_max), []).append(item)

    decision: List[Dict[str, Any]] = []
    audit: List[Dict[str, Any]] = []
    for slot in score_slot_labels(score_min, score_max):
        rows = by_slot.get(slot, [])
        if len(rows) <= 1:
            decision.extend(rows)
            continue
        n_audit = int(round(len(rows) * audit_ratio))
        n_audit = min(max(1, n_audit), len(rows) - 1)
        decision.extend(rows[:-n_audit])
        audit.extend(rows[-n_audit:])

    decision = sorted(decision, key=lambda x: int(x["essay_id"]))
    audit = sorted(audit, key=lambda x: int(x["essay_id"]))
    audit_slots = {
        slot: sum(1 for x in audit if score_slot_for(int(x["domain1_score"]), score_min, score_max) == slot)
        for slot in score_slot_labels(score_min, score_max)
    }
    return decision, audit, {
        "val_sel_decision_ids_hash": id_list_hash([int(x["essay_id"]) for x in decision]),
        "val_audit_ids_hash": id_list_hash([int(x["essay_id"]) for x in audit]),
        "val_sel_decision_n": len(decision),
        "val_audit_n": len(audit),
        "val_audit_ratio": float(audit_ratio),
        "val_audit_score_distribution": score_distribution(
            [int(x["domain1_score"]) for x in audit],
            score_min,
            score_max,
        ),
        "val_audit_slot_distribution": audit_slots,
    }


def split_validation_for_icar(
    val: Sequence[Dict[str, Any]],
    score_min: int,
    score_max: int,
    audit_ratio: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    val_diag, val_sel_full, base_meta = split_val_diag_sel(val, score_min, score_max, diag_ratio=0.5)
    val_sel, val_audit, audit_meta = split_sel_audit(val_sel_full, score_min, score_max, audit_ratio)
    meta = {
        **base_meta,
        **audit_meta,
        "val_sel_full_n": len(val_sel_full),
        "val_sel_full_ids_hash": base_meta.get("val_sel_ids_hash"),
        "val_sel_ids_hash": audit_meta["val_sel_decision_ids_hash"],
        "audit_split_policy": "score_slot_tail_holdout" if audit_ratio > 0.0 else "disabled",
    }
    return val_diag, val_sel, val_audit, meta


def limit_split_for_smoke(items: Sequence[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    if limit <= 0:
        return list(items)
    return sorted(items, key=lambda x: int(x["essay_id"]))[: int(limit)]


def scored_rows_metrics_payload(
    val_sel_rows: Sequence[Dict[str, Any]],
    val_diag_rows: Sequence[Dict[str, Any]],
    *,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    seed: int,
) -> Dict[str, Any]:
    val_sel_metrics = metrics_from_scored_rows(val_sel_rows, score_min, score_max)
    val_diag_metrics = metrics_from_scored_rows(val_diag_rows, score_min, score_max)
    stability = bootstrap_metric_stability(
        val_sel_rows,
        score_min,
        score_max,
        n_bootstrap=int(config.get("anchor_budget", {}).get("oag_risk_controlled", {}).get("selection_bootstrap", 5)),
        seed=int(seed),
    )
    return {
        "val_sel_qwk": float(val_sel_metrics.get("qwk", 0.0) or 0.0),
        "val_sel_mae": float(val_sel_metrics.get("mae", 0.0) or 0.0),
        "val_sel_high_recall": float(val_sel_metrics.get("high_recall", 0.0) or 0.0),
        "val_sel_max_recall": float(val_sel_metrics.get("max_recall", 0.0) or 0.0),
        "val_sel_sci": float(val_sel_metrics.get("score_compression_index", 0.0) or 0.0),
        "val_sel_range_coverage": float(val_sel_metrics.get("range_coverage", 0.0) or 0.0),
        "val_sel_score_tv": float(val_sel_metrics.get("score_tv", 0.0) or 0.0),
        "val_diag_qwk": float(val_diag_metrics.get("qwk", 0.0) or 0.0),
        "val_diag_mae": float(val_diag_metrics.get("mae", 0.0) or 0.0),
        "val_diag_high_recall": float(val_diag_metrics.get("high_recall", 0.0) or 0.0),
        "val_diag_score_tv": float(val_diag_metrics.get("score_tv", 0.0) or 0.0),
        "diag_sel_qwk_gap": abs(
            float(val_sel_metrics.get("qwk", 0.0) or 0.0)
            - float(val_diag_metrics.get("qwk", 0.0) or 0.0)
        ),
        "bootstrap_qwk_mean": float(stability.get("qwk_mean", 0.0) or 0.0),
        "bootstrap_qwk_std": float(stability.get("qwk_std", 0.0) or 0.0),
        "bootstrap_qwk_lower": float(stability.get("qwk_lower", 0.0) or 0.0),
    }


def objective_from_metrics(
    *,
    metrics: Dict[str, Any],
    token_cost: int,
    anchor_count: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
) -> float:
    objective_metrics = {
        "qwk": metrics["val_sel_qwk"],
        "mae": metrics["val_sel_mae"],
        "range_coverage": metrics["val_sel_range_coverage"],
        "high_recall": metrics["val_sel_high_recall"],
        "score_tv": metrics["val_sel_score_tv"],
        "score_compression_index": metrics["val_sel_sci"],
        "val_diag_qwk": metrics["val_diag_qwk"],
        "val_diag_mae": metrics["val_diag_mae"],
    }
    stability = {
        "qwk_mean": metrics["bootstrap_qwk_mean"],
        "qwk_std": metrics["bootstrap_qwk_std"],
        "qwk_lower": metrics["bootstrap_qwk_lower"],
    }
    return oag_risk_controlled_selection_objective(
        objective_metrics,
        token_cost=token_cost,
        anchor_count=anchor_count,
        score_min=score_min,
        score_max=score_max,
        config=config,
        stability=stability,
    )


def fake_metrics(parent: Dict[str, Any], prop: Dict[str, Any], prompt: int) -> Dict[str, Any]:
    """Deterministic structural proxy for local pipeline validation.

    This is not a scientific score. It creates plausible metric movement from
    proposal structure so the selection, certificate, and lineage outputs can be
    checked locally before GPU time is spent.
    """

    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    span = max(1, score_max - score_min)
    q = prop["quality"]
    checks = prop["checks"]
    parent_qwk = safe_float(parent.get("val_sel_qwk"), 0.0)
    parent_mae = safe_float(parent.get("val_sel_mae"), span / 2)
    parent_sci = safe_float(parent.get("val_sel_sci"), 0.8)
    parent_range = safe_float(parent.get("val_sel_range_coverage"), 0.0)
    parent_high = safe_float(parent.get("val_sel_high_recall"), 0.0)
    novelty = safe_float(checks.get("new_anchor_fraction"), 0.0)
    scaffold_gain = 0.03 * float(q.get("span_norm", 0.0)) + 0.02 * int(bool(q.get("has_max")))
    novelty_gain = 0.025 * novelty
    failure_gain = 0.015 if prop.get("failure") == "high_tail_under_scoring" else 0.01
    qwk = clamp(parent_qwk + scaffold_gain + novelty_gain + failure_gain, -0.1, 0.95)
    mae = max(0.0, parent_mae - 0.08 * span * float(q.get("span_norm", 0.0)) - 0.03 * span * novelty)
    range_cov = clamp(max(parent_range, float(q.get("span_norm", 0.0))), 0.0, 1.0)
    high_recall = clamp(max(parent_high, float(q.get("high_count", 0)) / max(1.0, float(q.get("n", 1))) * 0.45), 0.0, 1.0)
    sci = clamp(max(parent_sci, 0.82 + 0.12 * float(q.get("span_norm", 0.0))), 0.0, 1.2)
    tv = clamp(1.0 - range_cov * 0.55, 0.0, 1.0)
    diag_qwk = clamp(qwk - 0.015 + 0.01 * novelty, -0.1, 0.95)
    diag_mae = mae + 0.02 * span
    qwk_std = clamp(0.055 - 0.02 * novelty - 0.01 * float(q.get("span_norm", 0.0)), 0.005, 0.08)
    return {
        "val_sel_qwk": qwk,
        "val_sel_mae": mae,
        "val_sel_high_recall": high_recall,
        "val_sel_max_recall": 1.0 if bool(q.get("has_max")) and high_recall > 0.2 else 0.0,
        "val_sel_sci": sci,
        "val_sel_range_coverage": range_cov,
        "val_sel_score_tv": tv,
        "val_diag_qwk": diag_qwk,
        "val_diag_mae": diag_mae,
        "val_diag_high_recall": max(0.0, high_recall - 0.03),
        "val_diag_score_tv": min(1.0, tv + 0.02),
        "diag_sel_qwk_gap": abs(qwk - diag_qwk),
        "bootstrap_qwk_mean": qwk - qwk_std / 2,
        "bootstrap_qwk_std": qwk_std,
        "bootstrap_qwk_lower": qwk - qwk_std,
    }


def real_metrics(
    *,
    proposal: Dict[str, Any],
    config: Dict[str, Any],
    backend: Any,
    train: Sequence[Dict[str, Any]],
    val_diag: Sequence[Dict[str, Any]],
    val_sel: Sequence[Dict[str, Any]],
    prompt: int,
    seed: int,
    candidate_index: int,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    score_min = int(config["data"]["score_min"])
    score_max = int(config["data"]["score_max"])
    train_by_id = {int(x["essay_id"]): x for x in train}
    anchors = []
    for essay_id in [int(x) for x in proposal["anchor_ids"]]:
        row = train_by_id.get(essay_id)
        if row is None:
            raise ValueError(f"ICAR proposal anchor {essay_id} is not in the train split for P{prompt}.")
        anchors.append(
            AnchorRecord(
                essay_id=int(row["essay_id"]),
                gold_score=int(row["domain1_score"]),
                prompt_id=int(prompt),
                token_length=token_len(row["essay_text"]),
                source_split="train",
                selection_score=0.0,
                selection_reason=f"icar:{proposal.get('failure')}",
                essay_text=row["essay_text"],
            )
        )
    instruction = instruction_from_config(config)
    val_sel_rows, usage = score_items(backend, val_sel, instruction, anchors, score_min, score_max)
    val_diag_rows, diag_usage = score_items(backend, val_diag, instruction, anchors, score_min, score_max)
    usage = {
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0) + int(diag_usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0) + int(diag_usage.get("completion_tokens", 0) or 0),
        "representation_tokens": int(usage.get("representation_tokens", 0) or 0) + int(diag_usage.get("representation_tokens", 0) or 0),
    }
    metrics = scored_rows_metrics_payload(
        val_sel_rows,
        val_diag_rows,
        score_min=score_min,
        score_max=score_max,
        config=config,
        seed=int(seed) + int(candidate_index),
    )
    return metrics, usage


def proposal_to_candidate_row(
    *,
    proposal: Dict[str, Any],
    parent: Dict[str, Any],
    prompt: int,
    seed: int,
    config: Dict[str, Any],
    metrics: Optional[Dict[str, Any]] = None,
    usage: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    metrics = metrics or fake_metrics(parent, proposal, prompt)
    usage = usage or {"prompt_tokens": 0, "completion_tokens": 0, "representation_tokens": 0}
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    token_cost = int(proposal["quality"].get("token_cost", 0) or 0)
    objective = objective_from_metrics(
        metrics=metrics,
        token_cost=token_cost,
        anchor_count=len(proposal["anchor_ids"]),
        score_min=score_min,
        score_max=score_max,
        config=config,
    )
    bank_signature = ",".join(map(str, sorted(int(x) for x in proposal["anchor_ids"])))
    return {
        "candidate_id": str(proposal["proposal_id"]),
        "candidate_family": "icar_repair_k9",
        "anchor_method": "icar_certificate_guided_repair",
        "instruction_mode": "base",
        "k": len(proposal["anchor_ids"]),
        "anchor_selection_seed": int(seed),
        **metrics,
        "oag_rc_objective": float(objective),
        "anchor_count": len(proposal["anchor_ids"]),
        "anchor_token_cost": token_cost,
        "anchor_ids": json.dumps([int(x) for x in proposal["anchor_ids"]]),
        "anchor_scores": json.dumps([int(x) for x in proposal["anchor_scores"]]),
        "representation_changed_anchor_choice": True,
        "representation_features_used": json.dumps(
            [
                "icar_failure_profile",
                "parent_conditioned_anchor_repair",
                "validation_risk_controlled_selection",
            ],
            ensure_ascii=False,
        ),
        "candidate_dir": "",
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "representation_tokens": int(usage.get("representation_tokens", 0) or 0),
        "icar_round": 1,
        "icar_prompt": int(prompt),
        "icar_seed": int(seed),
        "icar_parent_candidate": parent.get("candidate_id"),
        "icar_repair_failure": proposal.get("failure"),
        "icar_parent_failures": json.dumps(proposal.get("parent_failures", []), ensure_ascii=False),
        "icar_structural_checks": json.dumps(proposal.get("checks", {}), ensure_ascii=False),
        "icar_bank_signature": bank_signature,
    }


def prediction_subset(
    pred_df: pd.DataFrame,
    *,
    candidate_id: str,
    split: str,
    essay_ids: set[int],
) -> List[Dict[str, Any]]:
    subset = pred_df[
        (pred_df["candidate_id"].astype(str) == str(candidate_id))
        & (pred_df["split"].astype(str) == str(split))
        & (pred_df["essay_id"].astype(int).isin(essay_ids))
    ]
    found_ids = {int(x) for x in subset["essay_id"].tolist()}
    missing = sorted(int(x) for x in essay_ids if int(x) not in found_ids)
    if missing:
        raise ValueError(f"Missing {split} predictions for {candidate_id}: {missing[:10]}")
    return [
        {
            "essay_id": int(row["essay_id"]),
            "gold_score": int(row["gold_score"]),
            "pred_score": int(row["pred_score"]),
            "raw_text": str(row.get("raw_text", "")),
            "prompt_tokens": int(row.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(row.get("completion_tokens", 0) or 0),
        }
        for _, row in subset.iterrows()
    ]


def replay_round0_rows_for_audit_split(
    rows: Sequence[Dict[str, Any]],
    *,
    cand_path: Path,
    config: Dict[str, Any],
    val_diag: Sequence[Dict[str, Any]],
    val_sel: Sequence[Dict[str, Any]],
    seed: int,
) -> List[Dict[str, Any]]:
    """Recompute existing Round-0 candidate metrics for a held-out audit split.

    Existing APRC-OAG logs contain per-candidate predictions for the original
    val_diag/val_sel split. When ICAR withholds part of val_sel as V_audit, the
    Round-0 rows must be replayed on the same decision subset before selection;
    otherwise Round 0 and ICAR would be compared under different validation
    evidence.
    """

    pred_path = cand_path.parent / "oag_rc_candidate_val_sel_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"Cannot replay Round-0 metrics without {pred_path}")
    pred_df = pd.read_csv(pred_path)
    score_min = int(config["data"]["score_min"])
    score_max = int(config["data"]["score_max"])
    diag_ids = {int(x["essay_id"]) for x in val_diag}
    sel_ids = {int(x["essay_id"]) for x in val_sel}
    replayed = []
    for idx, row in enumerate(rows):
        candidate_id = str(row.get("candidate_id"))
        diag_rows = prediction_subset(pred_df, candidate_id=candidate_id, split="val_diag", essay_ids=diag_ids)
        sel_rows = prediction_subset(pred_df, candidate_id=candidate_id, split="val_sel", essay_ids=sel_ids)
        metrics = scored_rows_metrics_payload(
            sel_rows,
            diag_rows,
            score_min=score_min,
            score_max=score_max,
            config=config,
            seed=int(seed) + idx,
        )
        anchor_count = int(row.get("anchor_count", row.get("k", 0)) or 0)
        token_cost = int(row.get("anchor_token_cost", 0) or 0)
        replayed.append(
            {
                **row,
                **metrics,
                "oag_rc_objective": objective_from_metrics(
                    metrics=metrics,
                    token_cost=token_cost,
                    anchor_count=anchor_count,
                    score_min=score_min,
                    score_max=score_max,
                    config=config,
                ),
                "validation_replayed_for_audit_split": True,
                "validation_replay_source": str(pred_path),
            }
        )
    return replayed


def anchor_records_from_candidate(
    candidate: Dict[str, Any],
    *,
    train: Sequence[Dict[str, Any]],
    prompt: int,
    reason: str,
) -> List[AnchorRecord]:
    train_by_id = {int(x["essay_id"]): x for x in train}
    anchors = []
    for essay_id in [int(x) for x in parse_jsonish_list(candidate.get("anchor_ids"))]:
        row = train_by_id.get(essay_id)
        if row is None:
            raise ValueError(f"Selected candidate anchor {essay_id} is not in the train split for P{prompt}.")
        anchors.append(
            AnchorRecord(
                essay_id=int(row["essay_id"]),
                gold_score=int(row["domain1_score"]),
                prompt_id=int(prompt),
                token_length=token_len(row["essay_text"]),
                source_split="train",
                selection_score=0.0,
                selection_reason=reason,
                essay_text=row["essay_text"],
            )
        )
    return anchors


def score_selected_audit(
    *,
    selected: Dict[str, Any],
    config: Dict[str, Any],
    backend: Any,
    train: Sequence[Dict[str, Any]],
    val_audit: Sequence[Dict[str, Any]],
    prompt: int,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, int], List[Dict[str, Any]]]:
    if not val_audit:
        return {}, {"prompt_tokens": 0, "completion_tokens": 0, "representation_tokens": 0}, []
    score_min = int(config["data"]["score_min"])
    score_max = int(config["data"]["score_max"])
    anchors = anchor_records_from_candidate(
        selected,
        train=train,
        prompt=prompt,
        reason=f"audit:selected:{selected.get('candidate_id')}",
    )
    print(
        f"[ICAR real] P{prompt} seed{seed} audit selected={selected.get('candidate_id')} "
        f"items={len(val_audit)} anchors={len(anchors)}",
        flush=True,
    )
    audit_rows, usage = score_items(
        backend,
        val_audit,
        instruction_from_config(config),
        anchors,
        score_min,
        score_max,
    )
    metrics = metrics_from_scored_rows(audit_rows, score_min, score_max)
    payload = {
        "val_audit_qwk": float(metrics.get("qwk", 0.0) or 0.0),
        "val_audit_mae": float(metrics.get("mae", 0.0) or 0.0),
        "val_audit_high_recall": float(metrics.get("high_recall", 0.0) or 0.0),
        "val_audit_max_recall": float(metrics.get("max_recall", 0.0) or 0.0),
        "val_audit_sci": float(metrics.get("score_compression_index", 0.0) or 0.0),
        "val_audit_range_coverage": float(metrics.get("range_coverage", 0.0) or 0.0),
        "val_audit_score_tv": float(metrics.get("score_tv", 0.0) or 0.0),
    }
    print(
        f"[ICAR real] P{prompt} seed{seed} audit done "
        f"qwk={payload['val_audit_qwk']:.4f} mae={payload['val_audit_mae']:.4f}",
        flush=True,
    )
    tagged_rows = [
        {
            **row,
            "candidate_id": selected.get("candidate_id"),
            "prompt": int(prompt),
            "seed": int(seed),
            "split": "val_audit",
        }
        for row in audit_rows
    ]
    return payload, usage, tagged_rows


def load_round0_config(cand_path: Path) -> Dict[str, Any]:
    cfg = cand_path.parent / "config.yaml"
    if cfg.exists():
        return load_config(cfg)
    parent_cfg = cand_path.parent.parent / "config.yaml"
    if parent_cfg.exists():
        return load_config(parent_cfg)
    raise FileNotFoundError(f"Cannot find config.yaml near {cand_path}")


def prepare_run(
    cand_path: Path,
    existing_ids_by_prompt: Dict[int, set[int]],
    k: int,
    max_per_failure: int,
    *,
    score_mode: str,
    audit_ratio: float,
    smoke_max_items_per_split: int = 0,
    max_ready_proposals_per_run: int = 0,
    proposer: str = "template",
    score_test: bool = False,
    backend: Any = None,
) -> Dict[str, Any]:
    meta = parse_run_meta(cand_path)
    if not meta:
        raise ValueError(f"Cannot parse metadata from {cand_path}")
    rows = read_jsonl(cand_path)
    summary = read_json(cand_path.parent / "run_summary.json")
    config = load_round0_config(cand_path)
    rc_cfg = config.setdefault("anchor_budget", {}).setdefault("oag_risk_controlled", {})
    families = set(rc_cfg.get("dynamic_parent_candidate_families", []))
    families.add("icar_repair_k9")
    rc_cfg["dynamic_parent_candidate_families"] = sorted(families)
    train, val, test = load_asap_split(config, fold=int(meta["fold"]))
    score_min = int(config["data"]["score_min"])
    score_max = int(config["data"]["score_max"])
    val_diag, val_sel, val_audit, split_meta = split_validation_for_icar(
        val,
        score_min,
        score_max,
        audit_ratio=float(audit_ratio),
    )
    smoke_mode = int(smoke_max_items_per_split) > 0 or int(max_ready_proposals_per_run) > 0
    if int(smoke_max_items_per_split) > 0:
        val_diag = limit_split_for_smoke(val_diag, int(smoke_max_items_per_split))
        val_sel = limit_split_for_smoke(val_sel, int(smoke_max_items_per_split))
        val_audit = limit_split_for_smoke(val_audit, int(smoke_max_items_per_split))
        split_meta = {
            **split_meta,
            "smoke_max_items_per_split": int(smoke_max_items_per_split),
            "smoke_val_diag_n": len(val_diag),
            "smoke_val_sel_n": len(val_sel),
            "smoke_val_audit_n": len(val_audit),
        }
    if audit_ratio > 0.0:
        rows = replay_round0_rows_for_audit_split(
            rows,
            cand_path=cand_path,
            config=config,
            val_diag=val_diag,
            val_sel=val_sel,
            seed=int(meta["seed"]),
        )
        rows = annotate_oag_risk_certificate_rows(rows, config=config, base_k=k)
        summary_for_selection: Dict[str, Any] = {}
    else:
        summary_for_selection = summary
    parent = same_budget_parent(rows, summary_for_selection, k=k)
    selected0 = select_candidate_for_run(rows, summary_for_selection)
    train_ids = {int(x["essay_id"]) for x in train}

    failures = failure_profile(parent, meta["prompt"])
    expanded_reference = best_expanded_reference(rows, k=k)
    existing_ids_prompt = existing_ids_by_prompt.get(int(meta["prompt"]), set())
    proposals_raw: List[Dict[str, Any]] = []
    proposer_meta: Dict[str, Any] = {}
    if proposer in ("template", "both"):
        proposals_raw.extend(
            repair_proposals(
                train,
                parent,
                meta["prompt"],
                failures,
                k=k,
                max_per_failure=max_per_failure,
                reference_row=expanded_reference,
            )
        )
    if proposer in ("llm", "both"):
        if backend is None:
            raise ValueError(
                "proposer='llm'/'both' requires an initialized LocalLlamaBackend (use --score-mode real)."
            )
        from scripts.analysis.icar_llm_proposer import llm_repair_proposals

        llm_props, proposer_meta = llm_repair_proposals(
            backend=backend,
            train=train,
            parent_row=parent,
            prompt=meta["prompt"],
            k=k,
            existing_ids=existing_ids_prompt,
            failures=failures,
            verbose=True,
        )
        proposals_raw.extend(llm_props)
    if proposer == "generative":
        if backend is None:
            raise ValueError(
                "proposer='generative' requires an initialized LocalLlamaBackend (use --score-mode real)."
            )
        from scripts.analysis.icar_generative_anchors import generative_repair_proposals

        gen_props, synthetic_rows, gen_meta = generative_repair_proposals(
            backend=backend,
            train=train,
            parent_row=parent,
            prompt=meta["prompt"],
            instruction=instruction_from_config(config),
            k=k,
            existing_ids=existing_ids_prompt,
            max_targets=3,
            per_target=2,
            doses=(2, 4, 6),
            verbose=True,
        )
        # Register generated anchors in the train pool so the SAME materialization /
        # certificate / audit path (real_metrics, score_selected_audit) resolves their
        # essay_text by id. Retrieval baselines load from a fixed jsonl and are
        # unaffected, so the generated-vs-retrieval comparison stays fair.
        if synthetic_rows:
            train = [*train, *synthetic_rows]
            train_ids = train_ids | {int(r["essay_id"]) for r in synthetic_rows}
        proposer_meta = {kk: vv for kk, vv in gen_meta.items() if kk != "all_synthetic_rows"}
        proposals_raw.extend(gen_props)
    proposals = []
    for idx, prop in enumerate(proposals_raw):
        checks = validate_proposal(
            prop,
            prompt=meta["prompt"],
            train_ids=train_ids,
            existing_ids=existing_ids_by_prompt.get(int(meta["prompt"]), set()),
            k=k,
        )
        proposal = {
            **prop,
            **meta,
            "proposal_id": f"p{meta['prompt']}_s{meta['seed']}_r1_{prop['failure']}_{idx}",
            "parent_candidate": parent.get("candidate_id"),
            "parent_failures": failures,
            "checks": checks,
        }
        if checks["all_ok"]:
            proposals.append(proposal)
    if int(max_ready_proposals_per_run) > 0:
        proposals = proposals[: int(max_ready_proposals_per_run)]
    icar_rows = []
    if score_mode == "real":
        print(
            f"[ICAR real] P{meta['prompt']} seed{meta['seed']} scoring "
            f"{len(proposals)} ICAR proposals; val_sel={len(val_sel)} val_diag={len(val_diag)} "
            f"val_audit={len(val_audit)}",
            flush=True,
        )
    for idx, proposal in enumerate(proposals):
        usage = None
        metrics = None
        if score_mode == "real":
            if backend is None:
                raise ValueError("score_mode='real' requires an initialized LocalLlamaBackend.")
            print(
                f"[ICAR real] P{meta['prompt']} seed{meta['seed']} proposal "
                f"{idx + 1}/{len(proposals)} id={proposal['proposal_id']} "
                f"failure={proposal.get('failure')} anchors={proposal.get('anchor_ids')}",
                flush=True,
            )
            metrics, usage = real_metrics(
                proposal=proposal,
                config=config,
                backend=backend,
                train=train,
                val_diag=val_diag,
                val_sel=val_sel,
                prompt=meta["prompt"],
                seed=meta["seed"],
                candidate_index=idx,
            )
            print(
                f"[ICAR real] P{meta['prompt']} seed{meta['seed']} proposal "
                f"{idx + 1}/{len(proposals)} done "
                f"val_sel_qwk={metrics['val_sel_qwk']:.4f} "
                f"val_diag_qwk={metrics['val_diag_qwk']:.4f}",
                flush=True,
            )
        icar_rows.append(
            proposal_to_candidate_row(
                proposal=proposal,
                parent=parent,
                prompt=meta["prompt"],
                seed=meta["seed"],
                config=config,
                metrics=metrics,
                usage=usage,
            )
        )
    merged_rows = annotate_oag_risk_certificate_rows([*rows, *icar_rows], config=config, base_k=k)
    merged_rows = [
        {
            **row,
            "run_prompt": int(meta["prompt"]),
            "run_seed": int(meta["seed"]),
            "run_fold": int(meta["fold"]),
        }
        for row in merged_rows
    ]
    selected, selected_parent, selected_reason = choose_oag_risk_controlled_candidate(merged_rows, config=config, base_k=k)
    main_track_selected, main_track_parent, main_track_reason = choose_main_track_candidate(
        merged_rows,
        config=config,
        base_k=k,
    )
    audit_metrics: Dict[str, Any] = {}
    audit_usage: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "representation_tokens": 0}
    audit_prediction_rows: List[Dict[str, Any]] = []
    main_track_audit_metrics: Dict[str, Any] = {}
    main_track_audit_prediction_rows: List[Dict[str, Any]] = []
    round0_audit_metrics: Dict[str, Any] = {}
    parent_audit_metrics: Dict[str, Any] = {}
    baseline_audit_prediction_rows: List[Dict[str, Any]] = []
    if score_mode == "real" and audit_ratio > 0.0 and val_audit:
        if backend is None:
            raise ValueError("score_mode='real' requires an initialized LocalLlamaBackend.")
        audit_cache: Dict[str, Tuple[Dict[str, Any], Dict[str, int], List[Dict[str, Any]]]] = {}

        def audit_candidate(candidate: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int], List[Dict[str, Any]]]:
            candidate_id = str(candidate.get("candidate_id", ""))
            if candidate_id not in audit_cache:
                audit_cache[candidate_id] = score_selected_audit(
                    selected=candidate,
                    config=config,
                    backend=backend,
                    train=train,
                    val_audit=val_audit,
                    prompt=int(meta["prompt"]),
                    seed=int(meta["seed"]),
                )
            return audit_cache[candidate_id]

        audit_metrics, audit_usage, audit_prediction_rows = audit_candidate(selected)
        if main_track_selected:
            main_track_audit_metrics, _, main_track_audit_prediction_rows = audit_candidate(main_track_selected)
        if selected0:
            round0_audit_metrics, _, round0_audit_rows = audit_candidate(selected0)
            if str(selected0.get("candidate_id", "")) != str(selected.get("candidate_id", "")):
                baseline_audit_prediction_rows.extend(round0_audit_rows)
        if parent and str(parent.get("candidate_id", "")) != str(selected0.get("candidate_id", "")):
            parent_audit_metrics, _, parent_audit_rows = audit_candidate(parent)
            if str(parent.get("candidate_id", "")) != str(selected.get("candidate_id", "")):
                baseline_audit_prediction_rows.extend(parent_audit_rows)
        elif parent:
            parent_audit_metrics = dict(round0_audit_metrics)
        for rows_for_baseline, candidate in [
            (main_track_audit_prediction_rows, main_track_selected),
        ]:
            cid = str(candidate.get("candidate_id", "")) if candidate else ""
            if cid and cid != str(selected.get("candidate_id", "")) and rows_for_baseline:
                baseline_audit_prediction_rows.extend(rows_for_baseline)
    test_metrics_by_candidate: Dict[str, Any] = {}
    if score_test and score_mode == "real" and backend is not None and test:
        smin_t = int(config["data"]["score_min"])
        smax_t = int(config["data"]["score_max"])
        instr_t = instruction_from_config(config)
        seen_t: set = set()
        test_pool: List[Tuple[str, Dict[str, Any]]] = []
        if selected0:
            test_pool.append(("round0", selected0))
        if parent:
            test_pool.append(("parent", parent))
        for r in icar_rows:
            test_pool.append(("icar", r))
        print(
            f"[ICAR test] P{meta['prompt']} seed{meta['seed']} scoring "
            f"{len(test_pool)} candidates on {len(test)} TEST essays ...",
            flush=True,
        )
        for tag, cand in test_pool:
            cid = str(cand.get("candidate_id", ""))
            if not cid or cid in seen_t:
                continue
            seen_t.add(cid)
            try:
                anchors_t = anchor_records_from_candidate(
                    cand, train=train, prompt=int(meta["prompt"]), reason=f"test:{cid}"
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[ICAR test] skip {cid}: {exc}", flush=True)
                continue
            test_rows, _ = score_items(backend, test, instr_t, anchors_t, smin_t, smax_t)
            mt = metrics_from_scored_rows(test_rows, smin_t, smax_t)
            test_metrics_by_candidate[cid] = {
                "tag": tag,
                "k": len(anchors_t),
                "n_synthetic": sum(1 for a in anchors_t if int(a.essay_id) >= 900000),
                "test_qwk": float(mt.get("qwk", 0.0) or 0.0),
                "test_mae": float(mt.get("mae", 0.0) or 0.0),
                "test_high_recall": float(mt.get("high_recall", 0.0) or 0.0),
            }
            print(
                f"[ICAR test] {cid} k={len(anchors_t)} "
                f"n_syn={test_metrics_by_candidate[cid]['n_synthetic']} "
                f"test_qwk={test_metrics_by_candidate[cid]['test_qwk']:.4f} "
                f"hi_recall={test_metrics_by_candidate[cid]['test_high_recall']:.4f}",
                flush=True,
            )

    agentic_trace_rows = build_agentic_trace_rows(
        meta=meta,
        parent=parent,
        proposals=proposals,
        merged_rows=merged_rows,
        selected=selected,
        main_track_selected=main_track_selected,
        selected_reason=selected_reason,
        main_track_reason=main_track_reason,
        audit_metrics=audit_metrics,
        main_track_audit_metrics=main_track_audit_metrics,
    )
    return {
        **meta,
        "candidate_file": str(cand_path),
        "round0_selected_candidate": selected0.get("candidate_id"),
        "round0_selected_k": int((summary.get("selected_candidate_k") if audit_ratio <= 0.0 else None) or selected0.get("k") or 0),
        "round0_selected_test_qwk": summary.get("test_qwk"),
        "audit_ratio": float(audit_ratio),
        "val_diag_n": len(val_diag),
        "val_sel_n": len(val_sel),
        "val_audit_n": len(val_audit),
        "validation_replayed_for_audit_split": bool(audit_ratio > 0.0),
        "smoke_mode": bool(smoke_mode),
        "smoke_max_items_per_split": int(smoke_max_items_per_split),
        "max_ready_proposals_per_run": int(max_ready_proposals_per_run),
        "split_meta": split_meta,
        "same_budget_parent": parent.get("candidate_id"),
        "same_budget_parent_val_sel_qwk": parent.get("val_sel_qwk"),
        "same_budget_parent_objective": parent.get("oag_rc_objective"),
        "expanded_reference_candidate": expanded_reference.get("candidate_id"),
        "failures": failures,
        "proposer": proposer,
        "proposer_n_llm_proposals": int(proposer_meta.get("n_proposals", 0)) if proposer_meta else 0,
        "proposer_target_bands": json.dumps(proposer_meta.get("diagnosis", {}).get("target_bands", []) or proposer_meta.get("targets", [])) if proposer_meta else "",
        "n_icar_proposals": len(proposals),
        "merged_candidate_count": len(merged_rows),
        "selected_candidate": selected.get("candidate_id"),
        "selected_reason": selected_reason,
        "selected_parent": selected_parent.get("candidate_id"),
        "selected_k": int(selected.get("k") or selected.get("anchor_count") or 0),
        "selected_val_sel_qwk": selected.get("val_sel_qwk"),
        "selected_objective": selected.get("oag_rc_objective"),
        "selected_is_icar": str(selected.get("candidate_id", "")).startswith("p"),
        "main_track_candidate": main_track_selected.get("candidate_id"),
        "main_track_parent": main_track_parent.get("candidate_id"),
        "main_track_reason": main_track_reason,
        "main_track_k": candidate_k(main_track_selected, default=k) if main_track_selected else 0,
        "main_track_val_sel_qwk": main_track_selected.get("val_sel_qwk"),
        "main_track_objective": main_track_selected.get("oag_rc_objective"),
        "main_track_is_icar": str(main_track_selected.get("candidate_id", "")).startswith("p") if main_track_selected else False,
        "selected_audit_metrics": audit_metrics,
        "selected_audit_usage": audit_usage,
        "main_track_audit_metrics": main_track_audit_metrics,
        "round0_audit_metrics": round0_audit_metrics,
        "same_budget_parent_audit_metrics": parent_audit_metrics,
        "audit_prediction_rows": audit_prediction_rows,
        "main_track_audit_prediction_rows": main_track_audit_prediction_rows,
        "baseline_audit_prediction_rows": baseline_audit_prediction_rows,
        "candidate_rows": merged_rows,
        "test_metrics_by_candidate": test_metrics_by_candidate,
        "icar_rows": icar_rows,
        "ready_proposals": proposals,
        "agentic_trace_rows": agentic_trace_rows,
    }


def real_dry_check(
    *,
    cand_files: Sequence[Path],
    existing_ids: Dict[int, set[int]],
    output_root: Path,
    k: int,
    max_per_failure: int,
    audit_ratio: float,
    smoke_max_items_per_split: int = 0,
    max_ready_proposals_per_run: int = 0,
    force_4bit: bool = False,
    model_dtype: Optional[str] = None,
    scoring_batch_size: Optional[int] = None,
) -> Path:
    """Check real-scoring inputs without loading the LLM."""

    dry_rows = []
    for cand_path in cand_files:
        meta = parse_run_meta(cand_path)
        if not meta:
            raise ValueError(f"Cannot parse metadata from {cand_path}")
        config = load_round0_config(cand_path)
        pace_cfg = config.setdefault("pace", {})
        if force_4bit:
            pace_cfg["load_in_4bit"] = True
        if model_dtype:
            pace_cfg["dtype"] = model_dtype
        pace_cfg.setdefault("scoring_return_hidden", False)
        if scoring_batch_size is not None:
            pace_cfg["scoring_batch_size"] = int(scoring_batch_size)
        else:
            pace_cfg.setdefault("scoring_batch_size", 4)
        rows = read_jsonl(cand_path)
        summary = read_json(cand_path.parent / "run_summary.json")
        train, val, test = load_asap_split(config, fold=int(meta["fold"]))
        score_min = int(config["data"]["score_min"])
        score_max = int(config["data"]["score_max"])
        val_diag, val_sel, val_audit, val_meta = split_validation_for_icar(
            val,
            score_min,
            score_max,
            audit_ratio=float(audit_ratio),
        )
        if int(smoke_max_items_per_split) > 0:
            val_diag = limit_split_for_smoke(val_diag, int(smoke_max_items_per_split))
            val_sel = limit_split_for_smoke(val_sel, int(smoke_max_items_per_split))
            val_audit = limit_split_for_smoke(val_audit, int(smoke_max_items_per_split))
        if audit_ratio > 0.0:
            rows = replay_round0_rows_for_audit_split(
                rows,
                cand_path=cand_path,
                config=config,
                val_diag=val_diag,
                val_sel=val_sel,
                seed=int(meta["seed"]),
            )
            rows = annotate_oag_risk_certificate_rows(rows, config=config, base_k=k)
            summary_for_selection: Dict[str, Any] = {}
        else:
            summary_for_selection = summary
        parent = same_budget_parent(rows, summary_for_selection, k=k)
        train_ids = {int(x["essay_id"]) for x in train}
        parent_ids = [int(x) for x in parse_jsonish_list(parent.get("anchor_ids"))]
        missing_parent_ids = [x for x in parent_ids if x not in train_ids]
        failures = failure_profile(parent, int(meta["prompt"]))
        expanded_reference = best_expanded_reference(rows, k=k)
        proposals_raw = repair_proposals(
            train,
            parent,
            int(meta["prompt"]),
            failures,
            k=k,
            max_per_failure=max_per_failure,
            reference_row=expanded_reference,
        )
        ready = 0
        rejected = 0
        reject_reasons: Dict[str, int] = {}
        for prop in proposals_raw:
            checks = validate_proposal(
                prop,
                prompt=int(meta["prompt"]),
                train_ids=train_ids,
                existing_ids=existing_ids.get(int(meta["prompt"]), set()),
                k=k,
            )
            if checks["all_ok"]:
                ready += 1
            else:
                rejected += 1
                for key, value in checks.items():
                    if key != "all_ok" and key.endswith("_ok") and not bool(value):
                        reject_reasons[key] = reject_reasons.get(key, 0) + 1
        ready_scored = ready if int(max_ready_proposals_per_run) <= 0 else min(ready, int(max_ready_proposals_per_run))
        dry_rows.append(
            {
                "prompt": int(meta["prompt"]),
                "fold": int(meta["fold"]),
                "seed": int(meta["seed"]),
                "candidate_file": str(cand_path),
                "model_path": pace_cfg.get("model_path", config.get("model", {}).get("name", "")),
                "dtype": pace_cfg.get("dtype", "bfloat16"),
                "load_in_4bit": bool(pace_cfg.get("load_in_4bit", False)),
                "scoring_return_hidden": bool(pace_cfg.get("scoring_return_hidden", False)),
                "scoring_batch_size": int(pace_cfg.get("scoring_batch_size", 1) or 1),
                "smoke_mode": bool(int(smoke_max_items_per_split) > 0 or int(max_ready_proposals_per_run) > 0),
                "smoke_max_items_per_split": int(smoke_max_items_per_split),
                "max_ready_proposals_per_run": int(max_ready_proposals_per_run),
                "train_n": len(train),
                "val_n": len(val),
                "val_sel_full_n": int(val_meta.get("val_sel_full_n", len(val_sel))),
                "val_diag_n": len(val_diag),
                "val_sel_n": len(val_sel),
                "val_audit_n": len(val_audit),
                "test_n": len(test),
                "val_diag_ids_hash": val_meta.get("val_diag_ids_hash"),
                "val_sel_ids_hash": val_meta.get("val_sel_ids_hash"),
                "val_audit_ids_hash": val_meta.get("val_audit_ids_hash"),
                "audit_ratio": float(audit_ratio),
                "audit_split_policy": val_meta.get("audit_split_policy"),
                "same_budget_parent": parent.get("candidate_id"),
                "expanded_reference_candidate": expanded_reference.get("candidate_id"),
                "parent_anchor_count": len(parent_ids),
                "missing_parent_anchor_ids": json.dumps(missing_parent_ids),
                "failures": ";".join(failures),
                "raw_proposals": len(proposals_raw),
                "ready_proposals": ready,
                "ready_proposals_to_score": ready_scored,
                "rejected_proposals": rejected,
                "reject_reasons": json.dumps(reject_reasons, sort_keys=True),
                "estimated_candidate_scoring_calls": ready_scored * (len(val_diag) + len(val_sel)),
                "estimated_selected_audit_calls": len(val_audit),
                "estimated_main_track_audit_calls": len(val_audit),
                "estimated_baseline_audit_calls": len(val_audit) * 2,
                "estimated_scoring_calls": ready_scored * (len(val_diag) + len(val_sel)) + len(val_audit) * 4,
            }
        )
    out_dir = output_root / time.strftime("%Y%m%d_%H%M%S_real_dry_check")
    out_dir.mkdir(parents=True, exist_ok=True)
    dry_df = pd.DataFrame(dry_rows)
    dry_df.to_csv(out_dir / "real_dry_check.csv", index=False)
    (out_dir / "real_dry_check.json").write_text(
        json.dumps(dry_rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    report = [
        "# ICAR Real-Scoring Dry Check",
        "",
        "This check does not load the LLM. It verifies split sizes, parent anchor availability, repair proposal readiness, audit isolation, and estimated scoring calls.",
        "",
        f"- runs: {len(dry_rows)}",
        f"- ready proposals: {int(dry_df['ready_proposals'].sum()) if len(dry_df) else 0}",
        f"- estimated scoring calls: {int(dry_df['estimated_scoring_calls'].sum()) if len(dry_df) else 0}",
        "- audit scoring estimate includes selected, main-track, replayed Round-0, and same-budget parent audit passes.",
        "",
        dataframe_report_table(
            dry_df[
            [
                "prompt",
                "seed",
                "val_diag_n",
                "val_sel_n",
                "val_audit_n",
                "failures",
                "ready_proposals",
                "ready_proposals_to_score",
                "rejected_proposals",
                "estimated_scoring_calls",
            ]
            ]
        ),
    ]
    (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[ICAR real dry-check] output={out_dir}")
    print(
        dry_df[
            [
                "prompt",
                "seed",
                "val_diag_n",
                "val_sel_n",
                "val_audit_n",
                "failures",
                "ready_proposals",
                "ready_proposals_to_score",
                "rejected_proposals",
                "estimated_scoring_calls",
            ]
        ].to_string(index=False)
    )
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--prompts", nargs="+", type=int, default=[1, 2, 7])
    parser.add_argument("--seeds", nargs="+", type=int, default=[101])
    parser.add_argument("--k", type=int, default=9)
    parser.add_argument("--max-per-failure", type=int, default=5)
    parser.add_argument(
        "--proposer",
        choices=["template", "llm", "both", "generative"],
        default="template",
        help="template=Rung-2 threshold/template repair; llm=Rung-3 LLM diagnoser+planner; both=template+llm union; generative=Certified Generative Agentic Assessment (generate boundary/prototype anchors, certificate-gated). llm/both/generative require --score-mode real.",
    )
    parser.add_argument(
        "--max-ready-proposals-per-run",
        type=int,
        default=0,
        help="Smoke-only cap on structurally valid ICAR proposals scored per run. 0 means no cap.",
    )
    parser.add_argument(
        "--smoke-max-items-per-split",
        type=int,
        default=0,
        help="Smoke-only cap on V_diag, V_sel_decision, and V_audit items scored per run. 0 means full split.",
    )
    parser.add_argument(
        "--audit-ratio",
        type=float,
        default=0.0,
        help="Hold out this fraction of V_sel as monitor-only V_audit. Use 0.2 for audit-clean pilot planning.",
    )
    parser.add_argument(
        "--score-mode",
        choices=["fake", "real"],
        default="fake",
        help="fake validates control flow locally; real scores ICAR proposals on V_diag/V_sel with the local LLM.",
    )
    parser.add_argument("--fake-scoring", action="store_true", help="Deprecated alias for --score-mode fake.")
    parser.add_argument("--real-dry-check", action="store_true", help="Check real-scoring inputs without loading the LLM.")
    parser.add_argument("--force-4bit", action="store_true", help="Override loaded configs to use 4-bit model loading for local smoke tests.")
    parser.add_argument("--model-dtype", choices=["float16", "bfloat16", "float32"], default=None, help="Override loaded config dtype.")
    parser.add_argument("--scoring-batch-size", type=int, default=None, help="Override ICAR real-scoring batch size. Formal bfloat16 runs usually use 4 or 8.")
    parser.add_argument("--fail-on-no-icar", action="store_true")
    parser.add_argument("--score-test", action="store_true", help="Also score round0 + all generative variants on the held-out TEST set (high-power confirmation).")
    args = parser.parse_args()
    if args.fake_scoring:
        args.score_mode = "fake"
    if args.audit_ratio < 0.0 or args.audit_ratio >= 0.5:
        raise SystemExit("--audit-ratio must be in [0.0, 0.5).")
    if args.smoke_max_items_per_split < 0 or args.max_ready_proposals_per_run < 0:
        raise SystemExit("Smoke caps must be non-negative.")
    if args.real_dry_check and args.proposer != "template":
        raise SystemExit("--real-dry-check does not load the LLM; --proposer llm/both/generative needs --score-mode real.")
    if args.proposer in ("llm", "both", "generative") and args.score_mode != "real":
        raise SystemExit("--proposer llm/both/generative requires the LLM backend; pass --score-mode real.")

    cand_files = candidate_files_for(args.log_root, args.prompts, args.seeds)
    if not cand_files:
        raise SystemExit("No matching APRC-OAG candidate files found")
    existing_ids = existing_prompt_anchor_ids(args.log_root.rglob("oag_rc_candidates.jsonl"))
    if args.real_dry_check:
        real_dry_check(
            cand_files=cand_files,
            existing_ids=existing_ids,
            output_root=args.output_root,
            k=args.k,
            max_per_failure=args.max_per_failure,
            audit_ratio=args.audit_ratio,
            smoke_max_items_per_split=args.smoke_max_items_per_split,
            max_ready_proposals_per_run=args.max_ready_proposals_per_run,
            force_4bit=args.force_4bit,
            model_dtype=args.model_dtype,
            scoring_batch_size=args.scoring_batch_size,
        )
        return 0
    backend = None
    if args.score_mode == "real":
        from baselines.common import BaselineExpManager
        from pace.llm_backend import LocalLlamaBackend
        import wise_aes

        first_config = load_round0_config(cand_files[0])
        pace_cfg = first_config.setdefault("pace", {})
        if args.force_4bit:
            pace_cfg["load_in_4bit"] = True
        if args.model_dtype:
            pace_cfg["dtype"] = args.model_dtype
        pace_cfg.setdefault("scoring_return_hidden", False)
        if args.scoring_batch_size is not None:
            pace_cfg["scoring_batch_size"] = int(args.scoring_batch_size)
        else:
            pace_cfg.setdefault("scoring_batch_size", 4)
        wise_aes.EXP_MANAGER = BaselineExpManager(first_config)
        backend = LocalLlamaBackend(
            config=first_config,
            model_path=pace_cfg.get("model_path", "models/Meta-Llama-3.1-8B-Instruct"),
            dtype=pace_cfg.get("dtype", "bfloat16"),
            load_in_4bit=bool(pace_cfg.get("load_in_4bit", False)),
        )
        wise_aes.LOCAL_BACKEND = backend
    out_dir = args.output_root / time.strftime("%Y%m%d_%H%M%S")
    runs = []
    for index, path in enumerate(cand_files, start=1):
        print(f"[ICAR pilot] run {index}/{len(cand_files)} candidate_file={path}", flush=True)
        run = prepare_run(
            path,
            existing_ids,
            k=args.k,
            max_per_failure=args.max_per_failure,
            score_mode=args.score_mode,
            audit_ratio=args.audit_ratio,
            smoke_max_items_per_split=args.smoke_max_items_per_split,
            max_ready_proposals_per_run=args.max_ready_proposals_per_run,
            proposer=args.proposer,
            score_test=args.score_test,
            backend=backend,
        )
        runs.append(run)
        summary_df = write_pilot_outputs(
            out_dir=out_dir,
            runs=runs,
            score_mode=args.score_mode,
            audit_ratio=args.audit_ratio,
            smoke_max_items_per_split=args.smoke_max_items_per_split,
            max_ready_proposals_per_run=args.max_ready_proposals_per_run,
            partial=index < len(cand_files),
        )
        print(f"[ICAR pilot] checkpoint={out_dir} completed_runs={len(runs)}/{len(cand_files)}", flush=True)
    summary_df = write_pilot_outputs(
        out_dir=out_dir,
        runs=runs,
        score_mode=args.score_mode,
        audit_ratio=args.audit_ratio,
        smoke_max_items_per_split=args.smoke_max_items_per_split,
        max_ready_proposals_per_run=args.max_ready_proposals_per_run,
        partial=False,
    )
    print(f"[ICAR pilot] output={out_dir}")
    print(summary_df.to_string(index=False))
    if args.fail_on_no_icar and not bool(summary_df["selected_is_icar"].any()):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
