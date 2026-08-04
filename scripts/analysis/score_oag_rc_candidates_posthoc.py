#!/usr/bin/env python
"""Posthoc score selected OAG-RC candidate anchor banks on test.

This script is diagnostic only. It reuses completed ``oag_rc_candidates.jsonl``
and per-candidate ``anchor_metrics.json`` artifacts, scores each requested
candidate on the original test split, and writes a comparison table. It does not
modify the completed OAG-RC run, selected protocol, or risk certificate.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pace.llm_backend import LocalLlamaBackend
from scripts.analysis.summarize_oag_rc_gates import load_json, read_csv_rows, safe_float, write_csv
from scripts.run_anchor_budget_experiment import (
    AnchorRecord,
    instruction_from_config,
    load_asap_split,
    load_config,
    metrics_from_scored_rows,
    score_items,
    write_json,
)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _candidate_rows(rc_run_dir: Path, requested: Optional[Sequence[str]]) -> List[Dict[str, Any]]:
    rows = _read_jsonl(rc_run_dir / "oag_rc_candidates.jsonl")
    if requested:
        keep = {str(item) for item in requested}
        rows = [row for row in rows if str(row.get("candidate_id")) in keep]
    return rows


def _anchor_records(candidate_dir: Path) -> List[AnchorRecord]:
    metrics = load_json(candidate_dir / "anchor_metrics.json")
    records = []
    for item in metrics.get("selected_anchors") or []:
        records.append(
            AnchorRecord(
                essay_id=int(item["essay_id"]),
                gold_score=int(item["gold_score"]),
                prompt_id=int(item.get("prompt_id", 0) or 0),
                token_length=int(item.get("token_length", 1) or 1),
                source_split=str(item.get("source_split", "train")),
                selection_score=float(item.get("selection_score", 0.0) or 0.0),
                selection_reason=str(item.get("selection_reason", "")),
                essay_text=str(item.get("essay_text", "")),
                graph_role=item.get("graph_role"),
                graph_target_score=item.get("graph_target_score"),
                graph_edge_id=item.get("graph_edge_id"),
                graph_unreliability_score=item.get("graph_unreliability_score"),
            )
        )
    return records


def _candidate_instruction(base_instruction: str, row: Dict[str, Any], candidate_dir: Path) -> str:
    # Use the exact instruction emitted by the completed candidate run whenever
    # available. This keeps posthoc replay faithful to the original protocol:
    # anchor-only OAG candidates use the base instruction, while compiled
    # instruction candidates persist their compiled prompt in this file.
    emitted = candidate_dir / "candidate_instruction.txt"
    if emitted.exists():
        return emitted.read_text(encoding="utf-8")
    return base_instruction


def _selected_candidate_id(rc_run_dir: Path) -> str:
    summary = load_json(rc_run_dir / "run_summary.json")
    selected = load_json(rc_run_dir / "oag_rc_selected_protocol.json")
    return str(summary.get("oag_rc_selected_candidate_id") or selected.get("candidate_id") or "")


def _split_hash_fields(rc_run_dir: Path) -> Dict[str, str]:
    selected = load_json(rc_run_dir / "oag_rc_selected_protocol.json")
    hashes = selected.get("split_hashes") or {}
    train_hash = str(hashes.get("train_ids_hash", ""))
    val_hash = str(hashes.get("val_ids_hash", ""))
    test_hash = str(hashes.get("test_ids_hash", ""))
    return {
        "split": "|".join([train_hash, val_hash, test_hash]),
        "train_ids_hash": train_hash,
        "val_ids_hash": val_hash,
        "test_ids_hash": test_hash,
        "anchor_pool_ids_hash": str(hashes.get("anchor_pool_ids_hash", "")),
    }


def append_selected_summary_if_missing(rows: List[Dict[str, Any]], rc_run_dir: Path) -> List[Dict[str, Any]]:
    selected_id = _selected_candidate_id(rc_run_dir)
    run_summary = load_json(rc_run_dir / "run_summary.json")
    selection_rows = {str(row.get("candidate_id")): row for row in read_csv_rows(rc_run_dir / "oag_rc_selection.csv")}
    split_fields = _split_hash_fields(rc_run_dir)
    out_rows = list(rows)
    if selected_id:
        for row in out_rows:
            if str(row.get("candidate_id")) == selected_id:
                row["selected_by_rc"] = True
                row.update({key: row.get(key, value) for key, value in split_fields.items()})
                return out_rows
    if selected_id and selected_id not in {str(row.get("candidate_id")) for row in out_rows}:
        selected = selection_rows.get(selected_id, {})
        out_rows.append(
            {
                **split_fields,
                "candidate_id": selected_id,
                "candidate_family": selected.get("candidate_family", ""),
                "anchor_method": selected.get("anchor_method", ""),
                "selected_by_rc": True,
                "risk_pass": selected.get("oag_rc_risk_certificate_pass", ""),
                "risk_reject_reasons": selected.get("oag_rc_risk_reject_reasons", ""),
                "val_sel_qwk": selected.get("val_sel_qwk", ""),
                "val_diag_qwk": selected.get("val_diag_qwk", ""),
                "oag_rc_objective": selected.get("oag_rc_objective", ""),
                "test_qwk": run_summary.get("test_qwk", ""),
                "test_mae": run_summary.get("mae", ""),
                "test_high_recall": run_summary.get("high_recall", ""),
                "test_max_recall": run_summary.get("max_recall", ""),
                "test_SCI": run_summary.get("SCI", ""),
                "test_range_coverage": run_summary.get("range_coverage", ""),
                "test_score_TV": run_summary.get("score_TV", ""),
                "prompt_tokens": "",
                "completion_tokens": "",
                "anchor_ids": selected.get("anchor_ids", ""),
                "anchor_scores": selected.get("anchor_scores", ""),
                "candidate_dir": str(rc_run_dir),
                "notes": "RC selected row loaded from completed run_summary; not rescored in this posthoc call.",
            }
        )
    return out_rows


def score_candidates(
    *,
    rc_run_dir: Path,
    fold: int,
    candidates: Optional[Sequence[str]] = None,
    fake_scoring: bool = False,
) -> List[Dict[str, Any]]:
    config = load_config(rc_run_dir / "config.yaml")
    if fake_scoring:
        config["fake_scoring"] = True
    score_min = int(config["data"]["score_min"])
    score_max = int(config["data"]["score_max"])
    _train, _val, test = load_asap_split(config, fold)
    instruction = instruction_from_config(config)
    backend = None
    if not fake_scoring:
        backend = LocalLlamaBackend(
            config=config,
            model_path=config.get("pace", {}).get("model_path", config.get("model", {}).get("name")),
            dtype=config.get("pace", {}).get("dtype", "bfloat16"),
            load_in_4bit=bool(config.get("pace", {}).get("load_in_4bit", False)),
        )

    selection_rows = {str(row.get("candidate_id")): row for row in read_csv_rows(rc_run_dir / "oag_rc_selection.csv")}
    selected_id = _selected_candidate_id(rc_run_dir)
    split_fields = _split_hash_fields(rc_run_dir)
    out_rows: List[Dict[str, Any]] = []
    for row in _candidate_rows(rc_run_dir, candidates):
        candidate_id = str(row.get("candidate_id"))
        candidate_dir = Path(str(row.get("candidate_dir") or rc_run_dir / "candidates" / candidate_id))
        if not candidate_dir.is_absolute():
            candidate_dir = REPO_ROOT / candidate_dir
        anchors = _anchor_records(candidate_dir)
        candidate_instruction = _candidate_instruction(instruction, row, candidate_dir)
        scored_rows, usage = score_items(backend, test, candidate_instruction, anchors, score_min, score_max)
        metrics = metrics_from_scored_rows(scored_rows, score_min, score_max)
        selection = selection_rows.get(candidate_id, {})
        out_rows.append(
            {
                **split_fields,
                "candidate_id": candidate_id,
                "candidate_family": row.get("candidate_family"),
                "anchor_method": row.get("anchor_method"),
                "selected_by_rc": candidate_id == selected_id,
                "risk_pass": selection.get("oag_rc_risk_certificate_pass", row.get("oag_rc_risk_certificate_pass")),
                "risk_reject_reasons": selection.get("oag_rc_risk_reject_reasons", row.get("oag_rc_risk_reject_reasons")),
                "val_sel_qwk": selection.get("val_sel_qwk", row.get("val_sel_qwk")),
                "val_diag_qwk": selection.get("val_diag_qwk", row.get("val_diag_qwk")),
                "oag_rc_objective": selection.get("oag_rc_objective", row.get("oag_rc_objective")),
                "test_qwk": metrics.get("qwk"),
                "test_mae": metrics.get("mae"),
                "test_high_recall": metrics.get("high_recall"),
                "test_max_recall": metrics.get("max_recall"),
                "test_SCI": metrics.get("score_compression_index"),
                "test_range_coverage": metrics.get("range_coverage"),
                "test_score_TV": metrics.get("score_tv"),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "anchor_ids": row.get("anchor_ids"),
                "anchor_scores": row.get("anchor_scores"),
                "candidate_dir": str(candidate_dir),
            }
        )
    return append_selected_summary_if_missing(out_rows, rc_run_dir)


def write_report(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    selected = next((row for row in rows if str(row.get("selected_by_rc")) == "True"), {})
    best = max(rows, key=lambda row: safe_float(row.get("test_qwk"))) if rows else {}
    delta = safe_float(best.get("test_qwk")) - safe_float(selected.get("test_qwk"))
    if not rows:
        decision = "NO_ROWS"
    elif str(best.get("candidate_id")) == str(selected.get("candidate_id")):
        decision = "RC_SELECTED_TEST_BEST_AMONG_SCORED"
    elif delta > 0.03:
        decision = "RC_SELECTION_MISSED_STRONGER_TEST_CANDIDATE"
    else:
        decision = "RC_SELECTION_NEAR_TEST_TIE"
    lines = [
        "# OAG-RC Candidate Posthoc Test Attribution\n\n",
        "## Decision\n",
        f"- {decision}\n",
        f"- scored candidates: {len(rows)}\n",
        f"- RC selected: {selected.get('candidate_id', '')}\n",
        f"- best posthoc test candidate: {best.get('candidate_id', '')}\n",
        f"- best minus selected test QWK: {delta:.4f}\n\n",
        "This is post-selection analysis only. It must not be used to alter the completed run's selected protocol.\n\n",
        "## Table\n",
        "| candidate | family | RC selected | risk pass | V_sel QWK | test QWK | MAE | high recall | SCI | range | TV |\n",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for row in sorted(rows, key=lambda item: safe_float(item.get("test_qwk")), reverse=True):
        lines.append(
            "| {candidate} | {family} | {selected} | {risk} | {val:.4f} | {test:.4f} | {mae:.4f} | {high:.4f} | {sci:.4f} | {range_cov:.4f} | {tv:.4f} |\n".format(
                candidate=row.get("candidate_id", ""),
                family=row.get("candidate_family", ""),
                selected=row.get("selected_by_rc", ""),
                risk=row.get("risk_pass", ""),
                val=safe_float(row.get("val_sel_qwk")),
                test=safe_float(row.get("test_qwk")),
                mae=safe_float(row.get("test_mae")),
                high=safe_float(row.get("test_high_recall")),
                sci=safe_float(row.get("test_SCI")),
                range_cov=safe_float(row.get("test_range_coverage")),
                tv=safe_float(row.get("test_score_TV")),
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rc-run-dir", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--candidates", nargs="*", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--fake-scoring", action="store_true")
    parser.add_argument(
        "--reuse-existing-csv",
        action="store_true",
        help="Regenerate JSON/Markdown from an existing output CSV without rescoring candidates.",
    )
    args = parser.parse_args(argv)
    rc_run_dir = Path(args.rc_run_dir)
    output_dir = Path(args.output_dir) if args.output_dir else rc_run_dir / "posthoc_candidate_test"
    csv_path = output_dir / "oag_rc_candidate_posthoc_test.csv"
    if args.reuse_existing_csv:
        rows = append_selected_summary_if_missing(read_csv_rows(csv_path), rc_run_dir)
    else:
        rows = score_candidates(
            rc_run_dir=rc_run_dir,
            fold=int(args.fold),
            candidates=args.candidates,
            fake_scoring=bool(args.fake_scoring),
        )
    write_csv(output_dir / "oag_rc_candidate_posthoc_test.csv", rows)
    write_json(output_dir / "oag_rc_candidate_posthoc_test.json", {"rows": rows})
    write_report(output_dir / "oag_rc_candidate_posthoc_test.md", rows)
    print(json.dumps({"output_dir": str(output_dir), "n_rows": len(rows)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
