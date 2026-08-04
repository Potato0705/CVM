from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import yaml
from sklearn.metrics import cohen_kappa_score, mean_absolute_error


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return float(default)
        out = float(value)
        return out if math.isfinite(out) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return int(default)
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _qwk(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if not y_true:
        return 0.0
    try:
        value = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    except Exception:
        return 0.0
    return value if math.isfinite(value) else 0.0


def _distribution(values: Sequence[int], score_min: int, score_max: int) -> Dict[int, int]:
    counts = {score: 0 for score in range(score_min, score_max + 1)}
    for value in values:
        ivalue = int(value)
        if ivalue in counts:
            counts[ivalue] += 1
    return counts


def _tv(y_true: Sequence[int], y_pred: Sequence[int], score_min: int, score_max: int) -> float:
    gold = _distribution(y_true, score_min, score_max)
    pred = _distribution(y_pred, score_min, score_max)
    n_gold = max(1, sum(gold.values()))
    n_pred = max(1, sum(pred.values()))
    return 0.5 * sum(abs(gold[s] / n_gold - pred[s] / n_pred) for s in gold)


def _high_threshold(score_min: int, score_max: int) -> int:
    # This mirrors the project convention closely enough for analysis while
    # remaining self-contained: high band begins near the top quartile.
    span = max(1, score_max - score_min)
    return int(math.ceil(score_min + 0.75 * span))


def _metrics(y_true: Sequence[int], y_pred: Sequence[int], score_min: int, score_max: int) -> Dict[str, float]:
    y_true = [int(x) for x in y_true]
    y_pred = [int(x) for x in y_pred]
    high = _high_threshold(score_min, score_max)
    high_idx = [i for i, y in enumerate(y_true) if y >= high]
    max_idx = [i for i, y in enumerate(y_true) if y == score_max]
    high_recall = (
        sum(1 for i in high_idx if y_pred[i] >= high) / len(high_idx)
        if high_idx
        else 1.0
    )
    max_recall = (
        sum(1 for i in max_idx if y_pred[i] == score_max) / len(max_idx)
        if max_idx
        else 1.0
    )
    gold_std = float(np.std(y_true)) if y_true else 0.0
    pred_std = float(np.std(y_pred)) if y_pred else 0.0
    return {
        "qwk": _qwk(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)) if y_true else 0.0,
        "high_recall": float(high_recall),
        "max_recall": float(max_recall),
        "sci": float(pred_std / gold_std) if gold_std > 0 else 0.0,
        "range_coverage": float(len(set(y_pred)) / max(1, score_max - score_min + 1)),
        "score_tv": float(_tv(y_true, y_pred, score_min, score_max)),
    }


def _candidate_budget(candidate_id: str, row: Dict[str, Any]) -> int:
    match = re.search(r"_k(\d+)$", str(candidate_id))
    if match:
        return int(match.group(1))
    return _safe_int(row.get("k") or row.get("anchor_count"), 0)


def _candidate_family_group(candidate_id: str, family: str) -> str:
    cid = str(candidate_id)
    if cid.startswith("scale_ladder"):
        return "scale_ladder"
    if cid.startswith("retrieval"):
        return "retrieval"
    if cid.startswith("oag_retrieval_grounded"):
        return "oag_retrieval_grounded"
    if cid.startswith("oag_weighted_local"):
        return "oag_weighted_local"
    if cid.startswith("static"):
        return "static"
    return str(family or "other")


def _build_prediction_index(rows: Iterable[Dict[str, str]], split: str) -> Dict[str, List[Dict[str, int]]]:
    grouped: Dict[str, List[Dict[str, int]]] = defaultdict(list)
    for row in rows:
        if str(row.get("split")) != split:
            continue
        grouped[str(row.get("candidate_id"))].append(
            {
                "essay_id": _safe_int(row.get("essay_id")),
                "gold_score": _safe_int(row.get("gold_score")),
                "pred_score": _safe_int(row.get("pred_score")),
            }
        )
    for cid in grouped:
        grouped[cid].sort(key=lambda item: item["essay_id"])
    return grouped


def _paired_bootstrap_deltas(
    parent_rows: List[Dict[str, int]],
    child_rows: List[Dict[str, int]],
    *,
    score_min: int,
    score_max: int,
    n_bootstrap: int,
    seed: int,
) -> Dict[str, Any]:
    parent_by_id = {row["essay_id"]: row for row in parent_rows}
    child_by_id = {row["essay_id"]: row for row in child_rows}
    ids = sorted(set(parent_by_id) & set(child_by_id))
    if not ids:
        return {"n": 0}
    rng = random.Random(seed)
    deltas: Dict[str, List[float]] = defaultdict(list)
    for _ in range(n_bootstrap):
        sample = [ids[rng.randrange(len(ids))] for _ in ids]
        y = [parent_by_id[i]["gold_score"] for i in sample]
        p_parent = [parent_by_id[i]["pred_score"] for i in sample]
        p_child = [child_by_id[i]["pred_score"] for i in sample]
        m_parent = _metrics(y, p_parent, score_min, score_max)
        m_child = _metrics(y, p_child, score_min, score_max)
        for key in ["qwk", "high_recall", "max_recall", "range_coverage"]:
            deltas[f"delta_{key}"].append(m_child[key] - m_parent[key])
        for key in ["mae", "score_tv"]:
            deltas[f"delta_{key}"].append(m_parent[key] - m_child[key])
        deltas["delta_sci_closeness"].append(abs(m_parent["sci"] - 1.0) - abs(m_child["sci"] - 1.0))
    out: Dict[str, Any] = {"n": len(ids), "n_bootstrap": int(n_bootstrap)}
    for key, values in deltas.items():
        arr = sorted(float(v) for v in values)
        out[f"{key}_mean"] = float(sum(arr) / len(arr))
        out[f"{key}_p05"] = float(arr[max(0, int(math.floor(0.05 * (len(arr) - 1))))])
        out[f"{key}_p50"] = float(arr[int(math.floor(0.50 * (len(arr) - 1)))])
    return out


def analyze(run_dir: Path, output_dir: Path, n_bootstrap: int, seed: int) -> Dict[str, Path]:
    selection_path = run_dir / "oag_rc_selection.csv"
    predictions_path = run_dir / "oag_rc_candidate_val_sel_predictions.csv"
    selected_path = run_dir / "oag_rc_selected_protocol.json"
    config_path = run_dir / "config.yaml"
    if not selection_path.exists():
        raise FileNotFoundError(selection_path)
    if not predictions_path.exists():
        raise FileNotFoundError(predictions_path)
    if not selected_path.exists():
        raise FileNotFoundError(selected_path)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    score_min = int(cfg.get("data", {}).get("score_min", 0))
    score_max = int(cfg.get("data", {}).get("score_max", 0))
    if score_max <= score_min:
        selected = json.loads(selected_path.read_text(encoding="utf-8"))
        score_values = [
            _safe_int(x)
            for row in _read_csv(predictions_path)
            for x in [row.get("gold_score")]
        ]
        score_min, score_max = min(score_values), max(score_values)
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    selected_id = str(selected.get("candidate_id", ""))
    parent_id = str(selected.get("parent_candidate_id", ""))

    selection_rows = _read_csv(selection_path)
    by_id = {str(row.get("candidate_id")): row for row in selection_rows}
    if selected_id not in by_id or parent_id not in by_id:
        raise ValueError(f"Missing selected or parent row: selected={selected_id}, parent={parent_id}")
    parent_row = by_id[parent_id]
    selected_row = by_id[selected_id]

    pred_rows = _read_csv(predictions_path)
    val_sel_predictions = _build_prediction_index(pred_rows, "val_sel")
    val_diag_predictions = _build_prediction_index(pred_rows, "val_diag")

    row_fields = [
        "candidate_id",
        "family_group",
        "candidate_family",
        "budget_k",
        "anchor_count",
        "is_parent",
        "is_selected",
        "val_sel_qwk",
        "val_diag_qwk",
        "val_sel_mae",
        "val_sel_high_recall",
        "val_sel_sci",
        "val_sel_range_coverage",
        "val_sel_score_tv",
        "objective",
        "prompt_tokens",
        "additional_prompt_tokens_vs_parent",
        "delta_val_sel_qwk_vs_parent",
        "delta_val_diag_qwk_vs_parent",
        "delta_val_sel_mae_improvement_vs_parent",
        "delta_high_recall_vs_parent",
        "delta_range_coverage_vs_parent",
        "delta_score_tv_improvement_vs_parent",
        "delta_sci_closeness_improvement_vs_parent",
        "objective_gain_per_1k_extra_prompt_tokens",
        "qwk_gain_per_1k_extra_prompt_tokens",
    ]
    parent_prompt_tokens = _safe_float(parent_row.get("prompt_tokens"), 0.0)
    parent_sci = _safe_float(parent_row.get("val_sel_sci"), 0.0)
    candidate_summary: List[Dict[str, Any]] = []
    for row in selection_rows:
        cid = str(row.get("candidate_id"))
        extra_tokens = max(0.0, _safe_float(row.get("prompt_tokens"), 0.0) - parent_prompt_tokens)
        delta_qwk = _safe_float(row.get("val_sel_qwk")) - _safe_float(parent_row.get("val_sel_qwk"))
        delta_obj = _safe_float(row.get("oag_rc_objective")) - _safe_float(parent_row.get("oag_rc_objective"))
        summary = {
            "candidate_id": cid,
            "family_group": _candidate_family_group(cid, str(row.get("candidate_family", ""))),
            "candidate_family": row.get("candidate_family", ""),
            "budget_k": _candidate_budget(cid, row),
            "anchor_count": row.get("anchor_count", ""),
            "is_parent": cid == parent_id,
            "is_selected": cid == selected_id,
            "val_sel_qwk": row.get("val_sel_qwk", ""),
            "val_diag_qwk": row.get("val_diag_qwk", ""),
            "val_sel_mae": row.get("val_sel_mae", ""),
            "val_sel_high_recall": row.get("val_sel_high_recall", ""),
            "val_sel_sci": row.get("val_sel_sci", ""),
            "val_sel_range_coverage": row.get("val_sel_range_coverage", ""),
            "val_sel_score_tv": row.get("val_sel_score_tv", ""),
            "objective": row.get("oag_rc_objective", ""),
            "prompt_tokens": row.get("prompt_tokens", ""),
            "additional_prompt_tokens_vs_parent": extra_tokens,
            "delta_val_sel_qwk_vs_parent": delta_qwk,
            "delta_val_diag_qwk_vs_parent": _safe_float(row.get("val_diag_qwk")) - _safe_float(parent_row.get("val_diag_qwk")),
            "delta_val_sel_mae_improvement_vs_parent": _safe_float(parent_row.get("val_sel_mae")) - _safe_float(row.get("val_sel_mae")),
            "delta_high_recall_vs_parent": _safe_float(row.get("val_sel_high_recall")) - _safe_float(parent_row.get("val_sel_high_recall")),
            "delta_range_coverage_vs_parent": _safe_float(row.get("val_sel_range_coverage")) - _safe_float(parent_row.get("val_sel_range_coverage")),
            "delta_score_tv_improvement_vs_parent": _safe_float(parent_row.get("val_sel_score_tv")) - _safe_float(row.get("val_sel_score_tv")),
            "delta_sci_closeness_improvement_vs_parent": abs(parent_sci - 1.0) - abs(_safe_float(row.get("val_sel_sci")) - 1.0),
            "objective_gain_per_1k_extra_prompt_tokens": "" if extra_tokens <= 0 else delta_obj / (extra_tokens / 1000.0),
            "qwk_gain_per_1k_extra_prompt_tokens": "" if extra_tokens <= 0 else delta_qwk / (extra_tokens / 1000.0),
        }
        candidate_summary.append(summary)

    bootstrap_rows: List[Dict[str, Any]] = []
    for cid, row in by_id.items():
        if cid == parent_id:
            continue
        if cid not in val_sel_predictions or parent_id not in val_sel_predictions:
            continue
        boot = _paired_bootstrap_deltas(
            val_sel_predictions[parent_id],
            val_sel_predictions[cid],
            score_min=score_min,
            score_max=score_max,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        boot.update(
            {
                "candidate_id": cid,
                "family_group": _candidate_family_group(cid, str(row.get("candidate_family", ""))),
                "budget_k": _candidate_budget(cid, row),
                "is_selected": cid == selected_id,
            }
        )
        bootstrap_rows.append(boot)

    parent_flags = {
        "score_tv_high": _safe_float(parent_row.get("val_sel_score_tv")) > 0.45,
        "high_recall_low": _safe_float(parent_row.get("val_sel_high_recall")) < 0.20,
        "sci_far_from_one": abs(_safe_float(parent_row.get("val_sel_sci")) - 1.0) > 0.10,
        "range_coverage_low": _safe_float(parent_row.get("val_sel_range_coverage")) < 0.65,
    }
    expansion_needed = any(parent_flags.values())
    selected_boot = next((row for row in bootstrap_rows if row.get("candidate_id") == selected_id), {})
    selected_summary = next(row for row in candidate_summary if row["candidate_id"] == selected_id)
    parent_summary = next(row for row in candidate_summary if row["candidate_id"] == parent_id)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = output_dir / "aprc_adaptive_budget_candidate_summary.csv"
    _write_csv(summary_csv, candidate_summary, row_fields)
    boot_csv = output_dir / "aprc_adaptive_budget_paired_bootstrap.csv"
    boot_fields = [
        "candidate_id",
        "family_group",
        "budget_k",
        "is_selected",
        "n",
        "n_bootstrap",
        "delta_qwk_mean",
        "delta_qwk_p05",
        "delta_mae_mean",
        "delta_mae_p05",
        "delta_high_recall_mean",
        "delta_high_recall_p05",
        "delta_range_coverage_mean",
        "delta_range_coverage_p05",
        "delta_score_tv_mean",
        "delta_score_tv_p05",
        "delta_sci_closeness_mean",
        "delta_sci_closeness_p05",
    ]
    _write_csv(boot_csv, bootstrap_rows, boot_fields)

    decision = "PASS"
    reasons: List[str] = []
    if not expansion_needed:
        decision = "INCONCLUSIVE"
        reasons.append("parent scale-risk detector did not trigger")
    if int(selected_summary["budget_k"]) <= int(parent_summary["budget_k"]):
        decision = "INCONCLUSIVE"
        reasons.append("selected candidate is not an expanded-budget candidate")
    if _safe_float(selected_summary["delta_val_sel_qwk_vs_parent"]) <= 0:
        decision = "FAIL"
        reasons.append("selected expanded candidate does not improve V_sel QWK")
    if _safe_float(selected_summary["delta_val_diag_qwk_vs_parent"]) <= 0:
        decision = "FAIL"
        reasons.append("selected expanded candidate does not improve V_diag QWK")
    if selected_boot and _safe_float(selected_boot.get("delta_qwk_p05")) < -0.02:
        decision = "INCONCLUSIVE" if decision == "PASS" else decision
        reasons.append("paired bootstrap lower delta QWK is below -0.02")
    if selected_boot and _safe_float(selected_boot.get("delta_mae_mean")) < 0:
        decision = "INCONCLUSIVE" if decision == "PASS" else decision
        reasons.append("paired bootstrap mean MAE does not improve")
    if not reasons:
        reasons.append("expanded budget is triggered by parent scale risk and selected candidate improves V_diag/V_sel with paired-bootstrap support")

    md = output_dir / "aprc_adaptive_budget_minimal_validation.md"
    lines = [
        "# APRC Adaptive Budget Minimal Validation",
        "",
        "This is a read-only post-run validation. It does not rescore essays, modify thresholds, or alter the selected protocol.",
        "",
        "## Run",
        f"- run_dir: `{run_dir}`",
        f"- parent: `{parent_id}`",
        f"- selected: `{selected_id}`",
        f"- score range: {score_min}-{score_max}",
        "",
        "## Expansion Need Detector",
    ]
    for key, value in parent_flags.items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            f"- expansion_needed: {expansion_needed}",
            "",
            "## Parent vs Selected",
            "| metric | parent | selected | delta/improvement |",
            "|---|---:|---:|---:|",
        ]
    )
    for metric, label in [
        ("val_sel_qwk", "V_sel QWK"),
        ("val_diag_qwk", "V_diag QWK"),
        ("val_sel_mae", "V_sel MAE"),
        ("val_sel_high_recall", "V_sel high recall"),
        ("val_sel_sci", "V_sel SCI"),
        ("val_sel_range_coverage", "V_sel range coverage"),
        ("val_sel_score_tv", "V_sel score TV"),
        ("objective", "risk objective"),
        ("prompt_tokens", "prompt tokens"),
    ]:
        p = _safe_float(parent_summary.get(metric), 0.0)
        s = _safe_float(selected_summary.get(metric), 0.0)
        if metric in {"val_sel_mae", "val_sel_score_tv"}:
            delta = p - s
        elif metric == "val_sel_sci":
            delta = abs(p - 1.0) - abs(s - 1.0)
        else:
            delta = s - p
        lines.append(f"| {label} | {p:.4f} | {s:.4f} | {delta:.4f} |")
    lines.extend(["", "## Paired Bootstrap Delta: Selected vs Parent"])
    if selected_boot:
        lines.append("| metric | mean | p05 |")
        lines.append("|---|---:|---:|")
        for key, label in [
            ("delta_qwk", "QWK delta"),
            ("delta_mae", "MAE improvement"),
            ("delta_high_recall", "high recall delta"),
            ("delta_range_coverage", "range coverage delta"),
            ("delta_score_tv", "score TV improvement"),
            ("delta_sci_closeness", "SCI closeness improvement"),
        ]:
            lines.append(
                f"| {label} | {_safe_float(selected_boot.get(key + '_mean')):.4f} | {_safe_float(selected_boot.get(key + '_p05')):.4f} |"
            )
    else:
        lines.append("- selected bootstrap row unavailable")
    lines.extend(
        [
            "",
            "## Decision",
            f"- decision: **{decision}**",
            f"- reasons: {'; '.join(reasons)}",
            "",
            "## Output Files",
            f"- `{summary_csv}`",
            f"- `{boot_csv}`",
        ]
    )
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    json_path = output_dir / "aprc_adaptive_budget_minimal_validation.json"
    json_path.write_text(
        json.dumps(
            {
                "decision": decision,
                "reasons": reasons,
                "run_dir": str(run_dir),
                "parent_id": parent_id,
                "selected_id": selected_id,
                "parent_flags": parent_flags,
                "expansion_needed": expansion_needed,
                "selected_summary": selected_summary,
                "selected_bootstrap": selected_boot,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {"summary_csv": summary_csv, "bootstrap_csv": boot_csv, "markdown": md, "json": json_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate APRC adaptive expanded-anchor budget from existing artifacts.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260524)
    args = parser.parse_args()
    output_dir = args.output_dir or (args.run_dir / "adaptive_budget_validation")
    outputs = analyze(args.run_dir, output_dir, args.n_bootstrap, args.seed)
    print(json.dumps({key: str(path) for key, path in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
