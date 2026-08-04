#!/usr/bin/env python
"""Bootstrap replay APRC-OAG selection from completed V_sel predictions.

This script is analysis-only. It reads candidate-level V_sel predictions and
completed candidate metadata; it never scores essays or changes certificates.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import aprc_analysis_common as common  # noqa: E402
from scripts import run_anchor_budget_experiment as runner  # noqa: E402
from scripts.analysis.summarize_oag_rc_gates import safe_float, safe_int, write_csv  # noqa: E402


def _score_range(config: Dict[str, Any]) -> tuple[int, int]:
    return int(config.get("data", {}).get("score_min", 0)), int(config.get("data", {}).get("score_max", 0))


def _base_k(rows: Sequence[Dict[str, Any]]) -> int:
    ks = [safe_int(row.get("anchor_count") or row.get("k")) for row in rows if safe_int(row.get("anchor_count") or row.get("k")) > 0]
    return min(ks) if ks else 9


def _prediction_map(exp_dir: Path) -> Dict[str, Dict[int, Dict[str, Any]]]:
    path = exp_dir / "oag_rc_candidate_val_sel_predictions.csv"
    out: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    if not path.exists():
        return {}
    for row in common.read_csv_dicts(path):
        if str(row.get("split")) != "val_sel":
            continue
        cid = str(row.get("candidate_id"))
        essay_id = int(float(row.get("essay_id", 0) or 0))
        out[cid][essay_id] = {
            "essay_id": essay_id,
            "gold_score": int(float(row.get("gold_score", 0) or 0)),
            "pred_score": int(float(row.get("pred_score", 0) or 0)),
        }
    return out


def _update_row_from_metrics(row: Dict[str, Any], metrics: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    score_min, score_max = _score_range(config)
    stability = {"qwk_mean": metrics["qwk"], "qwk_std": 0.0, "qwk_lower": metrics["qwk"]}
    merged_metrics = dict(metrics)
    merged_metrics["val_diag_qwk"] = row.get("val_diag_qwk", metrics["qwk"])
    merged_metrics["val_diag_mae"] = row.get("val_diag_mae", metrics["mae"])
    out = dict(row)
    out.update(
        {
            "val_sel_qwk": float(metrics.get("qwk", 0.0) or 0.0),
            "val_sel_mae": float(metrics.get("mae", 0.0) or 0.0),
            "val_sel_high_recall": float(metrics.get("high_recall", 0.0) or 0.0),
            "val_sel_max_recall": float(metrics.get("max_recall", 0.0) or 0.0),
            "val_sel_sci": float(metrics.get("score_compression_index", 0.0) or 0.0),
            "val_sel_range_coverage": float(metrics.get("range_coverage", 0.0) or 0.0),
            "val_sel_score_tv": float(metrics.get("score_tv", 0.0) or 0.0),
            "bootstrap_qwk_mean": float(stability["qwk_mean"]),
            "bootstrap_qwk_std": 0.0,
            "bootstrap_qwk_lower": float(stability["qwk_lower"]),
            "oag_rc_objective": runner.oag_risk_controlled_selection_objective(
                merged_metrics,
                token_cost=safe_int(row.get("anchor_token_cost")),
                anchor_count=safe_int(row.get("anchor_count") or row.get("k")),
                score_min=score_min,
                score_max=score_max,
                config=config,
                stability=stability,
            ),
        }
    )
    return out


def _unsafe(row: Dict[str, Any]) -> bool:
    if not common.row_bool(row.get("oag_rc_risk_certificate_pass")):
        return True
    if safe_float(row.get("oag_rc_diag_sel_gap")) > safe_float(row.get("oag_rc_diag_consistency_max_gap"), 1.0):
        return True
    if safe_float(row.get("val_sel_range_coverage")) < safe_float(row.get("oag_rc_scale_risk_min_range")):
        return True
    if safe_float(row.get("val_sel_score_tv")) > 0.80:
        return True
    return False


def analyze_run(exp_dir: Path, posthoc_paths: Sequence[Path], *, n_bootstrap: int, seed: int) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    config = common.load_config(exp_dir)
    score_min, score_max = _score_range(config)
    base_rows = common.numeric_selection_rows(exp_dir)
    pred_map = _prediction_map(exp_dir)
    posthoc = common.load_posthoc(exp_dir, posthoc_paths)
    prompt = common.infer_prompt_label(exp_dir)
    split = common.split_key(exp_dir)
    if not pred_map:
        notes = "candidate-level V_sel predictions unavailable; limited aggregate replay only"
        naive_id = common.candidate_id(common.selected_by_naive(base_rows))
        selected_id = common.selected_candidate_id(exp_dir)
        return (
            {
                "prompt": prompt,
                "split": split,
                "exp_dir": str(exp_dir),
                "mode": "aggregate_limited",
                "n_bootstrap": 0,
                "naive_top_candidate": naive_id,
                "aprc_top_candidate": selected_id,
                "aprc_selection_entropy": "",
                "naive_selection_entropy": "",
                "aprc_unsafe_rate": "",
                "naive_unsafe_rate": "",
                "oag_aprc_selection_rate": "",
                "fallback_aprc_selection_rate": "",
                "notes": notes,
            },
            [],
        )
    common_ids = sorted(set.intersection(*(set(items) for items in pred_map.values()))) if pred_map else []
    by_id = {common.candidate_id(row): row for row in base_rows}
    rng = random.Random(seed)
    aprc_counts: Counter[str] = Counter()
    naive_counts: Counter[str] = Counter()
    aprc_unsafe = 0
    naive_unsafe = 0
    aprc_regrets: List[float] = []
    naive_regrets: List[float] = []
    for _ in range(max(1, n_bootstrap)):
        sample_ids = [common_ids[rng.randrange(len(common_ids))] for _ in range(len(common_ids))]
        sample_rows: List[Dict[str, Any]] = []
        for cid, base in by_id.items():
            candidate_pred = pred_map.get(cid, {})
            rows = [candidate_pred[eid] for eid in sample_ids if eid in candidate_pred]
            if not rows:
                continue
            metrics = runner.metrics_from_scored_rows(rows, score_min, score_max)
            sample_rows.append(_update_row_from_metrics(base, metrics, config))
        sample_rows = runner.annotate_oag_risk_certificate_rows(sample_rows, config=config, base_k=_base_k(sample_rows))
        naive = max(sample_rows, key=lambda row: safe_float(row.get("val_sel_qwk")), default={})
        aprc, _parent, _reason = runner.choose_oag_risk_controlled_candidate(sample_rows, config=config, base_k=_base_k(sample_rows))
        naive_id = common.candidate_id(naive)
        aprc_id = common.candidate_id(aprc)
        naive_counts[naive_id] += 1
        aprc_counts[aprc_id] += 1
        naive_unsafe += int(_unsafe(naive))
        aprc_unsafe += int(_unsafe(aprc))
        test_qwks = {
            cid: safe_float(common.test_metrics(cid, exp_dir, posthoc).get("test_qwk"), default=float("nan"))
            for cid in set([naive_id, aprc_id]) | set(by_id)
        }
        finite = [v for v in test_qwks.values() if not (isinstance(v, float) and v != v)]
        if finite:
            best = max(finite)
            if naive_id in test_qwks and test_qwks[naive_id] == test_qwks[naive_id]:
                naive_regrets.append(best - test_qwks[naive_id])
            if aprc_id in test_qwks and test_qwks[aprc_id] == test_qwks[aprc_id]:
                aprc_regrets.append(best - test_qwks[aprc_id])
    freq_rows: List[Dict[str, Any]] = []
    for cid in sorted(set(aprc_counts) | set(naive_counts)):
        base = by_id.get(cid, {})
        freq_rows.append(
            {
                "prompt": prompt,
                "split": split,
                "exp_dir": str(exp_dir),
                "candidate_id": cid,
                "candidate_family": common.family(base),
                "aprc_selected_count": aprc_counts.get(cid, 0),
                "aprc_selected_frequency": aprc_counts.get(cid, 0) / max(1, n_bootstrap),
                "naive_selected_count": naive_counts.get(cid, 0),
                "naive_selected_frequency": naive_counts.get(cid, 0) / max(1, n_bootstrap),
                "is_oag_candidate": common.is_oag_family(common.family(base)),
                "is_fallback_backbone": common.family(base) in common.BASELINE_FAMILIES,
            }
        )
    summary = {
        "prompt": prompt,
        "split": split,
        "exp_dir": str(exp_dir),
        "mode": "candidate_val_sel_bootstrap",
        "n_bootstrap": n_bootstrap,
        "n_candidates": len(by_id),
        "n_val_sel_items": len(common_ids),
        "aprc_top_candidate": aprc_counts.most_common(1)[0][0] if aprc_counts else "",
        "aprc_top_frequency": aprc_counts.most_common(1)[0][1] / max(1, n_bootstrap) if aprc_counts else 0.0,
        "naive_top_candidate": naive_counts.most_common(1)[0][0] if naive_counts else "",
        "naive_top_frequency": naive_counts.most_common(1)[0][1] / max(1, n_bootstrap) if naive_counts else 0.0,
        "aprc_selection_entropy": common.entropy_from_counts(dict(aprc_counts)),
        "naive_selection_entropy": common.entropy_from_counts(dict(naive_counts)),
        "aprc_unsafe_rate": aprc_unsafe / max(1, n_bootstrap),
        "naive_unsafe_rate": naive_unsafe / max(1, n_bootstrap),
        "oag_aprc_selection_rate": sum(
            count for cid, count in aprc_counts.items() if common.is_oag_family(common.family(by_id.get(cid, {})))
        )
        / max(1, n_bootstrap),
        "fallback_aprc_selection_rate": sum(
            count for cid, count in aprc_counts.items() if common.family(by_id.get(cid, {})) in common.BASELINE_FAMILIES
        )
        / max(1, n_bootstrap),
        "aprc_mean_selection_regret": sum(aprc_regrets) / len(aprc_regrets) if aprc_regrets else "",
        "naive_mean_selection_regret": sum(naive_regrets) / len(naive_regrets) if naive_regrets else "",
        "notes": "",
    }
    return summary, freq_rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True)
    parser.add_argument("--posthoc-csv", action="append", default=[])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_roots = [Path(item) for item in args.run_dir]
    runs = common.find_runs(args.run_dir)
    posthoc = common.collect_default_posthoc_paths(run_roots, args.posthoc_csv)
    out_dir = Path(args.output_dir)
    summary_rows: List[Dict[str, Any]] = []
    freq_rows: List[Dict[str, Any]] = []
    for exp_dir in runs:
        summary, freqs = analyze_run(exp_dir, posthoc, n_bootstrap=args.n_bootstrap, seed=args.seed)
        summary_rows.append(summary)
        freq_rows.extend(freqs)
    write_csv(out_dir / "aprc_bootstrap_replay_summary.csv", summary_rows)
    write_csv(out_dir / "aprc_bootstrap_selection_frequency.csv", freq_rows)
    aprc_better = sum(1 for row in summary_rows if safe_float(row.get("aprc_unsafe_rate"), 1.0) <= safe_float(row.get("naive_unsafe_rate"), 1.0))
    notes = [
        f"Runs analyzed: {len(summary_rows)}.",
        f"APRC unsafe rate <= naive unsafe rate in {aprc_better}/{len(summary_rows)} runs.",
        "Bootstrap replay uses V_sel predictions only; test metrics are used only for post-selection regret attribution when available.",
    ]
    common.write_md_table(out_dir / "aprc_bootstrap_replay_summary.md", "APRC V_sel Bootstrap Replay", summary_rows, notes)
    print(json.dumps({"output_dir": str(out_dir), "runs": len(summary_rows), "frequency_rows": len(freq_rows)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

