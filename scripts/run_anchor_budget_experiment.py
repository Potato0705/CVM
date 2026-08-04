from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import cohen_kappa_score, mean_absolute_error
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pace.llm_backend import LocalLlamaBackend, ScoringRequest  # noqa: E402
from scripts.bapr_repair import (  # noqa: E402
    compute_failure_profile,
    generate_repaired_children,
    guarded_select_repaired_bank,
    metrics_with_anchor_stats,
    rank_repair_operators,
    score_slot_for as bapr_score_slot_for,
    score_slot_quota,
    split_val_diag_sel,
    stable_hash as bapr_stable_hash,
)
from scripts.anchor_influence import (  # noqa: E402
    apply_loo_veto_to_proxy_influence,
    estimate_leave_one_anchor_out_influence,
    estimate_proxy_influence,
    generate_influence_repair_children,
)
from scripts.anchor_stability import (  # noqa: E402
    estimate_anchor_stability,
    select_coverage_first_sisa_anchor_rows,
    select_sisa_anchor_rows,
    select_stable_anchor_rows,
    stability_by_id,
)
from scripts.ordinal_anchor_graph import (  # noqa: E402
    allocate_boundary_budget,
    build_ordinal_score_graph,
    compile_boundary_instruction_patch,
    compile_oag_protocol,
    estimate_boundary_unreliability,
    select_oag_anchor_rows,
)
from wise_aes import (  # noqa: E402
    PromptIndividual,
    _adaptive_high_score_threshold,
    _max_score_contract_text,
    _score_band_label,
    _score_band_labels,
    _stratified_debug_split,
)

OAG_METHODS = {
    "ordinal_anchor_graph_k_anchor",
    "ordinal_anchor_graph_weighted_k_anchor",
    "ordinal_anchor_graph_retrieval_grounded_k_anchor",
}


@dataclass
class AnchorRecord:
    essay_id: int
    gold_score: int
    prompt_id: int
    token_length: int
    source_split: str
    selection_score: float
    selection_reason: str
    essay_text: str
    graph_role: Optional[str] = None
    graph_target_score: Optional[int] = None
    graph_edge_id: Optional[str] = None
    graph_unreliability_score: Optional[float] = None

    def to_prompt_example(self) -> Dict[str, Any]:
        payload = {
            "essay_id": self.essay_id,
            "essay_text": self.essay_text,
            "domain1_score": self.gold_score,
        }
        if self.graph_role:
            payload["anchor_role"] = self.graph_role
        if self.graph_target_score is not None:
            payload["graph_target_score"] = int(self.graph_target_score)
        if self.graph_edge_id:
            payload["graph_edge_id"] = self.graph_edge_id
        if self.graph_unreliability_score is not None:
            payload["graph_unreliability_score"] = float(self.graph_unreliability_score)
        return payload


@dataclass
class AnchorBank:
    anchor_bank_id: str
    method: str
    k: int
    anchor_ids: List[int]
    score_coverage: Dict[str, int]
    token_cost: int
    score_range: List[int]
    selection_trace_path: str
    representation_changed_anchor_choice: bool = False
    representation_features_used: Optional[List[str]] = None


def stable_hash(payload: Any, n: int = 12) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:n]


def token_len(text: str) -> int:
    return max(1, len(str(text).split()))


def score_distribution(values: Sequence[int], score_min: int, score_max: int) -> Dict[str, int]:
    counts = {str(s): 0 for s in range(score_min, score_max + 1)}
    for value in values:
        key = str(int(value))
        if key in counts:
            counts[key] += 1
    return counts


def tv_distance(true_counts: Dict[str, int], pred_counts: Dict[str, int]) -> float:
    n_true = max(1, sum(true_counts.values()))
    n_pred = max(1, sum(pred_counts.values()))
    keys = sorted(set(true_counts) | set(pred_counts), key=lambda x: int(x))
    return 0.5 * sum(abs(true_counts.get(k, 0) / n_true - pred_counts.get(k, 0) / n_pred) for k in keys)


def safe_quadratic_qwk(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if not y_true:
        return 0.0
    if len(set(int(x) for x in y_true)) <= 1 and len(set(int(x) for x in y_pred)) <= 1:
        return 0.0
    try:
        value = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    except Exception:
        return 0.0
    return value if math.isfinite(value) else 0.0


def score_boundary_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    score_min: int,
    score_max: int,
) -> Dict[str, Any]:
    y_true = [int(x) for x in y_true]
    y_pred = [int(x) for x in y_pred]
    true_counts = score_distribution(y_true, score_min, score_max)
    pred_counts = score_distribution(y_pred, score_min, score_max)
    high_threshold = _adaptive_high_score_threshold(
        {"data": {"score_min": score_min, "score_max": score_max}},
        list(y_true),
    )
    high_idx = [i for i, y in enumerate(y_true) if y >= high_threshold]
    max_idx = [i for i, y in enumerate(y_true) if y == score_max]
    high_recall = (
        sum(1 for i in high_idx if y_pred[i] >= high_threshold) / len(high_idx)
        if high_idx
        else 1.0
    )
    max_recall = (
        sum(1 for i in max_idx if y_pred[i] == score_max) / len(max_idx)
        if max_idx
        else 1.0
    )
    per_score_recall = {}
    for score in range(score_min, score_max + 1):
        idx = [i for i, y in enumerate(y_true) if y == score]
        per_score_recall[str(score)] = (
            sum(1 for i in idx if y_pred[i] == score) / len(idx) if idx else None
        )
    gold_std = float(np.std(y_true)) if y_true else 0.0
    pred_std = float(np.std(y_pred)) if y_pred else 0.0
    possible = max(1, score_max - score_min + 1)
    high_under = (
        sum(1 for i in high_idx if y_pred[i] < high_threshold) / len(high_idx)
        if high_idx
        else 0.0
    )
    max_under = (
        sum(1 for i in max_idx if y_pred[i] < score_max) / len(max_idx)
        if max_idx
        else 0.0
    )
    return {
        "qwk": safe_quadratic_qwk(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)) if y_true else 0.0,
        "high_score_threshold": int(high_threshold),
        "high_recall": float(high_recall),
        "max_recall": float(max_recall),
        "score_compression_index": float(pred_std / gold_std) if gold_std > 0 else 0.0,
        "range_coverage": float(len(set(y_pred)) / possible),
        "unique_predicted_scores": int(len(set(y_pred))),
        "possible_score_levels": int(possible),
        "per_score_recall": per_score_recall,
        "prediction_distribution": pred_counts,
        "gold_distribution": true_counts,
        "score_tv": float(tv_distance(true_counts, pred_counts)),
        "high_tail_under_score_rate": float(high_under),
        "max_score_under_score_rate": float(max_under),
    }


def load_config(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def id_list_hash(ids: Sequence[int]) -> str:
    return hashlib.md5(",".join(map(str, ids)).encode("utf-8")).hexdigest()[:16]


def load_asap_data(config: Dict[str, Any]) -> List[Dict]:
    data_cfg = config["data"]
    df = pd.read_csv(data_cfg["asap_path"], sep="\t", encoding="latin-1")
    df = df[df["essay_set"] == int(data_cfg["essay_set"])]
    return [
        {
            "essay_id": int(row["essay_id"]),
            "essay_text": str(row["essay"]),
            "domain1_score": int(row["domain1_score"]),
        }
        for _, row in df.iterrows()
    ]


def load_split_manifest(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    for key in ["train_ids", "val_ids", "test_ids"]:
        if key not in manifest:
            raise ValueError(f"Split manifest missing required key: {key}")
        manifest[key] = [int(x) for x in manifest[key]]
    manifest["anchor_pool_ids"] = [int(x) for x in manifest.get("anchor_pool_ids", manifest["train_ids"])]
    return manifest


def split_by_manifest(config: Dict[str, Any], manifest: Dict[str, Any]) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    all_data = load_asap_data(config)
    by_id = {int(x["essay_id"]): x for x in all_data}
    missing = []
    splits = []
    for key in ["train_ids", "val_ids", "test_ids"]:
        rows = []
        for essay_id in manifest[key]:
            item = by_id.get(int(essay_id))
            if item is None:
                missing.append(int(essay_id))
            else:
                rows.append(item)
        splits.append(rows)
    if missing:
        raise ValueError(f"Split manifest contains essay IDs not found in configured ASAP prompt: {missing[:10]}")
    test_ids = set(manifest["test_ids"])
    leaked = sorted(set(manifest.get("anchor_pool_ids", manifest["train_ids"])) & test_ids)
    if leaked:
        raise ValueError(f"Split manifest anchor_pool_ids overlap test_ids: {leaked[:10]}")
    return splits[0], splits[1], splits[2]


def split_hash_summary(train: Sequence[Dict], val: Sequence[Dict], test: Sequence[Dict]) -> Dict[str, Any]:
    train_ids = [int(x["essay_id"]) for x in train]
    val_ids = [int(x["essay_id"]) for x in val]
    test_ids = [int(x["essay_id"]) for x in test]
    return {
        "train_n": len(train_ids),
        "val_n": len(val_ids),
        "test_n": len(test_ids),
        "train_ids_hash": id_list_hash(train_ids),
        "val_ids_hash": id_list_hash(val_ids),
        "test_ids_hash": id_list_hash(test_ids),
        "anchor_pool_ids_hash": id_list_hash(train_ids),
    }


def load_asap_split(config: Dict[str, Any], fold: int, split_manifest: Optional[Path] = None) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    if split_manifest is not None:
        return split_by_manifest(config, load_split_manifest(split_manifest))
    all_data = load_asap_data(config)
    data_cfg = config["data"]
    score_min = int(data_cfg["score_min"])
    score_max = int(data_cfg["score_max"])
    dbg = config.get("debug", {})
    seed = int(dbg.get("seed", 42 + fold))
    if dbg.get("enabled", False):
        if dbg.get("stratified", True):
            return _stratified_debug_split(
                all_data,
                int(dbg.get("n_train", 240)),
                int(dbg.get("n_val", 96)),
                int(dbg.get("n_test", 64)),
                seed,
                score_min,
                score_max,
            )
        random.Random(seed).shuffle(all_data)
        n_train = int(dbg.get("n_train", 240))
        n_val = int(dbg.get("n_val", 96))
        n_test = int(dbg.get("n_test", 64))
        return all_data[:n_train], all_data[n_train:n_train + n_val], all_data[n_train + n_val:n_train + n_val + n_test]

    labels = _score_band_labels(all_data, score_min, score_max)
    try:
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(all_data, labels))
    except Exception:
        folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(all_data))
    train_val_idx, test_idx = folds[fold]
    train_val = [all_data[i] for i in train_val_idx]
    test = [all_data[i] for i in test_idx]
    train_val_labels = _score_band_labels(train_val, score_min, score_max)
    try:
        train, val = train_test_split(
            train_val,
            test_size=0.2,
            stratify=train_val_labels,
            random_state=42 + fold,
        )
        return list(train), list(val), test
    except Exception:
        split = int(len(train_val) * 0.8)
        return train_val[:split], train_val[split:], test


def instruction_from_config(config: Dict[str, Any]) -> str:
    official = config.get("induction", {}).get(
        "official_criteria",
        "Evaluate the essay based on content, organization, and language use.",
    )
    score_min = int(config["data"]["score_min"])
    score_max = int(config["data"]["score_max"])
    contract = (
        f"Score Range Contract: Use only integer final_score values from {score_min} to {score_max}, inclusive. "
        "Do not use incompatible point totals, percentages, letter grades, or decimal scores."
    )
    instruction = f"{contract}\n\nScoring Rubric:\n{official}"
    max_contract = _max_score_contract_text(config)
    if max_contract:
        instruction += f"\n\nMaximum-Score Attainable Contract:\n{max_contract}"
    return instruction


def protocol_profile_from_config(
    config: Dict[str, Any],
    train: Sequence[Dict],
    val_diag: Optional[Sequence[Dict]] = None,
) -> Dict[str, Any]:
    score_min = int(config["data"]["score_min"])
    score_max = int(config["data"]["score_max"])
    score_span = int(score_max - score_min)
    supported_scores = sorted(
        {
            int(row["domain1_score"])
            for row in train
            if score_min <= int(row["domain1_score"]) <= score_max
        }
    )
    protocol_cfg = config.get("instruction_protocol", {})
    official = str(config.get("induction", {}).get("official_criteria", ""))
    rubric_structure = str(protocol_cfg.get("rubric_structure", "")).strip().lower()
    if not rubric_structure:
        low = official.lower()
        if any(key in low for key in ["trait", "rater", "resolved score", "summed", "conventions"]):
            rubric_structure = "trait_sum"
        else:
            rubric_structure = "holistic"
    task_type = str(protocol_cfg.get("task_type", "")).strip().lower()
    if not task_type:
        low = official.lower()
        if any(key in low for key in ["persuasive", "position", "opinion"]):
            task_type = "persuasive"
        elif any(key in low for key in ["story", "narrative"]):
            task_type = "narrative"
        else:
            task_type = "general"
    profile = {
        "score_min": score_min,
        "score_max": score_max,
        "score_span": score_span,
        "supported_scores": supported_scores,
        "supported_score_count": len(supported_scores),
        "rubric_structure": rubric_structure,
        "task_type": task_type,
        "essay_set": int(config.get("data", {}).get("essay_set", 0) or 0),
    }
    if val_diag:
        labels = [int(row["domain1_score"]) for row in val_diag]
        profile["val_diag_score_distribution"] = score_distribution(labels, score_min, score_max)
    return profile


def _join_nonempty(parts: Sequence[str]) -> str:
    return "\n\n".join(str(part).strip() for part in parts if str(part).strip())


def compose_instruction_protocol(config: Dict[str, Any], mode: str, profile: Dict[str, Any]) -> str:
    if mode in {"config", "official_raw", "identity"}:
        return instruction_from_config(config)
    official = str(config.get("induction", {}).get("official_criteria", "")).strip()
    protocol_cfg = config.get("instruction_protocol", {})
    score_min = int(profile["score_min"])
    score_max = int(profile["score_max"])
    contract = (
        f"Score Range Contract: Use exactly one integer final_score from {score_min} to {score_max}, inclusive. "
        "Do not output percentages, letter grades, decimals, or incompatible point totals."
    )
    output_contract = str(
        protocol_cfg.get(
            "output_contract",
            'Return valid JSON with keys "reasoning", "comparison", and "final_score".',
        )
    )
    max_contract = _max_score_contract_text(config)
    task_brief = str(protocol_cfg.get("task_brief", "")).strip()
    score_scale_map = str(protocol_cfg.get("score_scale_map", "")).strip()
    boundary_rules = str(protocol_cfg.get("boundary_rules", "")).strip()
    trait_rule = str(protocol_cfg.get("trait_aggregation_rule", "")).strip()
    rubric_summary = str(protocol_cfg.get("rubric_summary", "")).strip()

    if mode == "base":
        body = official or "Evaluate the essay based on content, organization, and language use."
    elif mode == "scale_map":
        body = _join_nonempty(
            [
                f"Task Brief:\n{task_brief}" if task_brief else "",
                f"Score-Scale Map:\n{score_scale_map}" if score_scale_map else "",
                f"Boundary Rules:\n{boundary_rules}" if boundary_rules else "",
                f"Rubric Summary:\n{rubric_summary}" if rubric_summary else official,
            ]
        )
    elif mode == "task_grounded":
        body = _join_nonempty(
            [
                f"Task Brief:\n{task_brief}" if task_brief else "",
                f"Rubric Summary:\n{rubric_summary}" if rubric_summary else official,
                f"Score-Scale Map:\n{score_scale_map}" if score_scale_map else "",
                f"Boundary Rules:\n{boundary_rules}" if boundary_rules else "",
            ]
        )
    elif mode == "trait_map":
        body = _join_nonempty(
            [
                f"Task Brief:\n{task_brief}" if task_brief else "",
                f"Trait-to-Final Mapping:\n{trait_rule}" if trait_rule else "",
                f"Score-Scale Map:\n{score_scale_map}" if score_scale_map else "",
                f"Boundary Rules:\n{boundary_rules}" if boundary_rules else "",
                f"Rubric Summary:\n{rubric_summary}" if rubric_summary else official,
            ]
        )
    elif mode == "scale_grounded":
        supported = [int(x) for x in profile.get("supported_scores", [])]
        if supported:
            low_anchor = supported[0]
            high_anchor = supported[-1]
            median_anchor = supported[len(supported) // 2]
            dense_scores = [
                int(score)
                for score, count in sorted(
                    (
                        (int(score), int(count))
                        for score, count in (profile.get("val_diag_score_distribution", {}) or {}).items()
                        if int(count) > 0
                    ),
                    key=lambda row: (-row[1], row[0]),
                )[:4]
            ]
            dense_text = ", ".join(map(str, dense_scores)) if dense_scores else "the score levels most represented in the diagnostic set"
        else:
            low_anchor, median_anchor, high_anchor = score_min, int(round((score_min + score_max) / 2)), score_max
            dense_text = "the score levels most represented in the diagnostic set"
        body = _join_nonempty(
            [
                f"Task Brief:\n{task_brief}" if task_brief else "",
                "Scale-Grounded Scoring Procedure:\n"
                "1. First identify the broad score region of the essay: low, lower-middle, middle, upper-middle, high, or maximum/top-level.\n"
                "2. Then compare the essay against the nearest anchor scores in the ordered anchor list. Treat anchors as score-scale landmarks, not retrieved neighbors.\n"
                "3. Do not collapse upper-middle and high-quality essays to a default middle score. If the essay is clearly stronger than an anchor, move upward on the scale; if it is weaker, move downward.\n"
                "4. Distinguish near-top essays from maximum-level essays: the maximum score is attainable, but it requires performance comparable to the strongest top-level anchors.\n"
                "5. Before writing final_score, check that the chosen score is ordinally consistent with both the closest lower and closest higher anchor levels.",
                "Scale Landmarks:\n"
                f"- Lowest supported anchor score: {low_anchor}\n"
                f"- Middle supported anchor score: {median_anchor}\n"
                f"- Highest supported anchor score: {high_anchor}\n"
                f"- Diagnostic-dense score levels to distinguish carefully: {dense_text}.",
                f"Score-Scale Map:\n{score_scale_map}" if score_scale_map else "",
                f"Boundary Rules:\n{boundary_rules}" if boundary_rules else "",
                f"Rubric Summary:\n{rubric_summary}" if rubric_summary else official,
            ]
        )
    else:
        raise ValueError(f"Unknown instruction protocol mode: {mode}")
    if not body:
        body = official or "Evaluate the essay based on content, organization, and language use."
    return _join_nonempty(
        [
            contract,
            f"Protocol Profile: task_type={profile.get('task_type')}; rubric_structure={profile.get('rubric_structure')}; score_span={profile.get('score_span')}.",
            body,
            f"Maximum-Score Attainable Contract:\n{max_contract}" if max_contract else "",
            f"Output Contract:\n{output_contract}",
        ]
    )


def sapl_candidate_specs(config: Dict[str, Any], profile: Dict[str, Any], k: int) -> List[Dict[str, Any]]:
    sapl_cfg = config.get("sapl", {})
    explicit = sapl_cfg.get("protocol_candidates")
    if explicit:
        specs = []
        for idx, row in enumerate(explicit):
            specs.append(
                {
                    "candidate_id": str(row.get("candidate_id", f"sapl_c{idx+1}")),
                    "instruction_mode": str(row.get("instruction_mode", "base")),
                    "anchor_method": str(row.get("anchor_method", "scale_ladder_k_anchor")),
                    "k": int(row.get("k", k)),
                }
            )
        return specs

    span = int(profile["score_span"])
    rubric_structure = str(profile.get("rubric_structure", "holistic"))
    task_type = str(profile.get("task_type", "general"))
    if rubric_structure == "trait_sum" or span > int(sapl_cfg.get("wide_span_threshold", 12)):
        modes = ["base", "trait_map", "scale_map"]
        anchor_methods = ["stratified_rep_guided_k_anchor", "retrieval_k_anchor"]
    elif span <= int(sapl_cfg.get("narrow_span_threshold", 6)) and task_type == "persuasive":
        modes = ["base", "task_grounded", "scale_map"]
        anchor_methods = ["retrieval_k_anchor", "scale_ladder_k_anchor"]
    else:
        modes = ["base", "scale_map"]
        anchor_methods = ["scale_ladder_k_anchor", "retrieval_k_anchor"]

    specs = []
    seen = set()
    for mode in modes:
        for anchor_method in anchor_methods:
            key = (mode, anchor_method, k)
            if key in seen:
                continue
            seen.add(key)
            specs.append(
                {
                    "candidate_id": f"sapl_{mode}_{anchor_method}_k{k}",
                    "instruction_mode": mode,
                    "anchor_method": anchor_method,
                    "k": int(k),
                }
            )
    return specs


def score_coverage(anchors: Sequence[AnchorRecord], score_min: int, score_max: int) -> Dict[str, int]:
    counts = {str(s): 0 for s in range(score_min, score_max + 1)}
    for anchor in anchors:
        counts[str(anchor.gold_score)] = counts.get(str(anchor.gold_score), 0) + 1
    return counts


def band_for(score: int, score_min: int, score_max: int) -> str:
    return _score_band_label(score, score_min, score_max)


def score_slot_for(score: int, score_min: int, score_max: int) -> str:
    return bapr_score_slot_for(score, score_min, score_max)


def deterministic_score_covered(
    train: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    seed: int,
    method: str,
) -> List[AnchorRecord]:
    by_score: Dict[int, List[Dict]] = defaultdict(list)
    for item in sorted(train, key=lambda x: (int(x["domain1_score"]), int(x["essay_id"]))):
        by_score[int(item["domain1_score"])].append(item)
    available_scores = [s for s in range(score_min, score_max + 1) if by_score.get(s)]
    if not available_scores or k <= 0:
        return []
    selected: List[Dict] = []
    offset = seed % len(available_scores)
    scores = available_scores[offset:] + available_scores[:offset]
    cursor = {s: 0 for s in scores}
    while len(selected) < k and len(selected) < len(train):
        progressed = False
        for score in scores:
            pool = by_score[score]
            if cursor[score] < len(pool):
                selected.append(pool[cursor[score]])
                cursor[score] += 1
                progressed = True
                if len(selected) >= k:
                    break
        if not progressed:
            break
    return [
        AnchorRecord(
            essay_id=int(x["essay_id"]),
            gold_score=int(x["domain1_score"]),
            prompt_id=0,
            token_length=token_len(x["essay_text"]),
            source_split="train",
            selection_score=1.0,
            selection_reason=f"{method}: deterministic score coverage",
            essay_text=x["essay_text"],
        )
        for x in selected
    ]


def scale_ladder_anchors(
    train: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    seed: int,
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]]]:
    """Budgeted cyclic score-ladder anchors.

    This is the explicit method version of the strongest static anchor pattern
    observed in the P1 gate: keep the anchor protocol grounded on the dataset
    score scale by cycling through supported score levels under a fixed budget.
    The seed only rotates the ladder start; it does not use validation or test
    labels.
    """

    anchors = deterministic_score_covered(
        train=train,
        k=k,
        score_min=score_min,
        score_max=score_max,
        seed=seed,
        method="scale_ladder_k_anchor",
    )
    supported_scores = sorted({int(item["domain1_score"]) for item in train})
    available_scores = [s for s in range(score_min, score_max + 1) if s in supported_scores]
    offset = seed % len(available_scores) if available_scores else 0
    rotated_ladder = available_scores[offset:] + available_scores[:offset] if available_scores else []
    trace: List[Dict[str, Any]] = []
    score_counts: Dict[int, int] = defaultdict(int)
    for step, anchor in enumerate(anchors, start=1):
        score_counts[int(anchor.gold_score)] += 1
        target_score = rotated_ladder[(step - 1) % len(rotated_ladder)] if rotated_ladder else int(anchor.gold_score)
        trace.append(
            {
                **asdict(anchor),
                "step": step,
                "target_score": int(target_score),
                "target_score_sequence": rotated_ladder,
                "score_slot": score_slot_for(int(anchor.gold_score), score_min, score_max),
                "score_multiplicity_so_far": int(score_counts[int(anchor.gold_score)]),
                "selection_policy": "cyclic_supported_score_ladder",
            }
        )
    return anchors, trace


def density_aware_score_ladder_targets(
    train: Sequence[Dict],
    val_diag: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
) -> List[int]:
    """Build a validation-diagnostic score ladder without using V_sel/test.

    The cyclic scale ladder is good for broad coverage, but on skewed holistic
    prompts it can spend too much budget on rare tail scores and miss dense
    upper-mid boundaries. This ladder keeps the supported min/max scores, then
    allocates the remaining budget to score levels that are frequent in
    train+V_diag. Anchors are still selected from train only.
    """

    if k <= 0:
        return []
    train_scores = [int(item["domain1_score"]) for item in train]
    supported_scores = sorted({score for score in train_scores if score_min <= score <= score_max})
    if not supported_scores:
        return []
    if len(supported_scores) <= k:
        return supported_scores

    observed_scores = [
        int(item["domain1_score"])
        for item in list(train) + list(val_diag)
        if score_min <= int(item["domain1_score"]) <= score_max
    ]
    counts = Counter(observed_scores or train_scores)
    selected: set[int] = {supported_scores[0], supported_scores[-1]}

    density_order = sorted(
        supported_scores,
        key=lambda score: (
            -int(counts.get(score, 0)),
            abs(score - int(round((score_min + score_max) / 2))),
            -score,
        ),
    )
    for score in density_order:
        if len(selected) >= k:
            break
        selected.add(int(score))

    # If the density distribution has too few unique score levels, fill by
    # rank-spaced supported scores so the ladder still spans the scale.
    if len(selected) < k:
        if k == 1:
            rank_targets = [supported_scores[len(supported_scores) // 2]]
        else:
            rank_targets = [
                supported_scores[int(round(pos))]
                for pos in np.linspace(0, len(supported_scores) - 1, num=min(k, len(supported_scores)))
            ]
        for score in rank_targets:
            if len(selected) >= k:
                break
            selected.add(int(score))

    return sorted(selected)[:k]


def density_aware_scale_ladder_anchors(
    train: Sequence[Dict],
    val_diag: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]]]:
    """Density-aware scale ladder anchors selected from train only.

    Target scores are derived from train+V_diag labels, but V_diag essays are
    never eligible anchors. Within each target score, lexical retrieval against
    V_diag chooses the local representative. This keeps the method auditable and
    avoids the global rerank instability seen in previous representation
    selectors.
    """

    if k <= 0 or not train:
        return [], []
    cfg = config.get("anchor_budget", {}).get("density_scale_ladder", {})
    max_fallback_abs_gap = int(cfg.get("max_fallback_abs_gap", 1))
    token_weight = float(cfg.get("token_weight", 0.0005))
    anchor_max_words = int(cfg.get("anchor_max_words", 0) or 0)
    target_scores = density_aware_score_ladder_targets(train, val_diag, k, score_min, score_max)
    by_score: Dict[int, List[Dict]] = defaultdict(list)
    for item in train:
        by_score[int(item["domain1_score"])].append(item)

    val_terms = Counter()
    for item in val_diag:
        val_terms.update(tokenize_simple(item["essay_text"]))

    train_counts = Counter(int(item["domain1_score"]) for item in train)
    diag_counts = Counter(int(item["domain1_score"]) for item in val_diag)

    def retrieval_score(item: Dict) -> float:
        terms = tokenize_simple(item["essay_text"])
        overlap = sum(val_terms[t] for t in terms)
        return float(overlap - token_weight * token_len(item["essay_text"]))

    def prompt_text_and_meta(text: str) -> Tuple[str, int, bool]:
        words = str(text).split()
        if anchor_max_words > 0 and len(words) > anchor_max_words:
            clipped = " ".join(words[:anchor_max_words])
            return clipped, len(words), True
        return str(text), len(words), False

    selected: List[AnchorRecord] = []
    used_ids: set[int] = set()
    trace: List[Dict[str, Any]] = []

    for step, target_score in enumerate(target_scores, start=1):
        admissible: List[Tuple[int, float, Dict]] = []
        for score, pool in by_score.items():
            gap = abs(int(score) - int(target_score))
            if gap <= max_fallback_abs_gap:
                for item in pool:
                    if int(item["essay_id"]) not in used_ids:
                        admissible.append((gap, retrieval_score(item), item))
        if not admissible:
            # Supported target scores should normally have an exact train pool,
            # but keep a deterministic fallback for tiny toy/debug splits.
            for score, pool in by_score.items():
                gap = abs(int(score) - int(target_score))
                for item in pool:
                    if int(item["essay_id"]) not in used_ids:
                        admissible.append((gap, retrieval_score(item), item))
        if not admissible:
            continue
        admissible.sort(
            key=lambda row: (
                row[0],
                -row[1],
                token_len(row[2]["essay_text"]),
                int(row[2]["essay_id"]),
            )
        )
        gap, score_value, item = admissible[0]
        used_ids.add(int(item["essay_id"]))
        selected_score = int(item["domain1_score"])
        coverage_status = "exact" if selected_score == int(target_score) else "adjacent_fallback"
        prompt_text, original_token_length, truncated = prompt_text_and_meta(item["essay_text"])
        anchor = AnchorRecord(
            essay_id=int(item["essay_id"]),
            gold_score=selected_score,
            prompt_id=0,
            token_length=token_len(prompt_text),
            source_split="train",
            selection_score=float(score_value),
            selection_reason="density_scale_ladder:train_plus_vdiag_density_local_retrieval",
            essay_text=prompt_text,
        )
        selected.append(anchor)
        trace.append(
            {
                **asdict(anchor),
                "step": step,
                "target_score": int(target_score),
                "target_score_ladder": target_scores,
                "selected_score": selected_score,
                "coverage_status": coverage_status,
                "coverage_gap": int(gap),
                "train_score_count": int(train_counts.get(int(target_score), 0)),
                "val_diag_score_count": int(diag_counts.get(int(target_score), 0)),
                "retrieval_score": float(score_value),
                "original_token_length": int(original_token_length),
                "anchor_prompt_max_words": int(anchor_max_words),
                "anchor_text_truncated": bool(truncated),
                "score_slot": score_slot_for(selected_score, score_min, score_max),
                "selection_policy": "density_aware_scale_ladder",
                "uses_v_sel_or_test": False,
            }
        )

    if len(selected) < k:
        fillers = [
            (retrieval_score(item), item)
            for item in train
            if int(item["essay_id"]) not in used_ids
        ]
        fillers.sort(key=lambda row: (-row[0], token_len(row[1]["essay_text"]), int(row[1]["essay_id"])))
        for score_value, item in fillers[: max(0, k - len(selected))]:
            prompt_text, original_token_length, truncated = prompt_text_and_meta(item["essay_text"])
            anchor = AnchorRecord(
                essay_id=int(item["essay_id"]),
                gold_score=int(item["domain1_score"]),
                prompt_id=0,
                token_length=token_len(prompt_text),
                source_split="train",
                selection_score=float(score_value),
                selection_reason="density_scale_ladder:fallback_fill_retrieval",
                essay_text=prompt_text,
            )
            selected.append(anchor)
            trace.append(
                {
                    **asdict(anchor),
                    "step": len(trace) + 1,
                    "target_score": None,
                    "target_score_ladder": target_scores,
                    "selected_score": int(anchor.gold_score),
                    "coverage_status": "fallback_fill",
                    "coverage_gap": None,
                    "retrieval_score": float(score_value),
                    "original_token_length": int(original_token_length),
                    "anchor_prompt_max_words": int(anchor_max_words),
                    "anchor_text_truncated": bool(truncated),
                    "score_slot": score_slot_for(int(anchor.gold_score), score_min, score_max),
                    "selection_policy": "density_aware_scale_ladder",
                    "uses_v_sel_or_test": False,
                }
            )

    return selected[:k], trace[:k]


def profile_adaptive_anchors(
    train: Sequence[Dict],
    val: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    seed: int,
    config: Dict[str, Any],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    out_dir: Path,
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]], str]:
    """Select anchors with a prompt-profile-specific strategy.

    The current anchor evidence is not consistent with a single universal
    selector: medium holistic scales benefit from explicit score-ladder
    grounding, while wider scales need validation-aware stratified
    representation coverage. This wrapper makes that policy auditable without
    changing the scoring prompt or final raw-score evaluation.
    """

    cfg = config.get("anchor_budget", {}).get("profile_adaptive", {})
    span = int(score_max - score_min)
    supported_scores = sorted(
        {
            int(item["domain1_score"])
            for item in train
            if score_min <= int(item["domain1_score"]) <= score_max
        }
    )
    supported_count = len(supported_scores)
    narrow_span_max = int(cfg.get("narrow_span_max", 6))
    medium_span_max = int(cfg.get("medium_span_max", 12))
    wide_span_max = int(cfg.get("wide_span_max", 30))

    if span <= medium_span_max and supported_count <= max(2, int(cfg.get("scale_ladder_supported_max", 14))):
        chosen = str(cfg.get("medium_strategy", "scale_ladder_k_anchor"))
    elif span <= wide_span_max:
        chosen = str(cfg.get("wide_strategy", "stratified_rep_guided_k_anchor"))
    else:
        chosen = str(cfg.get("ultrawide_strategy", "no_anchor"))

    # Allow narrow prompts to be overridden independently; by default we still
    # keep score-ladder grounding because it is deterministic and scale-aware.
    if span <= narrow_span_max:
        chosen = str(cfg.get("narrow_strategy", chosen))

    if chosen == "scale_ladder_k_anchor":
        anchors, trace = scale_ladder_anchors(train, k, score_min, score_max, seed)
    elif chosen == "stratified_rep_guided_k_anchor":
        anchors, trace = stratified_rep_guided_anchors(
            train, val, k, score_min, score_max, config, instruction, backend, out_dir
        )
    elif chosen == "retrieval_grounded_stratified_rep_k_anchor_v21":
        anchors, trace = retrieval_grounded_stratified_rep_anchors_v21(
            train, val, k, score_min, score_max, config, instruction, backend, out_dir
        )
    elif chosen == "retrieval_k_anchor":
        anchors = retrieval_anchors(train, val, k, score_min, score_max)
        trace = [asdict(x) for x in anchors]
    elif chosen == "static_k_anchor":
        anchors = deterministic_score_covered(train, k, score_min, score_max, seed, "static_k_anchor")
        trace = [asdict(x) for x in anchors]
    elif chosen == "no_anchor":
        anchors, trace = [], []
    else:
        raise ValueError(f"Unknown profile_adaptive sub-strategy: {chosen}")

    profile_meta = {
        "profile_policy": "score_span_supported_score_dispatch",
        "score_span": span,
        "supported_score_count": supported_count,
        "supported_scores": supported_scores,
        "narrow_span_max": narrow_span_max,
        "medium_span_max": medium_span_max,
        "wide_span_max": wide_span_max,
        "chosen_submethod": chosen,
    }
    enriched_trace: List[Dict[str, Any]] = []
    for step, row in enumerate(trace, start=1):
        enriched = dict(row)
        enriched.update(profile_meta)
        enriched["profile_adaptive_step"] = step
        enriched_trace.append(enriched)
    if not enriched_trace:
        enriched_trace = [{**profile_meta, "profile_adaptive_step": 0, "selection_reason": "profile_adaptive: no anchors"}]
    for anchor in anchors:
        anchor.selection_reason = f"profile_adaptive:{chosen}:{anchor.selection_reason}"
    return anchors, enriched_trace, chosen


def stratified_anchors(
    train: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    seed: int,
) -> List[AnchorRecord]:
    by_band: Dict[str, List[Dict]] = defaultdict(list)
    for item in sorted(train, key=lambda x: (band_for(int(x["domain1_score"]), score_min, score_max), int(x["domain1_score"]), int(x["essay_id"]))):
        by_band[band_for(int(item["domain1_score"]), score_min, score_max)].append(item)
    bands = ["low", "mid", "high"]
    selected: List[Dict] = []
    cursor = {b: seed % max(1, len(by_band[b])) if by_band[b] else 0 for b in bands}
    while len(selected) < k:
        progressed = False
        for band in bands:
            pool = by_band.get(band, [])
            if not pool:
                continue
            idx = cursor[band] % len(pool)
            item = pool[idx]
            cursor[band] += 1
            if item["essay_id"] not in {x["essay_id"] for x in selected}:
                selected.append(item)
                progressed = True
                if len(selected) >= k:
                    break
        if not progressed:
            break
    return [
        AnchorRecord(
            essay_id=int(x["essay_id"]),
            gold_score=int(x["domain1_score"]),
            prompt_id=0,
            token_length=token_len(x["essay_text"]),
            source_split="train",
            selection_score=1.0,
            selection_reason="stratified: low/mid/high score-band coverage",
            essay_text=x["essay_text"],
        )
        for x in selected
    ]


def tokenize_simple(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z]{3,}", str(text).lower()))


def retrieval_anchors(train: Sequence[Dict], val: Sequence[Dict], k: int, score_min: int, score_max: int) -> List[AnchorRecord]:
    val_terms = Counter()
    for item in val:
        val_terms.update(tokenize_simple(item["essay_text"]))
    scored = []
    for item in train:
        terms = tokenize_simple(item["essay_text"])
        overlap = sum(val_terms[t] for t in terms)
        length_pen = 0.0005 * token_len(item["essay_text"])
        scored.append((overlap - length_pen, item))
    scored.sort(key=lambda x: (-x[0], int(x[1]["domain1_score"]), int(x[1]["essay_id"])))
    by_slot: Dict[str, List[Tuple[float, Dict]]] = defaultdict(list)
    for score, item in scored:
        by_slot[score_slot_for(int(item["domain1_score"]), score_min, score_max)].append((score, item))
    quotas = score_slot_quota(k, [slot for slot, rows in by_slot.items() if rows])
    selected: List[Dict] = []
    used_ids: set[int] = set()
    for slot in ["low_tail", "lower_mid", "median", "upper_mid", "high_tail", "max_or_top"]:
        for score, item in by_slot.get(slot, [])[: quotas.get(slot, 0)]:
            selected.append(item)
            used_ids.add(int(item["essay_id"]))
    for _, item in scored:
        if len(selected) >= k:
            break
        if int(item["essay_id"]) not in used_ids:
            selected.append(item)
            used_ids.add(int(item["essay_id"]))
    return [
        AnchorRecord(
            essay_id=int(x["essay_id"]),
            gold_score=int(x["domain1_score"]),
            prompt_id=0,
            token_length=token_len(x["essay_text"]),
            source_split="train",
            selection_score=float(next((s for s, y in scored if y["essay_id"] == x["essay_id"]), 0.0)),
            selection_reason="retrieval: lexical validation-pool similarity with score coverage",
            essay_text=x["essay_text"],
        )
        for x in selected[:k]
    ]


def tfidf_vectors(items: Sequence[Dict]) -> Tuple[np.ndarray, List[str]]:
    vocab: Dict[str, int] = {}
    docs = []
    for item in items:
        toks = sorted(tokenize_simple(item["essay_text"]))
        docs.append(toks)
        for tok in toks:
            if tok not in vocab:
                vocab[tok] = len(vocab)
    mat = np.zeros((len(items), max(1, len(vocab))), dtype=float)
    df = Counter(tok for toks in docs for tok in set(toks))
    for i, toks in enumerate(docs):
        counts = Counter(toks)
        for tok, cnt in counts.items():
            mat[i, vocab[tok]] = cnt * math.log((1 + len(items)) / (1 + df[tok])) + 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.maximum(norms, 1e-8)
    inv_vocab = [None] * len(vocab)
    for tok, idx in vocab.items():
        inv_vocab[idx] = tok
    return mat, inv_vocab  # type: ignore[return-value]


def representation_guided_anchors(
    train: Sequence[Dict],
    val: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    out_dir: Path,
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]]]:
    rep_cfg = config.get("anchor_budget", {}).get("representation", {})
    mode = str(rep_cfg.get("mode", "tfidf"))
    max_candidates_per_score = int(rep_cfg.get("max_candidates_per_score", 8))
    token_penalty = float(rep_cfg.get("token_cost_penalty", 0.02))
    score_values = sorted({int(x["domain1_score"]) for x in train})
    candidate_items = []
    for score in score_values:
        pool = [x for x in train if int(x["domain1_score"]) == score]
        pool = sorted(pool, key=lambda x: (token_len(x["essay_text"]), int(x["essay_id"])))
        candidate_items.extend(pool[:max_candidates_per_score])
    if not candidate_items:
        return [], []

    val_for_representation = list(val)
    if mode == "local_hidden" and backend is not None:
        val_sample = list(val[: int(rep_cfg.get("max_val_representations", 32))])
        val_for_representation = val_sample
        val_embs = []
        for item in val_sample:
            val_embs.append(
                backend.encode_scoring_context(
                    instruction=instruction,
                    static_exemplars=[],
                    essay_text=item["essay_text"],
                    score_min=score_min,
                    score_max=score_max,
                    representation_target="Encode the validation essay for anchor coverage.",
                ).numpy()
            )
        cand_embs = []
        for item in candidate_items:
            cand_embs.append(
                backend.encode_scoring_context(
                    instruction=instruction,
                    static_exemplars=[],
                    essay_text=item["essay_text"],
                    score_min=score_min,
                    score_max=score_max,
                    known_score=int(item["domain1_score"]),
                    representation_target="Encode this candidate reference essay for anchor selection.",
                ).numpy()
            )
        val_mat = np.vstack(val_embs) if val_embs else np.zeros((1, len(cand_embs[0])))
        cand_mat = np.vstack(cand_embs)
    else:
        all_items = list(candidate_items) + list(val)
        mat, _ = tfidf_vectors(all_items)
        cand_mat = mat[: len(candidate_items)]
        val_mat = mat[len(candidate_items):]

    high_threshold = _adaptive_high_score_threshold(
        {"data": {"score_min": score_min, "score_max": score_max}},
        [x["domain1_score"] for x in val],
    )
    selected: List[int] = []
    trace: List[Dict[str, Any]] = []
    selected_scores: set[int] = set()
    selected_bands: set[str] = set()
    centroid = val_mat.mean(axis=0)
    high_val = [
        i
        for i, item in enumerate(val_for_representation)
        if int(item["domain1_score"]) >= high_threshold
    ]
    high_centroid = val_mat[high_val].mean(axis=0) if high_val else centroid

    for step in range(min(k, len(candidate_items))):
        best_idx = None
        best_score = -1e9
        best_parts = {}
        for idx, item in enumerate(candidate_items):
            if idx in selected:
                continue
            score = int(item["domain1_score"])
            band = band_for(score, score_min, score_max)
            vec = cand_mat[idx]
            val_cov = float(np.dot(vec, centroid))
            high_cov = float(np.dot(vec, high_centroid)) if score >= high_threshold else 0.0
            score_cov = 0.35 if score not in selected_scores else 0.0
            band_cov = 0.20 if band not in selected_bands else 0.0
            diversity = 0.0
            redundancy = 0.0
            if selected:
                sims = [float(np.dot(vec, cand_mat[j])) for j in selected]
                redundancy = max(sims)
                diversity = 1.0 - redundancy
            length_pen = token_penalty * (token_len(item["essay_text"]) / 400.0)
            total = score_cov + band_cov + val_cov + 0.5 * high_cov + 0.2 * diversity - 0.25 * redundancy - length_pen
            if total > best_score:
                best_score = total
                best_idx = idx
                best_parts = {
                    "score_coverage_score": score_cov,
                    "band_coverage_score": band_cov,
                    "validation_hidden_coverage_score": val_cov,
                    "high_tail_coverage_score": high_cov,
                    "diversity_score": diversity,
                    "redundancy_penalty": redundancy,
                    "token_cost_penalty": length_pen,
                }
        if best_idx is None:
            break
        selected.append(best_idx)
        item = candidate_items[best_idx]
        selected_scores.add(int(item["domain1_score"]))
        selected_bands.add(band_for(int(item["domain1_score"]), score_min, score_max))
        trace.append(
            {
                "step": step + 1,
                "essay_id": int(item["essay_id"]),
                "gold_score": int(item["domain1_score"]),
                "selection_score": best_score,
                "selection_parts": best_parts,
                "representation_mode": mode,
            }
        )

    anchors = []
    for idx in selected:
        item = candidate_items[idx]
        tr = next(x for x in trace if x["essay_id"] == int(item["essay_id"]))
        anchors.append(
            AnchorRecord(
                essay_id=int(item["essay_id"]),
                gold_score=int(item["domain1_score"]),
                prompt_id=0,
                token_length=token_len(item["essay_text"]),
                source_split="train",
                selection_score=float(tr["selection_score"]),
                selection_reason=f"representation_guided:{mode}",
                essay_text=item["essay_text"],
            )
        )
    return anchors, trace


def _representation_candidate_scores(
    train: Sequence[Dict],
    val: Sequence[Dict],
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
) -> Tuple[List[Dict], List[Dict[str, Any]], str, List[str]]:
    rep_cfg = config.get("anchor_budget", {}).get("representation", {})
    mode = str(rep_cfg.get("mode", "tfidf"))
    max_candidates_per_score = int(rep_cfg.get("max_candidates_per_score", 8))
    token_penalty = float(rep_cfg.get("token_cost_penalty", 0.02))
    score_values = sorted({int(x["domain1_score"]) for x in train})
    candidate_items = []
    for score in score_values:
        pool = [x for x in train if int(x["domain1_score"]) == score]
        pool = sorted(pool, key=lambda x: (token_len(x["essay_text"]), int(x["essay_id"])))
        candidate_items.extend(pool[:max_candidates_per_score])
    if not candidate_items:
        return [], [], mode, []

    val_for_representation = list(val)
    if mode == "local_hidden" and backend is not None:
        val_sample = list(val[: int(rep_cfg.get("max_val_representations", 32))])
        val_for_representation = val_sample
        val_embs = []
        for item in val_sample:
            val_embs.append(
                backend.encode_scoring_context(
                    instruction=instruction,
                    static_exemplars=[],
                    essay_text=item["essay_text"],
                    score_min=score_min,
                    score_max=score_max,
                    representation_target="Encode the validation essay for anchor coverage.",
                ).numpy()
            )
        cand_embs = []
        for item in candidate_items:
            cand_embs.append(
                backend.encode_scoring_context(
                    instruction=instruction,
                    static_exemplars=[],
                    essay_text=item["essay_text"],
                    score_min=score_min,
                    score_max=score_max,
                    known_score=int(item["domain1_score"]),
                    representation_target="Encode this candidate reference essay for anchor selection.",
                ).numpy()
            )
        val_mat = np.vstack(val_embs) if val_embs else np.zeros((1, len(cand_embs[0])))
        cand_mat = np.vstack(cand_embs)
    else:
        all_items = list(candidate_items) + list(val)
        mat, _ = tfidf_vectors(all_items)
        cand_mat = mat[: len(candidate_items)]
        val_mat = mat[len(candidate_items):]

    high_threshold = _adaptive_high_score_threshold(
        {"data": {"score_min": score_min, "score_max": score_max}},
        [x["domain1_score"] for x in val],
    )
    centroid = val_mat.mean(axis=0)
    high_val = [
        i
        for i, item in enumerate(val_for_representation)
        if int(item["domain1_score"]) >= high_threshold
    ]
    high_centroid = val_mat[high_val].mean(axis=0) if high_val else centroid
    scored = []
    for idx, item in enumerate(candidate_items):
        score = int(item["domain1_score"])
        band = band_for(score, score_min, score_max)
        vec = cand_mat[idx]
        val_cov = float(np.dot(vec, centroid))
        high_cov = float(np.dot(vec, high_centroid)) if score >= high_threshold else 0.0
        length_pen = token_penalty * (token_len(item["essay_text"]) / 400.0)
        total = val_cov + 0.5 * high_cov - length_pen
        scored.append(
            {
                "candidate_index": idx,
                "item": item,
                "essay_id": int(item["essay_id"]),
                "gold_score": score,
                "band": band,
                "selection_score": float(total),
                "selection_parts": {
                    "validation_hidden_coverage_score": val_cov,
                    "high_tail_coverage_score": high_cov,
                    "token_cost_penalty": length_pen,
                },
                "representation_mode": mode,
            }
        )
    scored.sort(key=lambda x: (-float(x["selection_score"]), int(x["gold_score"]), int(x["essay_id"])))
    return candidate_items, scored, mode, ["validation_representation_coverage", "high_tail_coverage", mode]


def _band_quota(k: int, available_bands: Sequence[str]) -> Dict[str, int]:
    bands = [b for b in ["low", "mid", "high"] if b in set(available_bands)]
    if not bands or k <= 0:
        return {}
    base = k // len(bands)
    rem = k % len(bands)
    quotas = {band: base for band in bands}
    for band in bands[:rem]:
        quotas[band] += 1
    return quotas


def _minmax_normalize(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if abs(hi - lo) < 1e-12:
        return [1.0 for _ in values]
    return [(float(v) - lo) / (hi - lo) for v in values]


def _lexical_retrieval_rows(train: Sequence[Dict], val: Sequence[Dict]) -> List[Dict[str, Any]]:
    val_terms = Counter()
    for item in val:
        val_terms.update(tokenize_simple(item["essay_text"]))
    rows = []
    for item in train:
        terms = tokenize_simple(item["essay_text"])
        overlap = sum(val_terms[t] for t in terms)
        length_pen = 0.0005 * token_len(item["essay_text"])
        rows.append(
            {
                "item": item,
                "essay_id": int(item["essay_id"]),
                "gold_score": int(item["domain1_score"]),
                "retrieval_score": float(overlap - length_pen),
            }
        )
    rows.sort(key=lambda x: (-float(x["retrieval_score"]), int(x["gold_score"]), int(x["essay_id"])))
    return rows


def _text_jaccard(a: str, b: str) -> float:
    toks_a = tokenize_simple(a)
    toks_b = tokenize_simple(b)
    if not toks_a and not toks_b:
        return 0.0
    return len(toks_a & toks_b) / max(1, len(toks_a | toks_b))


def retrieval_grounded_stratified_rep_anchors(
    train: Sequence[Dict],
    val: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    out_dir: Path,
    variant: str = "v2",
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]]]:
    if variant == "no_rep":
        rg_cfg = config.get("anchor_budget", {}).get(
            "retrieval_grounded_no_rep",
            config.get("anchor_budget", {}).get(
                "retrieval_grounded_rep_v21",
                config.get("anchor_budget", {}).get("retrieval_grounded_rep", {}),
            ),
        )
        default_retrieval_weight = 0.8
        default_representation_weight = 0.0
        default_fallback_margin = 0.05
        default_max_rep_replacements = 0
        reason_prefix = "retrieval_grounded_no_rep"
        method_has_representation = False
    elif variant == "v21":
        rg_cfg = config.get("anchor_budget", {}).get(
            "retrieval_grounded_rep_v21",
            config.get("anchor_budget", {}).get("retrieval_grounded_rep", {}),
        )
        default_retrieval_weight = 0.8
        default_representation_weight = 0.2
        default_fallback_margin = 0.05
        default_max_rep_replacements = min(3, max(0, k))
        reason_prefix = "retrieval_grounded_rep_v21"
        method_has_representation = True
    else:
        rg_cfg = config.get("anchor_budget", {}).get("retrieval_grounded_rep", {})
        default_retrieval_weight = 0.6
        default_representation_weight = 0.4
        default_fallback_margin = 0.03
        default_max_rep_replacements = max(0, k)
        reason_prefix = "retrieval_grounded_rep"
        method_has_representation = True
    rep_cfg = config.get("anchor_budget", {}).get("representation", {})
    mode = str(rep_cfg.get("mode", "tfidf"))
    per_slot_top_n = max(1, int(rg_cfg.get("per_slot_top_n", rg_cfg.get("per_band_top_n", 5))))
    retrieval_weight = float(rg_cfg.get("retrieval_weight", default_retrieval_weight))
    representation_weight = float(rg_cfg.get("representation_weight", default_representation_weight))
    coverage_bonus = float(rg_cfg.get("coverage_bonus", 0.1))
    redundancy_weight = float(rg_cfg.get("redundancy_weight", 0.2))
    token_weight = float(rg_cfg.get("token_weight", rep_cfg.get("token_cost_penalty", 0.02)))
    fallback_margin = float(rg_cfg.get("fallback_margin", rg_cfg.get("fallback_epsilon", default_fallback_margin)))
    max_rep_replacements = max(0, int(rg_cfg.get("max_rep_replacements", default_max_rep_replacements)))

    if k <= 0 or not train:
        return [], []

    retrieval_rows = _lexical_retrieval_rows(train, val)
    by_slot: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for global_rank, row in enumerate(retrieval_rows, start=1):
        band = band_for(int(row["gold_score"]), score_min, score_max)
        slot = score_slot_for(int(row["gold_score"]), score_min, score_max)
        row = dict(row)
        row["band"] = band
        row["score_slot"] = slot
        row["retrieval_global_rank"] = global_rank
        by_slot[slot].append(row)

    retrieval_candidates: List[Dict[str, Any]] = []
    for slot in ["low_tail", "lower_mid", "median", "upper_mid", "high_tail", "max_or_top"]:
        for rank, row in enumerate(by_slot.get(slot, [])[:per_slot_top_n], start=1):
            row = dict(row)
            row["retrieval_rank"] = rank
            retrieval_candidates.append(row)
    if not retrieval_candidates:
        return [], []

    candidate_items = [row["item"] for row in retrieval_candidates]
    if not method_has_representation:
        rep_scores = [0.0 for _ in retrieval_candidates]
    elif mode == "local_hidden" and backend is not None:
        val_sample = list(val[: int(rep_cfg.get("max_val_representations", 32))])
        val_embs = [
            backend.encode_scoring_context(
                instruction=instruction,
                static_exemplars=[],
                essay_text=item["essay_text"],
                score_min=score_min,
                score_max=score_max,
                representation_target="Encode the validation essay for anchor coverage.",
            ).numpy()
            for item in val_sample
        ]
        cand_embs = [
            backend.encode_scoring_context(
                instruction=instruction,
                static_exemplars=[],
                essay_text=item["essay_text"],
                score_min=score_min,
                score_max=score_max,
                known_score=int(item["domain1_score"]),
                representation_target="Encode this retrieval candidate reference essay for anchor selection.",
            ).numpy()
            for item in candidate_items
        ]
        cand_mat = np.vstack(cand_embs)
        val_mat = np.vstack(val_embs) if val_embs else np.zeros((1, cand_mat.shape[1]))
    else:
        all_items = list(candidate_items) + list(val)
        mat, _ = tfidf_vectors(all_items)
        cand_mat = mat[: len(candidate_items)]
        val_mat = mat[len(candidate_items):]

    if method_has_representation:
        centroid = val_mat.mean(axis=0)
        rep_scores = [float(np.dot(cand_mat[i], centroid)) for i in range(len(retrieval_candidates))]
    for idx, row in enumerate(retrieval_candidates):
        row["candidate_index"] = idx
        row["representation_score"] = rep_scores[idx]
        row["retrieval_candidate_ids_in_slot"] = [
            int(x["essay_id"]) for x in by_slot.get(str(row["score_slot"]), [])[:per_slot_top_n]
        ]
        row["retrieval_candidate_ids_in_band"] = row["retrieval_candidate_ids_in_slot"]

    for slot in ["low_tail", "lower_mid", "median", "upper_mid", "high_tail", "max_or_top"]:
        rows = [row for row in retrieval_candidates if row["score_slot"] == slot]
        retrieval_norms = _minmax_normalize([float(row["retrieval_score"]) for row in rows])
        rep_norms = (
            _minmax_normalize([float(row["representation_score"]) for row in rows])
            if method_has_representation
            else [0.0 for _ in rows]
        )
        for row, retrieval_norm, rep_norm in zip(rows, retrieval_norms, rep_norms):
            row["normalized_retrieval_score"] = float(retrieval_norm)
            row["normalized_representation_score"] = float(rep_norm)

    quotas = score_slot_quota(k, [slot for slot, rows in by_slot.items() if rows])
    selected: List[Dict[str, Any]] = []
    used_ids: set[int] = set()
    trace: List[Dict[str, Any]] = []
    rep_replacements_used = 0

    for slot in ["low_tail", "lower_mid", "median", "upper_mid", "high_tail", "max_or_top"]:
        quota = quotas.get(slot, 0)
        for _ in range(quota):
            pool = [
                row for row in retrieval_candidates
                if row["score_slot"] == slot and int(row["essay_id"]) not in used_ids
            ]
            if not pool:
                break

            top_retrieval = sorted(
                pool,
                key=lambda x: (int(x["retrieval_rank"]), -float(x["retrieval_score"]), int(x["essay_id"])),
            )[0]
            scored_pool = []
            for row in pool:
                redundancy = 0.0
                if selected:
                    redundancy = max(
                        _text_jaccard(str(row["item"]["essay_text"]), str(prev["item"]["essay_text"]))
                        for prev in selected
                    )
                token_penalty = token_weight * (token_len(row["item"]["essay_text"]) / 400.0)
                band_coverage_bonus = coverage_bonus if not any(x["score_slot"] == slot for x in selected) else 0.0
                combined = (
                    retrieval_weight * float(row.get("normalized_retrieval_score", 0.0))
                    + representation_weight * float(row.get("normalized_representation_score", 0.0))
                    + band_coverage_bonus
                    - redundancy_weight * redundancy
                    - token_penalty
                )
                scored = dict(row)
                scored["redundancy_score"] = float(redundancy)
                scored["token_cost_penalty"] = float(token_penalty)
                scored["coverage_bonus"] = float(band_coverage_bonus)
                scored["combined_score"] = float(combined)
                scored_pool.append(scored)

            best_combined = sorted(
                scored_pool,
                key=lambda x: (-float(x["combined_score"]), int(x["retrieval_rank"]), int(x["essay_id"])),
            )[0]
            top_retrieval_scored = next(x for x in scored_pool if int(x["essay_id"]) == int(top_retrieval["essay_id"]))
            use_retrieval_fallback = False
            fallback_reason = ""
            margin_to_retrieval_top = float(best_combined["combined_score"]) - float(top_retrieval_scored["combined_score"])
            selected_by_rep = method_has_representation and int(best_combined["essay_id"]) != int(top_retrieval_scored["essay_id"])
            replacement_index = 0
            selected_reason = f"{reason_prefix}: retrieval-first selection"
            if int(best_combined["essay_id"]) != int(top_retrieval_scored["essay_id"]):
                if margin_to_retrieval_top <= fallback_margin:
                    best_combined = top_retrieval_scored
                    use_retrieval_fallback = True
                    selected_by_rep = False
                    fallback_reason = "small_rerank_margin" if method_has_representation else "small_combined_margin_no_rep"
                    replacement_index = 0
                    selected_reason = f"{reason_prefix}: fallback to retrieval top because rerank margin was small"
                elif method_has_representation and rep_replacements_used >= max_rep_replacements:
                    best_combined = top_retrieval_scored
                    use_retrieval_fallback = True
                    selected_by_rep = False
                    fallback_reason = "max_rep_replacements_reached"
                    replacement_index = 0
                    selected_reason = f"{reason_prefix}: fallback to retrieval top because replacement cap was reached"
                else:
                    rep_replacements_used += 1
                    replacement_index = rep_replacements_used
                    selected_reason = f"{reason_prefix}: representation rerank within retrieval top-n"

            selected.append(best_combined)
            used_ids.add(int(best_combined["essay_id"]))
            trace.append(
                {
                    "step": len(trace) + 1,
                    "anchor_id": int(best_combined["essay_id"]),
                    "essay_id": int(best_combined["essay_id"]),
                    "score": int(best_combined["gold_score"]),
                    "gold_score": int(best_combined["gold_score"]),
                    "band": best_combined["band"],
                    "score_band": best_combined["band"],
                    "score_slot": best_combined["score_slot"],
                    "requested_band": best_combined["band"],
                    "requested_slot": slot,
                    "band_quota": quota,
                    "slot_quota": quota,
                    "retrieval_rank": int(best_combined["retrieval_rank"]),
                    "retrieval_score": float(best_combined["retrieval_score"]),
                    "representation_score": float(best_combined["representation_score"]),
                    "combined_score": float(best_combined["combined_score"]),
                    "redundancy_score": float(best_combined["redundancy_score"]),
                    "token_length": token_len(best_combined["item"]["essay_text"]),
                    "selected_reason": selected_reason,
                    "selected_by_rep_rerank": selected_by_rep,
                    "whether_selected_by_rep_rerank": selected_by_rep,
                    "fallback_to_retrieval": use_retrieval_fallback,
                    "whether_fallback_to_retrieval": use_retrieval_fallback,
                    "fallback_reason": fallback_reason,
                    "replacement_index": replacement_index,
                    "num_rep_replacements": rep_replacements_used,
                    "max_rep_replacements": max_rep_replacements,
                    "margin_to_retrieval_top": margin_to_retrieval_top,
                    "fallback_margin": fallback_margin,
                    "retrieval_weight": retrieval_weight,
                    "representation_weight": representation_weight,
                    "method_has_representation": method_has_representation,
                    "retrieval_candidate_ids_in_band": best_combined["retrieval_candidate_ids_in_band"],
                    "retrieval_candidate_ids_in_slot": best_combined["retrieval_candidate_ids_in_slot"],
                    "selection_parts": {
                        "normalized_retrieval_score": float(best_combined.get("normalized_retrieval_score", 0.0)),
                        "normalized_representation_score": float(best_combined.get("normalized_representation_score", 0.0)),
                        "coverage_bonus": float(best_combined["coverage_bonus"]),
                        "redundancy_penalty": float(best_combined["redundancy_score"]),
                        "token_cost_penalty": float(best_combined["token_cost_penalty"]),
                    },
                    "representation_mode": mode,
                }
            )
            if len(selected) >= k:
                break
        if len(selected) >= k:
            break

    if len(selected) < min(k, len(retrieval_candidates)):
        for row in retrieval_candidates:
            if int(row["essay_id"]) in used_ids:
                continue
            selected.append(row)
            used_ids.add(int(row["essay_id"]))
            trace.append(
                {
                    "step": len(trace) + 1,
                    "anchor_id": int(row["essay_id"]),
                    "essay_id": int(row["essay_id"]),
                    "score": int(row["gold_score"]),
                    "gold_score": int(row["gold_score"]),
                    "band": row["band"],
                    "score_band": row["band"],
                    "score_slot": row["score_slot"],
                    "requested_band": "fallback_any_band",
                    "requested_slot": "fallback_any_slot",
                    "band_quota": quotas,
                    "slot_quota": quotas,
                    "retrieval_rank": int(row["retrieval_rank"]),
                    "retrieval_score": float(row["retrieval_score"]),
                    "representation_score": float(row["representation_score"]),
                    "combined_score": float(row.get("combined_score", row["retrieval_score"])),
                    "redundancy_score": 0.0,
                    "token_length": token_len(row["item"]["essay_text"]),
                    "selected_reason": f"{reason_prefix}: fallback fill after quota underflow",
                    "selected_by_rep_rerank": False,
                    "whether_selected_by_rep_rerank": False,
                    "fallback_to_retrieval": True,
                    "whether_fallback_to_retrieval": True,
                    "replacement_index": 0,
                    "num_rep_replacements": rep_replacements_used,
                    "max_rep_replacements": max_rep_replacements,
                    "margin_to_retrieval_top": 0.0,
                    "fallback_margin": fallback_margin,
                    "retrieval_weight": retrieval_weight,
                    "representation_weight": representation_weight,
                    "method_has_representation": method_has_representation,
                    "retrieval_candidate_ids_in_band": row["retrieval_candidate_ids_in_band"],
                    "retrieval_candidate_ids_in_slot": row["retrieval_candidate_ids_in_slot"],
                    "selection_parts": {},
                    "representation_mode": mode,
                    "fallback_reason": "quota underfilled because one or more score bands lacked retrieval candidates",
                }
            )
            if len(selected) >= k:
                break

    anchors = [
        AnchorRecord(
            essay_id=int(row["item"]["essay_id"]),
            gold_score=int(row["item"]["domain1_score"]),
            prompt_id=0,
            token_length=token_len(row["item"]["essay_text"]),
            source_split="train",
            selection_score=float(row.get("combined_score", row.get("retrieval_score", 0.0))),
            selection_reason=f"{reason_prefix}_stratified:{mode}",
            essay_text=row["item"]["essay_text"],
        )
        for row in selected[:k]
    ]
    return anchors, trace


def retrieval_grounded_stratified_rep_anchors_v21(
    train: Sequence[Dict],
    val: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    out_dir: Path,
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]]]:
    return retrieval_grounded_stratified_rep_anchors(
        train, val, k, score_min, score_max, config, instruction, backend, out_dir, variant="v21"
    )


def retrieval_grounded_no_rep_anchors(
    train: Sequence[Dict],
    val: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    out_dir: Path,
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]]]:
    return retrieval_grounded_stratified_rep_anchors(
        train, val, k, score_min, score_max, config, instruction, backend, out_dir, variant="no_rep"
    )


def stability_retrieval_artifacts(
    train: Sequence[Dict],
    val: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    out_dir: Path,
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    del instruction, backend
    cfg = config.get("anchor_budget", {}).get("stability_retrieval", {})
    stability_rows, stability_trace = estimate_anchor_stability(
        train,
        val,
        k=int(k),
        score_min=score_min,
        score_max=score_max,
        n_bootstrap=int(cfg.get("n_bootstrap", 8)),
        sample_ratio=float(cfg.get("sample_ratio", 0.75)),
        seed=int(cfg.get("seed", config.get("debug", {}).get("seed", 42))),
        per_band_top_n=int(cfg.get("per_slot_top_n", cfg.get("per_band_top_n", 8))),
        rank_variance_weight=float(cfg.get("rank_variance_weight", 0.10)),
        redundancy_weight=float(cfg.get("redundancy_weight", 0.15)),
    )
    selected_rows, selection_trace = select_stable_anchor_rows(
        train,
        stability_rows,
        k=int(k),
        score_min=score_min,
        score_max=score_max,
        token_weight=float(cfg.get("token_weight", config.get("anchor_budget", {}).get("representation", {}).get("token_cost_penalty", 0.02))),
        redundancy_weight=float(cfg.get("selection_redundancy_weight", 0.20)),
        tail_coverage_enabled=bool(cfg.get("tail_coverage_enabled", False)),
        min_top_score_anchors=int(cfg.get("min_top_score_anchors", 0)),
        top_score_margin=int(cfg.get("top_score_margin", 0)),
    )
    by_id = {int(item["essay_id"]): item for item in train}
    anchors: List[AnchorRecord] = []
    prompt_metadata_enabled = bool(cfg.get("prompt_metadata_enabled", True))
    for row in selected_rows:
        item = by_id[int(row["essay_id"])]
        anchors.append(
            AnchorRecord(
                essay_id=int(item["essay_id"]),
                gold_score=int(item["domain1_score"]),
                prompt_id=0,
                token_length=token_len(item["essay_text"]),
                source_split="train",
                selection_score=float(row["stability_score"]),
                selection_reason="stability_retrieval:bootstrap",
                essay_text=item["essay_text"],
            )
        )
    return anchors, selection_trace, stability_rows, stability_trace


def stability_retrieval_anchors(
    train: Sequence[Dict],
    val: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    out_dir: Path,
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]]]:
    anchors, selection_trace, stability_rows, stability_trace = stability_retrieval_artifacts(
        train, val, k, score_min, score_max, config, instruction, backend, out_dir
    )
    write_csv(out_dir / "anchor_stability_scores.csv", stability_rows)
    write_jsonl(out_dir / "stability_trace.jsonl", stability_trace)
    return anchors, selection_trace


def sisa_anchors(
    train: Sequence[Dict],
    val_diag: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    out_dir: Path,
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]]]:
    cfg = config.get("anchor_budget", {}).get("sisa", {})
    stability_cfg = config.get("anchor_budget", {}).get("stability_retrieval", {})
    stability_rows, stability_trace = estimate_anchor_stability(
        train,
        val_diag,
        k=int(k),
        score_min=score_min,
        score_max=score_max,
        n_bootstrap=int(stability_cfg.get("n_bootstrap", 8)),
        sample_ratio=float(stability_cfg.get("sample_ratio", 0.75)),
        seed=int(stability_cfg.get("seed", config.get("debug", {}).get("seed", 42))),
        per_band_top_n=int(stability_cfg.get("per_slot_top_n", stability_cfg.get("per_band_top_n", 8))),
        rank_variance_weight=float(stability_cfg.get("rank_variance_weight", 0.10)),
        redundancy_weight=float(stability_cfg.get("redundancy_weight", 0.15)),
    )
    write_csv(out_dir / "anchor_stability_scores.csv", stability_rows)
    write_jsonl(out_dir / "stability_trace.jsonl", stability_trace)
    initial_rows, initial_trace = select_stable_anchor_rows(
        train,
        stability_rows,
        k=int(k),
        score_min=score_min,
        score_max=score_max,
        token_weight=float(stability_cfg.get("token_weight", config.get("anchor_budget", {}).get("representation", {}).get("token_cost_penalty", 0.02))),
        redundancy_weight=float(stability_cfg.get("selection_redundancy_weight", 0.20)),
        tail_coverage_enabled=bool(stability_cfg.get("tail_coverage_enabled", True)),
        min_top_score_anchors=int(stability_cfg.get("min_top_score_anchors", 1)),
        top_score_margin=int(stability_cfg.get("top_score_margin", 1)),
    )
    by_id = {int(item["essay_id"]): item for item in train}

    def rows_to_records(rows: Sequence[Dict[str, Any]], reason: str) -> List[AnchorRecord]:
        records = []
        for row in rows:
            item = by_id[int(row["essay_id"])]
            records.append(
                AnchorRecord(
                    essay_id=int(item["essay_id"]),
                    gold_score=int(item["domain1_score"]),
                    prompt_id=0,
                    token_length=token_len(item["essay_text"]),
                    source_split="train",
                    selection_score=float(row.get("combined_score", row.get("stability_score", 0.0)) or 0.0),
                    selection_reason=reason,
                    essay_text=item["essay_text"],
                )
            )
        return records

    initial_records = rows_to_records(initial_rows, "sisa:initial_stability_parent")
    initial_anchor_dicts = [anchor_record_to_bapr(record) for record in initial_records]
    write_json(
        out_dir / "sisa_initial_anchor_bank.json",
        {
            "method": "sisa_initial_stability_parent",
            "anchor_ids": [record.essay_id for record in initial_records],
            "anchor_scores": [record.gold_score for record in initial_records],
            "selection_trace_path": str(out_dir / "sisa_initial_selection_trace.jsonl"),
        },
    )
    write_jsonl(out_dir / "sisa_initial_selection_trace.jsonl", initial_trace)

    loo_rows: List[Dict[str, Any]] = []
    if bool(cfg.get("loo_parent_selection_enabled", True)) and initial_records:
        diag_rows, _ = score_items(backend, val_diag, instruction, initial_records, score_min, score_max)
        loo_rows, _ = compute_bapr_si_loo_attribution(
            backend=backend,
            val_diag=val_diag,
            diag_rows=diag_rows,
            instruction=instruction,
            parent_records=initial_records,
            parent_anchors=initial_anchor_dicts,
            proxy_influence_rows=[],
            score_min=score_min,
            score_max=score_max,
            config={
                **config,
                "bapr": {
                    **config.get("bapr", {}),
                    "influence": {
                        **config.get("bapr", {}).get("influence", {}),
                        "loo_attribution_enabled": True,
                        "loo_max_anchors": int(cfg.get("loo_max_anchors", len(initial_records))),
                        "loo_max_items": int(cfg.get("loo_max_items", len(val_diag))),
                    },
                },
            },
        )
    write_csv(out_dir / "sisa_loo_influence_scores.csv", loo_rows)

    selected_rows, trace = select_sisa_anchor_rows(
        train,
        stability_rows,
        loo_rows,
        k=int(k),
        score_min=score_min,
        score_max=score_max,
        stability_weight=float(cfg.get("stability_weight", 0.45)),
        retrieval_weight=float(cfg.get("retrieval_weight", 0.25)),
        influence_weight=float(cfg.get("influence_weight", 0.20)),
        redundancy_weight=float(cfg.get("redundancy_weight", 0.20)),
        token_weight=float(cfg.get("token_weight", stability_cfg.get("token_weight", 0.02))),
        tail_coverage_enabled=bool(cfg.get("tail_coverage_enabled", True)),
        min_top_score_anchors=int(cfg.get("min_top_score_anchors", stability_cfg.get("min_top_score_anchors", 1))),
        top_score_margin=int(cfg.get("top_score_margin", stability_cfg.get("top_score_margin", 1))),
    )
    anchors = rows_to_records(selected_rows, "sisa:stability_influence_scale_aware")
    return anchors, trace


def coverage_first_sisa_anchors(
    train: Sequence[Dict],
    val_diag: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    out_dir: Path,
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]]]:
    cfg = config.get("anchor_budget", {}).get("coverage_first_sisa", {})
    stability_cfg = config.get("anchor_budget", {}).get("stability_retrieval", {})
    stability_rows, stability_trace = estimate_anchor_stability(
        train,
        val_diag,
        k=int(k),
        score_min=score_min,
        score_max=score_max,
        n_bootstrap=int(stability_cfg.get("n_bootstrap", 8)),
        sample_ratio=float(stability_cfg.get("sample_ratio", 0.75)),
        seed=int(stability_cfg.get("seed", config.get("debug", {}).get("seed", 42))),
        per_band_top_n=int(stability_cfg.get("per_slot_top_n", stability_cfg.get("per_band_top_n", 8))),
        rank_variance_weight=float(stability_cfg.get("rank_variance_weight", 0.10)),
        redundancy_weight=float(stability_cfg.get("redundancy_weight", 0.15)),
    )
    write_csv(out_dir / "anchor_stability_scores.csv", stability_rows)
    write_jsonl(out_dir / "stability_trace.jsonl", stability_trace)
    supported_scores = sorted(
        {
            int(item["domain1_score"])
            for item in list(train) + list(val_diag)
            if score_min <= int(item["domain1_score"]) <= score_max
        }
    )
    by_id = {int(item["essay_id"]): item for item in train}

    def rows_to_records(rows: Sequence[Dict[str, Any]], reason: str) -> List[AnchorRecord]:
        records: List[AnchorRecord] = []
        for row in rows:
            item = by_id[int(row["essay_id"])]
            records.append(
                AnchorRecord(
                    essay_id=int(item["essay_id"]),
                    gold_score=int(item["domain1_score"]),
                    prompt_id=0,
                    token_length=token_len(item["essay_text"]),
                    source_split="train",
                    selection_score=float(row.get("combined_score", row.get("stability_score", 0.0)) or 0.0),
                    selection_reason=reason,
                    essay_text=item["essay_text"],
                )
            )
        return records

    initial_rows, initial_trace = select_coverage_first_sisa_anchor_rows(
        train,
        stability_rows,
        [],
        k=int(k),
        score_min=score_min,
        score_max=score_max,
        supported_scores=supported_scores,
        ladder_strategy=str(cfg.get("target_ladder_strategy", "auto")),
        candidate_pool_per_score=int(cfg.get("candidate_pool_per_score", 8)),
        retrieval_weight=float(cfg.get("retrieval_weight", 0.45)),
        stability_weight=float(cfg.get("stability_weight", 0.25)),
        influence_weight=0.0,
        diversity_weight=float(cfg.get("diversity_weight", 0.08)),
        token_weight=float(cfg.get("token_weight", 0.02)),
    )
    initial_records = rows_to_records(initial_rows, "coverage_first_sisa:initial_no_loo_parent")
    write_json(
        out_dir / "coverage_first_sisa_initial_anchor_bank.json",
        {
            "method": "coverage_first_sisa_initial_no_loo_parent",
            "anchor_ids": [record.essay_id for record in initial_records],
            "anchor_scores": [record.gold_score for record in initial_records],
            "target_score_ladder": initial_trace[0].get("target_score_ladder", []) if initial_trace else [],
            "selection_trace_path": str(out_dir / "coverage_first_sisa_initial_selection_trace.jsonl"),
        },
    )
    write_jsonl(out_dir / "coverage_first_sisa_initial_selection_trace.jsonl", initial_trace)

    loo_rows: List[Dict[str, Any]] = []
    if bool(cfg.get("loo_enabled", True)) and initial_records:
        initial_anchor_dicts = [anchor_record_to_bapr(record) for record in initial_records]
        diag_rows, _ = score_items(backend, val_diag, instruction, initial_records, score_min, score_max)
        loo_rows, _ = compute_bapr_si_loo_attribution(
            backend=backend,
            val_diag=val_diag,
            diag_rows=diag_rows,
            instruction=instruction,
            parent_records=initial_records,
            parent_anchors=initial_anchor_dicts,
            proxy_influence_rows=[],
            score_min=score_min,
            score_max=score_max,
            config={
                **config,
                "bapr": {
                    **config.get("bapr", {}),
                    "influence": {
                        **config.get("bapr", {}).get("influence", {}),
                        "loo_attribution_enabled": True,
                        "loo_max_anchors": int(cfg.get("loo_max_anchors", len(initial_records))),
                        "loo_max_items": int(cfg.get("loo_max_items", len(val_diag))),
                    },
                },
            },
        )
    write_csv(out_dir / "coverage_first_sisa_loo_influence_scores.csv", loo_rows)

    selected_rows, trace = select_coverage_first_sisa_anchor_rows(
        train,
        stability_rows,
        loo_rows,
        k=int(k),
        score_min=score_min,
        score_max=score_max,
        supported_scores=supported_scores,
        ladder_strategy=str(cfg.get("target_ladder_strategy", "auto")),
        candidate_pool_per_score=int(cfg.get("candidate_pool_per_score", 8)),
        retrieval_weight=float(cfg.get("retrieval_weight", 0.45)),
        stability_weight=float(cfg.get("stability_weight", 0.25)),
        influence_weight=float(cfg.get("influence_weight", 0.20)),
        diversity_weight=float(cfg.get("diversity_weight", 0.08)),
        token_weight=float(cfg.get("token_weight", 0.02)),
    )
    anchors = rows_to_records(selected_rows, "coverage_first_sisa:scale_ladder_local_stability_influence")
    return anchors, trace


def ordinal_anchor_graph_anchors(
    train: Sequence[Dict],
    val_diag: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    out_dir: Path,
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]]]:
    """Build a boundary-aware ordinal anchor graph and select budgeted anchors.

    OAG uses V_diag only to estimate boundary unreliability. V_sel/test never
    enter graph construction, anchor allocation, or anchor selection.
    """

    cfg = config.get("anchor_budget", {}).get("ordinal_anchor_graph", {})
    stability_cfg = config.get("anchor_budget", {}).get("stability_retrieval", {})
    graph = build_ordinal_score_graph(train, score_min=score_min, score_max=score_max)

    baseline_method = str(cfg.get("diagnostic_parent", "no_anchor"))
    if baseline_method == "retrieval_k_anchor":
        diag_anchors = retrieval_anchors(train, val_diag, int(cfg.get("diagnostic_parent_k", min(k, 9))), score_min, score_max)
    elif baseline_method == "scale_ladder_k_anchor":
        diag_anchors, _ = scale_ladder_anchors(train, int(cfg.get("diagnostic_parent_k", min(k, 9))), score_min, score_max, int(config.get("debug", {}).get("seed", 42)))
    else:
        diag_anchors = []
    diag_rows, diag_usage = score_items(backend, val_diag, instruction, diag_anchors, score_min, score_max)
    boundary_rows = estimate_boundary_unreliability(
        graph,
        diag_rows,
        n_bootstrap=int(cfg.get("boundary_bootstrap", 5)),
        seed=int(cfg.get("seed", config.get("debug", {}).get("seed", 42))),
    )
    allocation_rows = allocate_boundary_budget(
        graph,
        boundary_rows,
        k=int(k),
        allocation_policy=str(cfg.get("allocation_policy", "unreliability")),
        seed=int(cfg.get("allocation_seed", cfg.get("seed", config.get("debug", {}).get("seed", 42)))),
    )
    stability_rows, stability_trace = estimate_anchor_stability(
        train,
        val_diag,
        k=int(k),
        score_min=score_min,
        score_max=score_max,
        n_bootstrap=int(stability_cfg.get("n_bootstrap", 8)),
        sample_ratio=float(stability_cfg.get("sample_ratio", 0.75)),
        seed=int(stability_cfg.get("seed", config.get("debug", {}).get("seed", 42))),
        per_band_top_n=int(stability_cfg.get("per_slot_top_n", stability_cfg.get("per_band_top_n", 8))),
        rank_variance_weight=float(stability_cfg.get("rank_variance_weight", 0.10)),
        redundancy_weight=float(stability_cfg.get("redundancy_weight", 0.15)),
    )
    selected_rows, trace = select_oag_anchor_rows(
        train,
        val_diag,
        allocation_rows,
        stability_rows,
        k=int(k),
        score_min=score_min,
        score_max=score_max,
        candidate_pool_per_node=int(cfg.get("candidate_pool_per_node", 8)),
        retrieval_weight=float(cfg.get("retrieval_weight", 0.55)),
        stability_weight=float(cfg.get("stability_weight", 0.20)),
        boundary_weight=float(cfg.get("boundary_weight", 0.15)),
        diversity_weight=float(cfg.get("diversity_weight", 0.08)),
        token_weight=float(cfg.get("token_weight", 0.02)),
        local_selection_policy=str(cfg.get("local_selection_policy", "weighted_local")),
        anchor_order_policy=str(cfg.get("anchor_order_policy", "allocation_order")),
        seed=int(cfg.get("seed", config.get("debug", {}).get("seed", 42))),
        max_fallback_abs_gap=(
            int(cfg["max_fallback_abs_gap"])
            if cfg.get("max_fallback_abs_gap") is not None
            else None
        ),
    )
    by_id = {int(item["essay_id"]): item for item in train}
    anchors: List[AnchorRecord] = []
    prompt_metadata_enabled = bool(cfg.get("prompt_metadata_enabled", True))
    for row in selected_rows:
        item = by_id[int(row["essay_id"])]
        anchors.append(
            AnchorRecord(
                essay_id=int(item["essay_id"]),
                gold_score=int(item["domain1_score"]),
                prompt_id=0,
                token_length=token_len(item["essay_text"]),
                source_split="train",
                selection_score=float(row.get("combined_score", row.get("retrieval_score", 0.0)) or 0.0),
                selection_reason="oag:boundary_allocated_anchor",
                essay_text=item["essay_text"],
                graph_role=f"OAG {row.get('role', 'anchor')} target={row.get('target_score')}" if prompt_metadata_enabled else None,
                graph_target_score=int(row["target_score"]) if prompt_metadata_enabled and row.get("target_score") is not None else None,
                graph_edge_id=str(row.get("edge_id")) if prompt_metadata_enabled and row.get("edge_id") else None,
                graph_unreliability_score=float(row.get("boundary_unreliability_score", 0.0) or 0.0) if prompt_metadata_enabled else None,
            )
        )

    instruction_patch = compile_boundary_instruction_patch(
        graph,
        boundary_rows,
        allocation_rows,
        trace,
        max_boundary_rules=int(cfg.get("max_instruction_boundary_rules", 4)),
    )
    protocol_text = compile_oag_protocol(
        instruction,
        graph,
        allocation_rows,
        trace,
        mode=str(cfg.get("protocol_mode", "graph_verbose")),
        boundary_rows=boundary_rows,
        instruction_patch=instruction_patch,
    )
    write_json(out_dir / "ordinal_anchor_graph.json", graph)
    write_csv(out_dir / "boundary_unreliability.csv", boundary_rows)
    write_csv(out_dir / "boundary_budget_allocation.csv", allocation_rows)
    write_json(out_dir / "oag_instruction_patch.json", instruction_patch)
    write_jsonl(out_dir / "oag_anchor_selection_trace.jsonl", trace)
    write_csv(out_dir / "anchor_stability_scores.csv", stability_rows)
    write_jsonl(out_dir / "stability_trace.jsonl", stability_trace)
    write_json(
        out_dir / "oag_diagnostic_parent.json",
        {
            "diagnostic_parent": baseline_method,
            "diagnostic_parent_anchor_ids": [int(anchor.essay_id) for anchor in diag_anchors],
            "diagnostic_val_ids": [int(row["essay_id"]) for row in val_diag],
            "diagnostic_usage": diag_usage,
        },
    )
    (out_dir / "oag_protocol.txt").write_text(protocol_text, encoding="utf-8")
    return anchors, trace


def stratified_rep_guided_anchors(
    train: Sequence[Dict],
    val: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    out_dir: Path,
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]]]:
    _, scored, mode, _ = _representation_candidate_scores(
        train, val, score_min, score_max, config, instruction, backend
    )
    if not scored or k <= 0:
        return [], []
    by_band: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in scored:
        by_band[str(row["band"])].append(row)
    quotas = _band_quota(k, [band for band, rows in by_band.items() if rows])
    selected: List[Dict[str, Any]] = []
    used_ids: set[int] = set()
    trace: List[Dict[str, Any]] = []

    for band in ["low", "mid", "high"]:
        quota = quotas.get(band, 0)
        for row in by_band.get(band, [])[:quota]:
            if int(row["essay_id"]) in used_ids:
                continue
            selected.append(row)
            used_ids.add(int(row["essay_id"]))
            trace.append(
                {
                    "step": len(trace) + 1,
                    "essay_id": int(row["essay_id"]),
                    "gold_score": int(row["gold_score"]),
                    "score_band": band,
                    "requested_band": band,
                    "band_quota": quota,
                    "fallback_reason": "",
                    "selection_score": float(row["selection_score"]),
                    "selection_parts": row["selection_parts"],
                    "representation_mode": mode,
                }
            )
            if len(selected) >= k:
                break
        if len(selected) >= k:
            break

    if len(selected) < k:
        for row in scored:
            if int(row["essay_id"]) in used_ids:
                continue
            selected.append(row)
            used_ids.add(int(row["essay_id"]))
            trace.append(
                {
                    "step": len(trace) + 1,
                    "essay_id": int(row["essay_id"]),
                    "gold_score": int(row["gold_score"]),
                    "score_band": row["band"],
                    "requested_band": "fallback_any_band",
                    "band_quota": quotas,
                    "fallback_reason": "quota underfilled because one or more score bands lacked available candidates",
                    "selection_score": float(row["selection_score"]),
                    "selection_parts": row["selection_parts"],
                    "representation_mode": mode,
                }
            )
            if len(selected) >= k:
                break

    anchors = []
    for row in selected[:k]:
        item = row["item"]
        anchors.append(
            AnchorRecord(
                essay_id=int(item["essay_id"]),
                gold_score=int(item["domain1_score"]),
                prompt_id=0,
                token_length=token_len(item["essay_text"]),
                source_split="train",
                selection_score=float(row["selection_score"]),
                selection_reason=f"stratified_rep_guided:{mode}",
                essay_text=item["essay_text"],
            )
        )
    return anchors, trace


def full_static_anchors(train: Sequence[Dict], score_min: int, score_max: int, per_score: int) -> List[AnchorRecord]:
    selected = []
    for score in range(score_min, score_max + 1):
        pool = sorted(
            [x for x in train if int(x["domain1_score"]) == score],
            key=lambda x: (token_len(x["essay_text"]), int(x["essay_id"])),
        )
        selected.extend(pool[:per_score])
    return [
        AnchorRecord(
            essay_id=int(x["essay_id"]),
            gold_score=int(x["domain1_score"]),
            prompt_id=0,
            token_length=token_len(x["essay_text"]),
            source_split="train",
            selection_score=1.0,
            selection_reason=f"full_static: up to {per_score} anchors per score level",
            essay_text=x["essay_text"],
        )
        for x in selected
    ]


def build_anchor_bank(
    method: str,
    k: Optional[int],
    train: Sequence[Dict],
    val: Sequence[Dict],
    score_min: int,
    score_max: int,
    seed: int,
    config: Dict[str, Any],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    out_dir: Path,
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]], bool, List[str]]:
    anchor_seed = int(config.get("anchor_budget", {}).get("anchor_selection_seed", seed))
    if method == "no_anchor":
        return [], [], False, []
    if method == "static_k_anchor":
        anchors = deterministic_score_covered(train, int(k or 0), score_min, score_max, anchor_seed, method)
        return anchors, [asdict(x) for x in anchors], False, ["score_coverage"]
    if method == "scale_ladder_k_anchor":
        anchors, trace = scale_ladder_anchors(train, int(k or 0), score_min, score_max, anchor_seed)
        return anchors, trace, False, [
            "cyclic_score_ladder",
            "score_scale_coverage",
            "budgeted_anchor_multiplicity",
            "no_validation_or_test_selection",
        ]
    if method == "density_scale_ladder_k_anchor":
        anchors, trace = density_aware_scale_ladder_anchors(
            train, val, int(k or 0), score_min, score_max, config
        )
        scale_ids = [x.essay_id for x in scale_ladder_anchors(train, int(k or 0), score_min, score_max, anchor_seed)[0]]
        density_ids = [x.essay_id for x in anchors]
        return anchors, trace, density_ids != scale_ids, [
            "density_aware_score_ladder",
            "train_plus_vdiag_score_density",
            "local_retrieval_within_target_score",
            "no_vsel_or_test_selection",
        ]
    if method == "profile_adaptive_k_anchor":
        anchors, trace, chosen = profile_adaptive_anchors(
            train, val, int(k or 0), score_min, score_max, anchor_seed, config, instruction, backend, out_dir
        )
        changed = chosen not in {"static_k_anchor", "scale_ladder_k_anchor"}
        return anchors, trace, changed, [
            "prompt_profile_dispatch",
            "score_span_supported_score_profile",
            chosen,
        ]
    if method == "stratified_k_anchor":
        anchors = stratified_anchors(train, int(k or 0), score_min, score_max, anchor_seed)
        return anchors, [asdict(x) for x in anchors], False, ["score_band_coverage"]
    if method == "retrieval_k_anchor":
        anchors = retrieval_anchors(train, val, int(k or 0), score_min, score_max)
        return anchors, [asdict(x) for x in anchors], False, ["lexical_retrieval", "score_coverage"]
    if method == "representation_guided_k_anchor":
        anchors, trace = representation_guided_anchors(train, val, int(k or 0), score_min, score_max, config, instruction, backend, out_dir)
        static_ids = [x.essay_id for x in deterministic_score_covered(train, int(k or 0), score_min, score_max, anchor_seed, method)]
        rep_ids = [x.essay_id for x in anchors]
        mode = str(config.get("anchor_budget", {}).get("representation", {}).get("mode", "tfidf"))
        return anchors, trace, rep_ids != static_ids, ["score_coverage", "validation_representation_coverage", "high_tail_coverage", "diversity", mode]
    if method == "stratified_rep_guided_k_anchor":
        anchors, trace = stratified_rep_guided_anchors(train, val, int(k or 0), score_min, score_max, config, instruction, backend, out_dir)
        stratified_ids = [x.essay_id for x in stratified_anchors(train, int(k or 0), score_min, score_max, anchor_seed)]
        rep_ids = [x.essay_id for x in anchors]
        mode = str(config.get("anchor_budget", {}).get("representation", {}).get("mode", "tfidf"))
        return anchors, trace, rep_ids != stratified_ids, ["score_band_quota", "validation_representation_coverage", "high_tail_coverage", mode]
    if method == "retrieval_grounded_stratified_rep_k_anchor":
        anchors, trace = retrieval_grounded_stratified_rep_anchors(
            train, val, int(k or 0), score_min, score_max, config, instruction, backend, out_dir
        )
        retrieval_ids = [x.essay_id for x in retrieval_anchors(train, val, int(k or 0), score_min, score_max)]
        rep_ids = [x.essay_id for x in anchors]
        mode = str(config.get("anchor_budget", {}).get("representation", {}).get("mode", "tfidf"))
        return anchors, trace, rep_ids != retrieval_ids, [
            "score_band_quota",
            "retrieval_top_n",
            "representation_rerank",
            "redundancy_penalty",
            mode,
        ]
    if method == "retrieval_grounded_stratified_rep_k_anchor_v21":
        anchors, trace = retrieval_grounded_stratified_rep_anchors_v21(
            train, val, int(k or 0), score_min, score_max, config, instruction, backend, out_dir
        )
        retrieval_ids = [x.essay_id for x in retrieval_anchors(train, val, int(k or 0), score_min, score_max)]
        rep_ids = [x.essay_id for x in anchors]
        mode = str(config.get("anchor_budget", {}).get("representation", {}).get("mode", "tfidf"))
        return anchors, trace, rep_ids != retrieval_ids, [
            "score_band_quota",
            "retrieval_top_n",
            "conservative_representation_rerank",
            "replacement_cap",
            "redundancy_penalty",
            mode,
        ]
    if method == "retrieval_grounded_no_rep_k_anchor":
        anchors, trace = retrieval_grounded_no_rep_anchors(
            train, val, int(k or 0), score_min, score_max, config, instruction, backend, out_dir
        )
        retrieval_ids = [x.essay_id for x in retrieval_anchors(train, val, int(k or 0), score_min, score_max)]
        anchor_ids = [x.essay_id for x in anchors]
        return anchors, trace, anchor_ids != retrieval_ids, [
            "score_band_quota",
            "retrieval_top_n",
            "coverage_guard",
            "redundancy_penalty",
            "token_tiebreak",
            "no_representation",
        ]
    if method == "stability_retrieval_k_anchor":
        anchors, trace = stability_retrieval_anchors(
            train, val, int(k or 0), score_min, score_max, config, instruction, backend, out_dir
        )
        retrieval_ids = [x.essay_id for x in retrieval_anchors(train, val, int(k or 0), score_min, score_max)]
        stable_ids = [x.essay_id for x in anchors]
        return anchors, trace, stable_ids != retrieval_ids, [
            "retrieval_bootstrap_subsplits",
            "anchor_stability_estimator",
            "score_band_quota",
            "redundancy_penalty",
        ]
    if method == "sisa_k_anchor":
        anchors, trace = sisa_anchors(
            train, val, int(k or 0), score_min, score_max, config, instruction, backend, out_dir
        )
        retrieval_ids = [x.essay_id for x in retrieval_anchors(train, val, int(k or 0), score_min, score_max)]
        sisa_ids = [x.essay_id for x in anchors]
        return anchors, trace, sisa_ids != retrieval_ids, [
            "score_slot_ladder",
            "retrieval_relevance",
            "anchor_stability_estimator",
            "loo_influence_parent_selection",
            "diversity_penalty",
            "token_cost_penalty",
        ]
    if method == "coverage_first_sisa_k_anchor":
        anchors, trace = coverage_first_sisa_anchors(
            train, val, int(k or 0), score_min, score_max, config, instruction, backend, out_dir
        )
        retrieval_ids = [x.essay_id for x in retrieval_anchors(train, val, int(k or 0), score_min, score_max)]
        coverage_ids = [x.essay_id for x in anchors]
        return anchors, trace, coverage_ids != retrieval_ids, [
            "target_score_ladder",
            "exact_score_coverage_first",
            "local_retrieval_relevance",
            "anchor_stability_estimator",
            "loo_influence_local_tiebreak",
            "diversity_penalty",
            "token_cost_penalty",
        ]
    if method in OAG_METHODS:
        method_config = config
        if method in {"ordinal_anchor_graph_weighted_k_anchor", "ordinal_anchor_graph_retrieval_grounded_k_anchor"}:
            method_config = json.loads(json.dumps(config))
            method_config.setdefault("anchor_budget", {}).setdefault("ordinal_anchor_graph", {})
            rg_cfg = method_config["anchor_budget"].get("oag_risk_controlled", {})
            if method == "ordinal_anchor_graph_weighted_k_anchor":
                method_config["anchor_budget"]["ordinal_anchor_graph"]["local_selection_policy"] = "weighted_local"
            else:
                method_config["anchor_budget"]["ordinal_anchor_graph"].update(
                    {
                        "local_selection_policy": "retrieval_grounded",
                        "candidate_pool_per_node": int(rg_cfg.get("retrieval_grounded_oag_candidate_pool_per_node", 5)),
                        "retrieval_weight": float(rg_cfg.get("retrieval_grounded_oag_retrieval_weight", 0.70)),
                        "stability_weight": float(rg_cfg.get("retrieval_grounded_oag_stability_weight", 0.15)),
                        "boundary_weight": float(rg_cfg.get("retrieval_grounded_oag_boundary_weight", 0.10)),
                        "diversity_weight": float(rg_cfg.get("retrieval_grounded_oag_diversity_weight", 0.04)),
                        "token_weight": float(rg_cfg.get("retrieval_grounded_oag_token_weight", 0.01)),
                    }
                )
        anchors, trace = ordinal_anchor_graph_anchors(
            train, val, int(k or 0), score_min, score_max, method_config, instruction, backend, out_dir
        )
        retrieval_ids = [x.essay_id for x in retrieval_anchors(train, val, int(k or 0), score_min, score_max)]
        oag_ids = [x.essay_id for x in anchors]
        if method == "ordinal_anchor_graph_retrieval_grounded_k_anchor":
            policy_feature = "retrieval_grounded_boundary_budget"
        elif method == "ordinal_anchor_graph_weighted_k_anchor":
            policy_feature = "weighted_boundary_budget"
        else:
            policy_feature = "boundary_budget_allocation"
        return anchors, trace, oag_ids != retrieval_ids, [
            "ordinal_score_graph",
            "boundary_unreliability_estimator",
            policy_feature,
            "local_anchor_selection",
            "graph_to_protocol_compiler",
        ]
    if method == "full_static_anchor":
        per_score = int(config.get("anchor_budget", {}).get("full_static_per_score", 3))
        anchors = full_static_anchors(train, score_min, score_max, per_score)
        return anchors, [asdict(x) for x in anchors], False, ["full_score_coverage"]
    raise ValueError(f"Unknown anchor method: {method}")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in rows for k in row.keys()})
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_csv_with_fields(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_name_for(method: str, k: Optional[int]) -> str:
    return f"{method}_k{k}" if k is not None else method


REQUIRED_RUN_FILES = [
    "anchor_bank.json",
    "anchor_metrics.json",
    "anchor_selection_trace.jsonl",
    "predictions.csv",
    "prediction_distribution.csv",
    "score_boundary_metrics.json",
    "summary.md",
]


def is_run_complete(run_dir: Path, method: str) -> bool:
    required = list(REQUIRED_RUN_FILES)
    if method == "sapl_k_anchor":
        required.extend(
            [
                "sapl_val_split.json",
                "sapl_protocol_candidates.jsonl",
                "sapl_selection.csv",
                "sapl_selected_protocol.json",
            ]
        )
    if method in {"bapr_repair_k_anchor", "bapr_si_k_anchor"}:
        required.extend(
            [
                "bapr_failure_profile.json",
                "bapr_repair_candidates.jsonl",
                "bapr_guarded_selection.csv",
                "bapr_parent_anchor_bank.json",
                "bapr_parent_metrics.json",
                "bapr_final_anchor_bank.json",
                "bapr_repair_trace.jsonl",
            ]
        )
    if method == "bapr_si_k_anchor":
        required.extend(
            [
                "anchor_stability_scores.csv",
                "stability_trace.jsonl",
                "anchor_influence_scores.csv",
                "anchor_influence_trace.jsonl",
                "anchor_loo_influence_scores.csv",
                "anchor_influence_child_alignment.csv",
                "bapr_si_repair_trace.jsonl",
            ]
        )
    if method in {
        "representation_guided_k_anchor",
        "stratified_rep_guided_k_anchor",
        "retrieval_grounded_stratified_rep_k_anchor",
        "retrieval_grounded_stratified_rep_k_anchor_v21",
        "retrieval_grounded_no_rep_k_anchor",
    }:
        required.extend(["representation_anchor_scores.csv", "representation_selection_trace.jsonl"])
    if method == "stability_retrieval_k_anchor":
        required.extend(["anchor_stability_scores.csv", "stability_trace.jsonl"])
    if method in {"sisa_k_anchor", "coverage_first_sisa_k_anchor"} or method in OAG_METHODS:
        required.extend(
            [
                "anchor_stability_scores.csv",
                "stability_trace.jsonl",
            ]
        )
    if method == "sisa_k_anchor":
        required.extend(["sisa_initial_anchor_bank.json", "sisa_initial_selection_trace.jsonl", "sisa_loo_influence_scores.csv"])
    if method == "coverage_first_sisa_k_anchor":
        required.extend(
            [
                "coverage_first_sisa_initial_anchor_bank.json",
                "coverage_first_sisa_initial_selection_trace.jsonl",
                "coverage_first_sisa_loo_influence_scores.csv",
            ]
        )
    if method in OAG_METHODS:
        required.extend(
            [
                "oag_val_split.json",
                "ordinal_anchor_graph.json",
                "boundary_unreliability.csv",
                "boundary_budget_allocation.csv",
                "oag_instruction_patch.json",
                "oag_anchor_selection_trace.jsonl",
                "oag_protocol.txt",
                "oag_diagnostic_parent.json",
            ]
        )
    if method == "oag_risk_controlled_k_anchor":
        required.extend(
            [
                "oag_rc_val_split.json",
                "oag_rc_candidates.jsonl",
                "oag_rc_candidate_banks.jsonl",
                "oag_rc_selection.csv",
                "oag_rc_selected_protocol.json",
                "oag_rc_candidate_val_sel_predictions.csv",
            ]
        )
    return all((run_dir / name).exists() for name in required)


def load_existing_run_summary(run_dir: Path, method: str, k: Optional[int]) -> Dict[str, Any]:
    metrics = read_json(run_dir / "score_boundary_metrics.json")
    anchor_bank = read_json(run_dir / "anchor_bank.json")
    anchor_metrics = read_json(run_dir / "anchor_metrics.json")
    predictions = []
    pred_path = run_dir / "predictions.csv"
    if pred_path.exists():
        with open(pred_path, encoding="utf-8", newline="") as f:
            predictions = list(csv.DictReader(f))
    total_tokens = sum(
        int(float(row.get("prompt_tokens", 0) or 0))
        + int(float(row.get("completion_tokens", 0) or 0))
        for row in predictions
    )
    val_metrics = metrics.get("val", {})
    test_metrics = metrics.get("test", {})
    return {
        "method": method,
        "k": int(k or anchor_metrics.get("anchor_count", anchor_bank.get("k", 0)) or 0),
        "exp_dir": str(run_dir),
        "val_qwk": float(val_metrics.get("qwk", 0.0) or 0.0),
        "test_qwk": float(test_metrics.get("qwk", 0.0) or 0.0),
        "mae": float(test_metrics.get("mae", 0.0) or 0.0),
        "high_recall": float(test_metrics.get("high_recall", 0.0) or 0.0),
        "max_recall": float(test_metrics.get("max_recall", 0.0) or 0.0),
        "SCI": float(test_metrics.get("score_compression_index", 0.0) or 0.0),
        "range_coverage": float(test_metrics.get("range_coverage", 0.0) or 0.0),
        "score_TV": float(test_metrics.get("score_tv", 0.0) or 0.0),
        "tokens": int(total_tokens),
        "runtime_sec": 0.0,
        "anchor_count": int(anchor_metrics.get("anchor_count", anchor_bank.get("k", 0)) or 0),
        "anchor_token_cost": int(anchor_bank.get("token_cost", 0) or 0),
        "representation_changed_anchor_choice": bool(
            anchor_bank.get("representation_changed_anchor_choice", False)
        ),
        "representation_features_used": anchor_bank.get("representation_features_used", []),
        "resumed_from_existing_outputs": True,
    }


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def metrics_from_scored_rows(rows: Sequence[Dict[str, Any]], score_min: int, score_max: int) -> Dict[str, Any]:
    return score_boundary_metrics(
        [int(row["gold_score"]) for row in rows],
        [int(row["pred_score"]) for row in rows],
        score_min,
        score_max,
    )


def bootstrap_metric_stability(
    rows: Sequence[Dict[str, Any]],
    score_min: int,
    score_max: int,
    *,
    n_bootstrap: int = 5,
    seed: int = 42,
) -> Dict[str, float]:
    if not rows:
        return {"qwk_mean": 0.0, "qwk_std": 0.0, "qwk_lower": 0.0}
    rng = random.Random(seed)
    qwks: List[float] = []
    for _ in range(max(1, int(n_bootstrap))):
        sample = [rows[rng.randrange(len(rows))] for _ in range(len(rows))]
        metrics = metrics_from_scored_rows(sample, score_min, score_max)
        qwks.append(float(metrics.get("qwk", 0.0) or 0.0))
    mean = float(np.mean(qwks)) if qwks else 0.0
    std = float(np.std(qwks)) if qwks else 0.0
    return {"qwk_mean": mean, "qwk_std": std, "qwk_lower": mean - std}


def sapl_selection_objective(
    metrics: Dict[str, Any],
    *,
    token_cost: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    stability: Optional[Dict[str, float]] = None,
) -> float:
    cfg = config.get("sapl", {}).get("selection_objective", {})
    span = max(1, int(score_max - score_min))
    qwk = float(metrics.get("qwk", 0.0) or 0.0)
    mae = float(metrics.get("mae", 0.0) or 0.0) / span
    diag_qwk = float(metrics.get("val_diag_qwk", qwk) if metrics.get("val_diag_qwk", None) is not None else qwk)
    diag_mae = float(metrics.get("val_diag_mae", metrics.get("mae", 0.0)) or 0.0) / span
    diag_sel_gap = abs(qwk - diag_qwk)
    mae_gap = abs(mae - diag_mae)
    range_cov = float(metrics.get("range_coverage", 0.0) or 0.0)
    high_recall = float(metrics.get("high_recall", 0.0) or 0.0)
    tv = float(metrics.get("score_tv", 0.0) or 0.0)
    sci = float(metrics.get("score_compression_index", 0.0) or 0.0)
    sci_alignment = max(0.0, 1.0 - abs(1.0 - sci))
    qwk_std = float((stability or {}).get("qwk_std", 0.0) or 0.0)
    return (
        float(cfg.get("qwk_weight", 1.0)) * qwk
        - float(cfg.get("mae_weight", 0.60)) * mae
        + float(cfg.get("range_weight", 0.04)) * range_cov
        + float(cfg.get("high_recall_weight", 0.03)) * high_recall
        + float(cfg.get("sci_weight", 0.04)) * sci_alignment
        - float(cfg.get("tv_weight", 0.03)) * tv
        - float(cfg.get("token_weight", 0.02)) * (float(token_cost) / 10000.0)
        - float(cfg.get("bootstrap_std_weight", 0.15)) * qwk_std
    )


def oag_risk_controlled_selection_objective(
    metrics: Dict[str, Any],
    *,
    token_cost: int,
    anchor_count: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    stability: Optional[Dict[str, float]] = None,
) -> float:
    """Conservative validation-side objective for OAG-RC candidate selection.

    OAG-RC is meant to avoid fragile anchor banks rather than maximize a single
    validation QWK number. The objective therefore keeps QWK primary, penalizes
    MAE and bootstrap instability, and treats score-boundary metrics as small
    risk-control terms. It is used only on V_sel; test labels never enter this
    decision.
    """

    cfg = config.get("anchor_budget", {}).get("oag_risk_controlled", {}).get("selection_objective", {})
    span = max(1, int(score_max - score_min))
    qwk = float(metrics.get("qwk", 0.0) or 0.0)
    mae = float(metrics.get("mae", 0.0) or 0.0) / span
    diag_qwk = float(metrics.get("val_diag_qwk", qwk) if metrics.get("val_diag_qwk", None) is not None else qwk)
    diag_mae = float(metrics.get("val_diag_mae", metrics.get("mae", 0.0)) or 0.0) / span
    diag_sel_gap = abs(qwk - diag_qwk)
    mae_gap = abs(mae - diag_mae)
    range_cov = float(metrics.get("range_coverage", 0.0) or 0.0)
    high_recall = float(metrics.get("high_recall", 0.0) or 0.0)
    tv = float(metrics.get("score_tv", 0.0) or 0.0)
    sci = float(metrics.get("score_compression_index", 0.0) or 0.0)
    sci_alignment = max(0.0, 1.0 - abs(1.0 - sci))
    qwk_std = float((stability or {}).get("qwk_std", 0.0) or 0.0)
    qwk_lower = float((stability or {}).get("qwk_lower", qwk) or 0.0)
    token_budget = max(1.0, float(cfg.get("token_budget_normalizer", 10000.0)))
    return (
        float(cfg.get("qwk_weight", 0.70)) * qwk
        + float(cfg.get("qwk_lower_weight", 0.30)) * qwk_lower
        + float(cfg.get("diag_qwk_weight", 0.0)) * diag_qwk
        - float(cfg.get("mae_weight", 0.55)) * mae
        - float(cfg.get("diag_sel_gap_weight", 0.0)) * diag_sel_gap
        - float(cfg.get("diag_sel_mae_gap_weight", 0.0)) * mae_gap
        + float(cfg.get("range_weight", 0.04)) * range_cov
        + float(cfg.get("high_recall_weight", 0.04)) * high_recall
        + float(cfg.get("sci_weight", 0.04)) * sci_alignment
        - float(cfg.get("tv_weight", 0.04)) * tv
        - float(cfg.get("token_weight", 0.02)) * (float(token_cost) / token_budget)
        - float(cfg.get("anchor_count_weight", 0.01)) * (float(anchor_count) / max(1.0, float(score_max - score_min + 1)))
        - float(cfg.get("bootstrap_std_weight", 0.20)) * qwk_std
    )


def oag_risk_controlled_candidate_specs(config: Dict[str, Any], k: int, seed: int) -> List[Dict[str, Any]]:
    """Build auditable OAG-RC candidate specs.

    Candidate construction is intentionally validation-diagnostic only. The
    returned specs are later evaluated on V_sel and selected by a conservative
    objective. Static score-ladder candidates are included because the recent
    experiments showed anchor order/seed sensitivity is itself a core risk.
    """

    cfg = config.get("anchor_budget", {}).get("oag_risk_controlled", {})
    specs: List[Dict[str, Any]] = []
    if bool(cfg.get("include_no_anchor_candidate", False)):
        specs.append(
            {
                "candidate_id": "no_anchor",
                "candidate_family": "no_anchor_backbone",
                "anchor_method": "no_anchor",
                "k": 0,
                "anchor_selection_seed": int(seed),
            }
        )

    static_seeds = list(cfg.get("static_anchor_selection_seeds", [seed]))
    include_split_seed_static = bool(cfg.get("include_split_seed_static_candidate", True))
    if include_split_seed_static and seed not in [int(x) for x in static_seeds]:
        static_seeds.insert(0, int(seed))
    max_static = int(cfg.get("max_static_seed_candidates", len(static_seeds)))
    for static_seed in static_seeds[: max(0, max_static)]:
        specs.append(
            {
                "candidate_id": f"static_seed{int(static_seed)}_k{int(k)}",
                "candidate_family": "static_backbone",
                "anchor_method": "static_k_anchor",
                "k": int(k),
                "anchor_selection_seed": int(static_seed),
            }
        )

    if bool(cfg.get("include_scale_ladder_candidate", False)):
        scale_ladder_budgets = [int(x) for x in cfg.get("scale_ladder_candidate_budgets", [int(k)])]
        if int(k) not in scale_ladder_budgets:
            scale_ladder_budgets.insert(0, int(k))
        for budget in scale_ladder_budgets:
            specs.append(
                {
                    "candidate_id": f"scale_ladder_k{int(budget)}",
                    "candidate_family": "scale_ladder_backbone",
                    "anchor_method": "scale_ladder_k_anchor",
                    "k": int(budget),
                    "anchor_selection_seed": int(seed),
                }
            )

    if bool(cfg.get("include_density_scale_ladder_candidate", False)):
        density_ladder_budgets = [int(x) for x in cfg.get("density_scale_ladder_candidate_budgets", [int(k)])]
        if int(k) not in density_ladder_budgets:
            density_ladder_budgets.insert(0, int(k))
        for budget in density_ladder_budgets:
            specs.append(
                {
                    "candidate_id": f"density_scale_ladder_k{int(budget)}",
                    "candidate_family": "density_scale_ladder_backbone",
                    "anchor_method": "density_scale_ladder_k_anchor",
                    "k": int(budget),
                    "anchor_selection_seed": int(seed),
                }
            )
    if bool(cfg.get("include_compact_density_scale_ladder_candidate", False)):
        compact_budgets = [int(x) for x in cfg.get("compact_density_scale_ladder_candidate_budgets", [int(k)])]
        if int(k) not in compact_budgets:
            compact_budgets.insert(0, int(k))
        max_words = int(cfg.get("compact_density_scale_ladder_max_words", 320))
        for budget in compact_budgets:
            specs.append(
                {
                    "candidate_id": f"density_scale_ladder_compact{int(max_words)}_k{int(budget)}",
                    "candidate_family": "density_scale_ladder_backbone",
                    "anchor_method": "density_scale_ladder_k_anchor",
                    "k": int(budget),
                    "anchor_selection_seed": int(seed),
                    "density_scale_ladder_overrides": {"anchor_max_words": int(max_words)},
                }
            )

    if bool(cfg.get("include_retrieval_candidates", False)):
        retrieval_budgets = [int(x) for x in cfg.get("retrieval_candidate_budgets", [int(k)])]
        if int(k) not in retrieval_budgets:
            retrieval_budgets.insert(0, int(k))
        for budget in retrieval_budgets:
            specs.append(
                {
                    "candidate_id": f"retrieval_k{int(budget)}",
                    "candidate_family": "retrieval_backbone",
                    "anchor_method": "retrieval_k_anchor",
                    "k": int(budget),
                    "anchor_selection_seed": int(seed),
                }
            )

    if bool(cfg.get("include_scale_grounded_protocol_candidates", False)):
        grounded_budgets = [int(x) for x in cfg.get("scale_grounded_candidate_budgets", [int(k)])]
        if int(k) not in grounded_budgets:
            grounded_budgets.insert(0, int(k))
        grounded_static_seeds = [int(x) for x in cfg.get("scale_grounded_static_anchor_selection_seeds", [42])]
        max_grounded_static = int(cfg.get("max_scale_grounded_static_candidates", len(grounded_static_seeds)))
        for budget in grounded_budgets:
            for static_seed in grounded_static_seeds[: max(0, max_grounded_static)]:
                specs.append(
                    {
                        "candidate_id": f"scale_grounded_static_seed{int(static_seed)}_k{int(budget)}",
                        "candidate_family": "scale_grounded_static_backbone",
                        "anchor_method": "static_k_anchor",
                        "instruction_mode": "scale_grounded",
                        "k": int(budget),
                        "anchor_selection_seed": int(static_seed),
                    }
                )
            if bool(cfg.get("scale_grounded_include_density_ladder", True)):
                specs.append(
                    {
                        "candidate_id": f"scale_grounded_density_scale_ladder_k{int(budget)}",
                        "candidate_family": "scale_grounded_density_scale_ladder_backbone",
                        "anchor_method": "density_scale_ladder_k_anchor",
                        "instruction_mode": "scale_grounded",
                        "k": int(budget),
                        "anchor_selection_seed": int(seed),
                    }
                )
            if bool(cfg.get("scale_grounded_include_compact_density_ladder", True)):
                max_words = int(cfg.get("compact_density_scale_ladder_max_words", 320))
                specs.append(
                    {
                        "candidate_id": f"scale_grounded_density_scale_ladder_compact{int(max_words)}_k{int(budget)}",
                        "candidate_family": "scale_grounded_density_scale_ladder_backbone",
                        "anchor_method": "density_scale_ladder_k_anchor",
                        "instruction_mode": "scale_grounded",
                        "k": int(budget),
                        "anchor_selection_seed": int(seed),
                        "density_scale_ladder_overrides": {"anchor_max_words": int(max_words)},
                    }
                )
            if bool(cfg.get("scale_grounded_include_retrieval", True)):
                specs.append(
                    {
                        "candidate_id": f"scale_grounded_retrieval_k{int(budget)}",
                        "candidate_family": "scale_grounded_retrieval_backbone",
                        "anchor_method": "retrieval_k_anchor",
                        "instruction_mode": "scale_grounded",
                        "k": int(budget),
                        "anchor_selection_seed": int(seed),
                    }
                )

    def add_oag_spec(
        *,
        candidate_id: str,
        candidate_family: str,
        budget: int,
        policy: str,
        protocol_mode: str,
        extra_overrides: Optional[Dict[str, Any]] = None,
    ) -> None:
        overrides = {
            "protocol_mode": str(protocol_mode),
            "prompt_metadata_enabled": False,
            "max_instruction_boundary_rules": int(cfg.get("max_instruction_boundary_rules", 4)),
            "local_selection_policy": str(policy),
            "anchor_order_policy": str(cfg.get("anchor_order_policy", "deterministic_score_covered")),
            "max_fallback_abs_gap": None if max_gap is None else int(max_gap),
        }
        if extra_overrides:
            overrides.update(extra_overrides)
        specs.append(
            {
                "candidate_id": candidate_id,
                "candidate_family": candidate_family,
                "anchor_method": "ordinal_anchor_graph_k_anchor",
                "k": int(budget),
                "anchor_selection_seed": int(seed),
                "oag_overrides": overrides,
            }
        )

    oag_budgets = [int(x) for x in cfg.get("oag_candidate_budgets", [int(k)])]
    if int(k) not in oag_budgets:
        oag_budgets.insert(0, int(k))
    policies = list(cfg.get("oag_local_selection_policies", ["static_score_coverage"]))
    max_gap = cfg.get("max_fallback_abs_gap", config.get("anchor_budget", {}).get("ordinal_anchor_graph", {}).get("max_fallback_abs_gap", 1))
    include_oag_anchor_only = bool(cfg.get("include_oag_anchor_only_candidates", True))
    include_compiled_instruction = bool(cfg.get("include_boundary_instruction_candidates", False))
    for budget in oag_budgets:
        for policy in policies:
            if include_oag_anchor_only:
                add_oag_spec(
                    candidate_id=f"oag_{policy}_anchor_only_k{int(budget)}",
                    candidate_family="ordinal_boundary_budget",
                    budget=int(budget),
                    policy=str(policy),
                    protocol_mode=str(cfg.get("oag_anchor_only_protocol_mode", "plain")),
                )
            if include_compiled_instruction:
                add_oag_spec(
                    candidate_id=f"oag_{policy}_compiled_k{int(budget)}",
                    candidate_family="ordinal_boundary_instruction_budget",
                    budget=int(budget),
                    policy=str(policy),
                    protocol_mode=str(cfg.get("oag_compiled_protocol_mode", "boundary_compact")),
                )

    if bool(cfg.get("include_retrieval_grounded_oag_candidates", False)):
        grounded_budgets = [int(x) for x in cfg.get("retrieval_grounded_oag_candidate_budgets", [int(k)])]
        if int(k) not in grounded_budgets:
            grounded_budgets.insert(0, int(k))
        for budget in grounded_budgets:
            grounded_overrides = {
                "candidate_pool_per_node": int(cfg.get("retrieval_grounded_oag_candidate_pool_per_node", 5)),
                "retrieval_weight": float(cfg.get("retrieval_grounded_oag_retrieval_weight", 0.70)),
                "stability_weight": float(cfg.get("retrieval_grounded_oag_stability_weight", 0.15)),
                "boundary_weight": float(cfg.get("retrieval_grounded_oag_boundary_weight", 0.10)),
                "diversity_weight": float(cfg.get("retrieval_grounded_oag_diversity_weight", 0.04)),
                "token_weight": float(cfg.get("retrieval_grounded_oag_token_weight", 0.01)),
            }
            if include_oag_anchor_only:
                add_oag_spec(
                    candidate_id=f"oag_retrieval_grounded_anchor_only_k{int(budget)}",
                    candidate_family="retrieval_grounded_ordinal_boundary_budget",
                    budget=int(budget),
                    policy="retrieval_grounded",
                    protocol_mode=str(cfg.get("oag_anchor_only_protocol_mode", "plain")),
                    extra_overrides=grounded_overrides,
                )
            if include_compiled_instruction:
                add_oag_spec(
                    candidate_id=f"oag_retrieval_grounded_compiled_k{int(budget)}",
                    candidate_family="retrieval_grounded_ordinal_boundary_instruction_budget",
                    budget=int(budget),
                    policy="retrieval_grounded",
                    protocol_mode=str(cfg.get("oag_compiled_protocol_mode", "boundary_compact")),
                    extra_overrides=grounded_overrides,
                )

    if bool(cfg.get("include_uniform_boundary_ablation_candidates", False)):
        uniform_budgets = [int(x) for x in cfg.get("uniform_boundary_candidate_budgets", [int(k)])]
        if int(k) not in uniform_budgets:
            uniform_budgets.insert(0, int(k))
        for budget in uniform_budgets:
            add_oag_spec(
                candidate_id=f"uniform_boundary_allocation_k{int(budget)}",
                candidate_family="uniform_boundary_allocation",
                budget=int(budget),
                policy=str(cfg.get("boundary_ablation_local_selection_policy", "retrieval_grounded")),
                protocol_mode=str(cfg.get("oag_anchor_only_protocol_mode", "plain")),
                extra_overrides={
                    "allocation_policy": "uniform_boundary",
                    "boundary_weight": 0.0,
                    "candidate_pool_per_node": int(cfg.get("boundary_ablation_candidate_pool_per_node", cfg.get("retrieval_grounded_oag_candidate_pool_per_node", 5))),
                    "retrieval_weight": float(cfg.get("boundary_ablation_retrieval_weight", cfg.get("retrieval_grounded_oag_retrieval_weight", 0.70))),
                    "stability_weight": float(cfg.get("boundary_ablation_stability_weight", cfg.get("retrieval_grounded_oag_stability_weight", 0.15))),
                    "diversity_weight": float(cfg.get("boundary_ablation_diversity_weight", cfg.get("retrieval_grounded_oag_diversity_weight", 0.04))),
                    "token_weight": float(cfg.get("boundary_ablation_token_weight", cfg.get("retrieval_grounded_oag_token_weight", 0.01))),
                },
            )

    if bool(cfg.get("include_random_boundary_ablation_candidates", False)):
        random_budgets = [int(x) for x in cfg.get("random_boundary_candidate_budgets", [int(k)])]
        if int(k) not in random_budgets:
            random_budgets.insert(0, int(k))
        random_seeds = [int(x) for x in cfg.get("random_boundary_candidate_seeds", [int(seed)])]
        for budget in random_budgets:
            for random_seed in random_seeds:
                add_oag_spec(
                    candidate_id=f"random_boundary_expansion_seed{int(random_seed)}_k{int(budget)}",
                    candidate_family="random_boundary_expansion",
                    budget=int(budget),
                    policy=str(cfg.get("boundary_ablation_local_selection_policy", "retrieval_grounded")),
                    protocol_mode=str(cfg.get("oag_anchor_only_protocol_mode", "plain")),
                    extra_overrides={
                        "allocation_policy": "random_boundary",
                        "allocation_seed": int(random_seed),
                        "boundary_weight": 0.0,
                        "candidate_pool_per_node": int(cfg.get("boundary_ablation_candidate_pool_per_node", cfg.get("retrieval_grounded_oag_candidate_pool_per_node", 5))),
                        "retrieval_weight": float(cfg.get("boundary_ablation_retrieval_weight", cfg.get("retrieval_grounded_oag_retrieval_weight", 0.70))),
                        "stability_weight": float(cfg.get("boundary_ablation_stability_weight", cfg.get("retrieval_grounded_oag_stability_weight", 0.15))),
                        "diversity_weight": float(cfg.get("boundary_ablation_diversity_weight", cfg.get("retrieval_grounded_oag_diversity_weight", 0.04))),
                        "token_weight": float(cfg.get("boundary_ablation_token_weight", cfg.get("retrieval_grounded_oag_token_weight", 0.01))),
                    },
                )

    seen: set[str] = set()
    unique_specs = []
    for spec in specs:
        key = json.dumps(spec, sort_keys=True)
        if key not in seen:
            unique_specs.append(spec)
            seen.add(key)
    return unique_specs


def _candidate_config_for_oag_rc(config: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    candidate_config = json.loads(json.dumps(config))
    candidate_config.setdefault("anchor_budget", {})
    candidate_config["anchor_budget"]["anchor_selection_seed"] = int(spec.get("anchor_selection_seed", config.get("debug", {}).get("seed", 42)))
    if spec.get("anchor_method") == "ordinal_anchor_graph_k_anchor":
        candidate_config["anchor_budget"].setdefault("ordinal_anchor_graph", {})
        candidate_config["anchor_budget"]["ordinal_anchor_graph"].update(spec.get("oag_overrides", {}))
    if spec.get("anchor_method") == "density_scale_ladder_k_anchor":
        candidate_config["anchor_budget"].setdefault("density_scale_ladder", {})
        candidate_config["anchor_budget"]["density_scale_ladder"].update(
            spec.get("density_scale_ladder_overrides", {})
        )
    return candidate_config


def _oag_rc_diag_sel_gap(row: Dict[str, Any]) -> float:
    val_sel = float(row.get("val_sel_qwk", 0.0) or 0.0)
    val_diag = row.get("val_diag_qwk", None)
    if val_diag is None:
        return 0.0
    return abs(val_sel - float(val_diag or 0.0))


def _oag_rc_float(row: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default) or default)
    except (TypeError, ValueError):
        return float(default)


def _oag_rc_family_complexity(row: Dict[str, Any]) -> int:
    """Lower values are preferred when validation evidence is statistically tied."""

    family = str(row.get("candidate_family", ""))
    if family in {"static_backbone", "scale_ladder_backbone", "retrieval_backbone"}:
        return 0
    if family in {"density_scale_ladder_backbone", "no_anchor_backbone"}:
        return 1
    if family in {
        "retrieval_grounded_ordinal_boundary_budget",
        "scale_grounded_static_backbone",
        "scale_grounded_density_scale_ladder_backbone",
        "scale_grounded_retrieval_backbone",
    }:
        return 2
    if family in {"ordinal_boundary_budget", "uniform_boundary_allocation", "random_boundary_expansion"}:
        return 3
    return 4


def _oag_rc_conservative_parent_key(row: Dict[str, Any]) -> Tuple[float, ...]:
    """Validation-only stability key used inside an objective indifference zone."""

    return (
        _oag_rc_float(row, "bootstrap_qwk_lower"),
        -_oag_rc_diag_sel_gap(row),
        -_oag_rc_float(row, "val_sel_mae"),
        -_oag_rc_float(row, "val_sel_score_tv"),
        -abs(_oag_rc_float(row, "val_sel_sci", 1.0) - 1.0),
        _oag_rc_float(row, "val_sel_range_coverage"),
        _oag_rc_float(row, "val_sel_high_recall"),
        -float(_oag_rc_family_complexity(row)),
        -_oag_rc_float(row, "anchor_token_cost"),
        _oag_rc_float(row, "oag_rc_objective"),
    )


def _oag_rc_scale_risk_min_range(config: Dict[str, Any]) -> float:
    cfg = config.get("anchor_budget", {}).get("oag_risk_controlled", {})
    if not bool(cfg.get("scale_risk_guard_enabled", False)):
        return 0.0
    score_min = int(config.get("data", {}).get("score_min", 0))
    score_max = int(config.get("data", {}).get("score_max", score_min))
    span = max(1, score_max - score_min)
    if span >= int(cfg.get("scale_risk_ultrawide_span_threshold", 30)):
        return float(cfg.get("scale_risk_ultrawide_min_range_coverage", cfg.get("scale_risk_min_range_coverage", 0.0)))
    if span >= int(cfg.get("scale_risk_wide_span_threshold", 12)):
        return float(cfg.get("scale_risk_wide_min_range_coverage", cfg.get("scale_risk_min_range_coverage", 0.0)))
    return float(cfg.get("scale_risk_min_range_coverage", 0.0))


def _oag_rc_passes_scale_risk_guard(row: Dict[str, Any], config: Dict[str, Any]) -> bool:
    min_range = _oag_rc_scale_risk_min_range(config)
    if min_range <= 0.0:
        return True
    range_cov = float(row.get("val_sel_range_coverage", 0.0) or 0.0)
    return range_cov >= min_range


def annotate_oag_risk_certificate_rows(
    candidate_rows: Sequence[Dict[str, Any]],
    *,
    config: Dict[str, Any],
    base_k: int,
) -> List[Dict[str, Any]]:
    """Annotate OAG-RC candidates with validation-only risk certificate fields.

    These annotations do not change scoring or selection; they make the
    validation-side gate auditable by exposing which candidates were risky
    because of V_diag/V_sel inconsistency or scale-range underuse.
    """

    cfg = config.get("anchor_budget", {}).get("oag_risk_controlled", {})
    allowed_families = {
        str(x)
        for x in cfg.get(
            "dynamic_parent_candidate_families",
            [
                "no_anchor_backbone",
                "static_backbone",
                "scale_ladder_backbone",
                "density_scale_ladder_backbone",
                "retrieval_backbone",
                "scale_grounded_static_backbone",
                "scale_grounded_density_scale_ladder_backbone",
                "scale_grounded_retrieval_backbone",
                "ordinal_boundary_budget",
                "ordinal_boundary_instruction_budget",
                "retrieval_grounded_ordinal_boundary_budget",
                "retrieval_grounded_ordinal_boundary_instruction_budget",
            ],
        )
    }
    ablation_families = {"uniform_boundary_allocation", "random_boundary_expansion"}
    if bool(cfg.get("allow_boundary_ablation_parent_candidates", False)):
        allowed_families |= ablation_families
    allow_no_anchor_parent = bool(cfg.get("include_no_anchor_candidate", False))
    diag_enabled = bool(cfg.get("diag_consistency_enabled", False))
    max_gap = float(cfg.get("dynamic_parent_max_diag_sel_qwk_gap", cfg.get("max_diag_sel_qwk_gap", 1.0)))
    scale_enabled = bool(cfg.get("scale_risk_guard_enabled", False))
    min_range = _oag_rc_scale_risk_min_range(config)
    annotated: List[Dict[str, Any]] = []
    for row in candidate_rows:
        out = dict(row)
        family = str(out.get("candidate_family", ""))
        anchor_count = int(out.get("anchor_count", out.get("k", base_k)) or 0)
        same_budget = anchor_count == int(base_k) or (allow_no_anchor_parent and family == "no_anchor_backbone")
        family_allowed = family in allowed_families
        diag_gap = _oag_rc_diag_sel_gap(out)
        diag_pass = (not diag_enabled) or diag_gap <= max_gap
        range_cov = float(out.get("val_sel_range_coverage", 0.0) or 0.0)
        scale_pass = (not scale_enabled) or min_range <= 0.0 or range_cov >= min_range
        reasons: List[str] = []
        if not same_budget:
            reasons.append("not_same_budget_parent_candidate")
        if not family_allowed:
            reasons.append("candidate_family_not_parent_eligible")
        if family in ablation_families and not bool(cfg.get("allow_boundary_ablation_parent_candidates", False)):
            reasons.append("ablation_candidate_not_parent_eligible")
        if diag_enabled and not diag_pass:
            reasons.append("diag_sel_qwk_gap")
        if scale_enabled and not scale_pass:
            reasons.append("scale_range_coverage")
        out.update(
            {
                "oag_rc_parent_eligible_initial": bool(same_budget and family_allowed),
                "oag_rc_diag_sel_gap": float(diag_gap),
                "oag_rc_diag_consistency_max_gap": float(max_gap),
                "oag_rc_diag_consistency_pass": bool(diag_pass),
                "oag_rc_scale_risk_min_range": float(min_range),
                "oag_rc_scale_risk_pass": bool(scale_pass),
                "oag_rc_risk_certificate_pass": bool(same_budget and family_allowed and diag_pass and scale_pass),
                "oag_rc_risk_reject_reasons": json.dumps(reasons, ensure_ascii=False),
            }
        )
        annotated.append(out)
    return annotated


def select_oag_risk_controlled_parent(
    candidate_rows: Sequence[Dict[str, Any]],
    *,
    config: Dict[str, Any],
    base_k: int,
) -> Tuple[Dict[str, Any], str]:
    """Select the same-budget OAG-RC parent without using test labels."""

    cfg = config.get("anchor_budget", {}).get("oag_risk_controlled", {})
    if not bool(cfg.get("dynamic_parent_enabled", False)):
        parent_id = str(cfg.get("fallback_candidate_id", candidate_rows[0]["candidate_id"]))
        parent_row = next((row for row in candidate_rows if row["candidate_id"] == parent_id), candidate_rows[0])
        return parent_row, "fixed_fallback_candidate"

    allowed_families = {
        str(x)
        for x in cfg.get(
            "dynamic_parent_candidate_families",
            [
                "no_anchor_backbone",
                "static_backbone",
                "scale_ladder_backbone",
                "density_scale_ladder_backbone",
                "retrieval_backbone",
                "scale_grounded_static_backbone",
                "scale_grounded_density_scale_ladder_backbone",
                "scale_grounded_retrieval_backbone",
                "ordinal_boundary_budget",
                "ordinal_boundary_instruction_budget",
                "retrieval_grounded_ordinal_boundary_budget",
                "retrieval_grounded_ordinal_boundary_instruction_budget",
            ],
        )
    }
    if bool(cfg.get("allow_boundary_ablation_parent_candidates", False)):
        allowed_families |= {"uniform_boundary_allocation", "random_boundary_expansion"}
    allow_no_anchor_parent = bool(cfg.get("include_no_anchor_candidate", False))
    same_budget = [
        row
        for row in candidate_rows
        if (
            int(row.get("anchor_count", row.get("k", base_k)) or 0) == int(base_k)
            or (allow_no_anchor_parent and str(row.get("candidate_family", "")) == "no_anchor_backbone")
        )
        and str(row.get("candidate_family", "")) in allowed_families
    ]
    if not same_budget:
        parent_id = str(cfg.get("fallback_candidate_id", candidate_rows[0]["candidate_id"]))
        parent_row = next((row for row in candidate_rows if row["candidate_id"] == parent_id), candidate_rows[0])
        return parent_row, "dynamic_parent_no_same_budget_fallback"

    if bool(cfg.get("diag_consistency_enabled", False)):
        max_gap = float(cfg.get("dynamic_parent_max_diag_sel_qwk_gap", cfg.get("max_diag_sel_qwk_gap", 1.0)))
        consistent = [row for row in same_budget if _oag_rc_diag_sel_gap(row) <= max_gap]
        if consistent:
            same_budget = consistent

    if bool(cfg.get("scale_risk_guard_enabled", False)):
        scale_safe = [row for row in same_budget if _oag_rc_passes_scale_risk_guard(row, config)]
        if scale_safe:
            same_budget = scale_safe

    if bool(cfg.get("conservative_parent_selection_enabled", False)):
        margin = float(cfg.get("parent_objective_indifference_margin", 0.0) or 0.0)
        best_objective = max(_oag_rc_float(row, "oag_rc_objective") for row in same_budget)
        near_tied = [
            row
            for row in same_budget
            if best_objective - _oag_rc_float(row, "oag_rc_objective") <= max(margin, 0.0)
        ]
        if len(near_tied) > 1:
            parent_row = max(near_tied, key=_oag_rc_conservative_parent_key)
            return parent_row, "dynamic_same_budget_parent_conservative_tiebreak"

    parent_row = max(
        same_budget,
        key=lambda row: (
            _oag_rc_float(row, "oag_rc_objective"),
            _oag_rc_float(row, "bootstrap_qwk_lower"),
            _oag_rc_float(row, "val_diag_qwk", _oag_rc_float(row, "val_sel_qwk")),
            -_oag_rc_float(row, "anchor_token_cost"),
        ),
    )
    return parent_row, "dynamic_same_budget_parent"


def choose_oag_risk_controlled_candidate(
    candidate_rows: Sequence[Dict[str, Any]],
    *,
    config: Dict[str, Any],
    base_k: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """Choose an OAG-RC candidate with explicit expansion guards.

    Boundary-expanded banks can improve high recall or score TV while hurting
    ordinal agreement. To keep OAG-RC from becoming an unconstrained validation
    optimizer, candidates with more anchors than the requested budget must clear
    a QWK margin. Bootstrap lower-bound evidence is treated as a strong signal,
    but a candidate with positive lower-bound gain can also pass when the
    independent diagnostic split and trigger-linked boundary metrics agree.
    """

    if not candidate_rows:
        raise ValueError("OAG-RC cannot select from an empty candidate set.")
    cfg = config.get("anchor_budget", {}).get("oag_risk_controlled", {})
    parent_row, parent_selection_reason = select_oag_risk_controlled_parent(candidate_rows, config=config, base_k=base_k)
    parent_row = {**parent_row, "oag_rc_parent_selection_reason": parent_selection_reason}
    if bool(cfg.get("dynamic_parent_enabled", False)):
        expanded_rows = [
            row
            for row in candidate_rows
            if int(row.get("anchor_count", row.get("k", base_k)) or 0) > int(base_k)
        ]
        best_expanded = max(expanded_rows, key=lambda row: float(row.get("oag_rc_objective", 0.0) or 0.0), default=None)
        if best_expanded is None or float(parent_row.get("oag_rc_objective", 0.0) or 0.0) >= float(best_expanded.get("oag_rc_objective", 0.0) or 0.0):
            best_row = parent_row
        else:
            best_row = best_expanded
    else:
        best_row = max(candidate_rows, key=lambda row: float(row.get("oag_rc_objective", 0.0) or 0.0))
    selected_reason = "parent_selected_by_objective" if best_row["candidate_id"] == parent_row["candidate_id"] else "accepted_risk_controlled_candidate"

    if best_row["candidate_id"] == parent_row["candidate_id"]:
        return best_row, parent_row, selected_reason

    qwk_gain = float(best_row.get("val_sel_qwk", 0.0) or 0.0) - float(parent_row.get("val_sel_qwk", 0.0) or 0.0)
    mae_delta = float(best_row.get("val_sel_mae", 0.0) or 0.0) - float(parent_row.get("val_sel_mae", 0.0) or 0.0)
    lower_gain = float(best_row.get("bootstrap_qwk_lower", 0.0) or 0.0) - float(parent_row.get("bootstrap_qwk_lower", 0.0) or 0.0)
    if qwk_gain < float(cfg.get("qwk_floor_relative_to_parent", -0.02)):
        return parent_row, parent_row, "fallback_parent_qwk_guard"
    if mae_delta > float(cfg.get("mae_ceiling_relative_to_parent", 0.25)):
        return parent_row, parent_row, "fallback_parent_mae_guard"
    if bool(cfg.get("diag_consistency_enabled", False)):
        best_gap = abs(float(best_row.get("val_sel_qwk", 0.0) or 0.0) - float(best_row.get("val_diag_qwk", 0.0) or 0.0))
        max_gap = float(cfg.get("max_diag_sel_qwk_gap", 1.0))
        if best_gap > max_gap:
            parent_gap = abs(float(parent_row.get("val_sel_qwk", 0.0) or 0.0) - float(parent_row.get("val_diag_qwk", 0.0) or 0.0))
            if parent_gap <= best_gap:
                return parent_row, parent_row, "fallback_parent_diag_sel_consistency_guard"

    expanded = int(best_row.get("anchor_count", best_row.get("k", base_k)) or 0) > int(base_k)
    if expanded:
        min_qwk_gain = float(cfg.get("expanded_candidate_min_qwk_gain", 0.08))
        min_lower_gain = float(cfg.get("expanded_candidate_min_qwk_lower_gain", 0.10))
        if qwk_gain < min_qwk_gain:
            return parent_row, parent_row, "fallback_parent_expansion_qwk_margin_guard"
        if lower_gain < min_lower_gain:
            relaxed_lower_gain = float(cfg.get("expanded_candidate_relaxed_min_qwk_lower_gain", 0.05))
            min_diag_gain = float(cfg.get("expanded_candidate_min_diag_qwk_gain", 0.05))
            min_boundary_gain = float(cfg.get("expanded_candidate_min_boundary_gain", 0.02))
            diag_gain = float(best_row.get("val_diag_qwk", 0.0) or 0.0) - float(parent_row.get("val_diag_qwk", 0.0) or 0.0)
            high_gain = float(best_row.get("val_sel_high_recall", 0.0) or 0.0) - float(parent_row.get("val_sel_high_recall", 0.0) or 0.0)
            range_gain = float(best_row.get("val_sel_range_coverage", 0.0) or 0.0) - float(parent_row.get("val_sel_range_coverage", 0.0) or 0.0)
            tv_gain = float(parent_row.get("val_sel_score_tv", 0.0) or 0.0) - float(best_row.get("val_sel_score_tv", 0.0) or 0.0)
            boundary_supported = max(high_gain, range_gain, tv_gain) >= min_boundary_gain
            diag_supported = diag_gain >= min_diag_gain
            relaxed_lower_supported = lower_gain >= relaxed_lower_gain
            if not (relaxed_lower_supported and diag_supported and boundary_supported):
                return parent_row, parent_row, "fallback_parent_expansion_bootstrap_guard"

    return best_row, parent_row, selected_reason


def _safe_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_") or "candidate"


def _anchor_bank_payload(
    *,
    method: str,
    k: Optional[int],
    anchors: Sequence[AnchorRecord],
    score_min: int,
    score_max: int,
    trace_path: Path,
    representation_changed_anchor_choice: bool,
    representation_features_used: Sequence[str],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload = asdict(
        AnchorBank(
            anchor_bank_id=stable_hash({"method": method, "k": k, "anchors": [a.essay_id for a in anchors]}),
            method=method,
            k=int(k or len(anchors)),
            anchor_ids=[a.essay_id for a in anchors],
            score_coverage=score_coverage(anchors, score_min, score_max),
            token_cost=sum(a.token_length for a in anchors),
            score_range=[score_min, score_max],
            selection_trace_path=str(trace_path),
            representation_changed_anchor_choice=representation_changed_anchor_choice,
            representation_features_used=list(representation_features_used),
        )
    )
    if extra:
        payload.update(extra)
    return payload


def score_items(
    backend: Optional[LocalLlamaBackend],
    items: Sequence[Dict],
    instruction: str,
    anchors: Sequence[AnchorRecord],
    score_min: int,
    score_max: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    if backend is None:
        rows = []
        for item in items:
            gold = int(item["domain1_score"])
            # Deterministic fake scorer for smoke tests. It exercises IO and repair
            # control flow without loading or calling the LLM.
            pred = max(score_min, min(score_max, gold))
            rows.append(
                {
                    "essay_id": int(item["essay_id"]),
                    "gold_score": gold,
                    "pred_score": pred,
                    "raw_text": '{"final_score": %d, "fake_scoring": true}' % pred,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                }
            )
        return rows, {"prompt_tokens": 0, "completion_tokens": 0, "representation_tokens": 0}
    before = backend.usage_snapshot()
    prompt_anchors = [a.to_prompt_example() for a in anchors]
    rows = []
    requests = [
        ScoringRequest(
            essay_id=int(item["essay_id"]),
            essay_text=item["essay_text"],
            instruction=instruction,
            static_exemplars=prompt_anchors,
            contrastive_anchors=[],
            score_min=score_min,
            score_max=score_max,
            dynamic_ex="(None)",
        )
        for item in items
    ]
    batch_size = max(1, int(getattr(backend, "scoring_batch_size", 1) or 1))
    results = []
    if hasattr(backend, "score_batch") and batch_size > 1:
        for start in range(0, len(requests), batch_size):
            results.extend(backend.score_batch(requests[start : start + batch_size]))
    else:
        results = [backend.score(req) for req in requests]
    item_by_id = {int(item["essay_id"]): item for item in items}
    for result in results:
        item = item_by_id[int(result.essay_id)]
        rows.append(
            {
                "essay_id": int(item["essay_id"]),
                "gold_score": int(item["domain1_score"]),
                "pred_score": int(result.y_raw),
                "raw_text": result.raw_text,
                "prompt_tokens": int(result.meta.get("prompt_tokens", 0)),
                "completion_tokens": int(result.meta.get("completion_tokens", 0)),
            }
        )
    return rows, backend.usage_delta(before)


def anchor_record_to_bapr(anchor: AnchorRecord) -> Dict[str, Any]:
    return {
        "essay_id": int(anchor.essay_id),
        "gold_score": int(anchor.gold_score),
        "prompt_id": int(anchor.prompt_id),
        "token_length": int(anchor.token_length),
        "source_split": anchor.source_split,
        "selection_score": float(anchor.selection_score),
        "selection_reason": anchor.selection_reason,
        "essay_text": anchor.essay_text,
    }


def bapr_to_anchor_record(row: Dict[str, Any]) -> AnchorRecord:
    return AnchorRecord(
        essay_id=int(row["essay_id"]),
        gold_score=int(row["gold_score"]),
        prompt_id=int(row.get("prompt_id", 0)),
        token_length=int(row.get("token_length", token_len(row.get("essay_text", "")))),
        source_split=str(row.get("source_split", "train")),
        selection_score=float(row.get("selection_score", 0.0)),
        selection_reason=str(row.get("selection_reason", "bapr")),
        essay_text=str(row.get("essay_text", "")),
    )


def bapr_anchor_bank_payload(
    *,
    method: str,
    k: int,
    anchors: Sequence[Dict[str, Any]],
    score_min: int,
    score_max: int,
    prompt_id: int,
    split_hashes: Dict[str, Any],
    operator: str,
    parent_anchor_bank_id: str,
    trace_path: Path,
) -> Dict[str, Any]:
    anchor_ids = [int(a["essay_id"]) for a in anchors]
    slots = [score_slot_for(int(a["gold_score"]), score_min, score_max) for a in anchors]
    slot_labels = sorted(set(slots), key=lambda slot: ["low_tail", "lower_mid", "median", "upper_mid", "high_tail", "max_or_top"].index(slot))
    payload = {
        "anchor_bank_id": bapr_stable_hash(
            {
                "method": method,
                "prompt_id": prompt_id,
                "split_hashes": split_hashes,
                "k": k,
                "ordered_anchor_ids": anchor_ids,
                "operator": operator,
                "parent_anchor_bank_id": parent_anchor_bank_id,
            }
        ),
        "method": method,
        "k": int(k),
        "anchor_ids": anchor_ids,
        "anchor_scores": [int(a["gold_score"]) for a in anchors],
        "anchor_score_slots": slots,
        "anchor_slot_coverage": {slot: slots.count(slot) for slot in slot_labels},
        "score_coverage": score_coverage([bapr_to_anchor_record(a) for a in anchors], score_min, score_max),
        "token_cost": sum(int(a.get("token_length", token_len(a.get("essay_text", "")))) for a in anchors),
        "score_range": [score_min, score_max],
        "selection_trace_path": str(trace_path),
        "operator": operator,
        "parent_anchor_bank_id": parent_anchor_bank_id,
    }
    return payload


def build_bapr_parent_bank(
    *,
    parent_init_method: str,
    train: Sequence[Dict],
    val_diag: Sequence[Dict],
    k: int,
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    out_dir: Path,
) -> Tuple[List[AnchorRecord], List[Dict[str, Any]], str, str]:
    if parent_init_method in {"retrieval_grounded_stratified_rep_k_anchor_v21", "v21"}:
        records, trace = retrieval_grounded_stratified_rep_anchors_v21(
            train, val_diag, int(k), score_min, score_max, config, instruction, backend, out_dir
        )
        return records, trace, "BAPR-A0", "BAPR-A*"
    if parent_init_method == "retrieval_k_anchor":
        records = retrieval_anchors(train, val_diag, int(k), score_min, score_max)
        trace = [asdict(record) for record in records]
        return records, trace, "retrieval_diag_parent", "BAPR-retrieval-A*"
    if parent_init_method in {"stability_retrieval_k_anchor", "stable_retrieval"}:
        records, trace = stability_retrieval_anchors(
            train, val_diag, int(k), score_min, score_max, config, instruction, backend, out_dir
        )
        return records, trace, "BAPR-SI-A0", "BAPR-SI-A*"
    raise ValueError(f"Unsupported BAPR parent_init_method: {parent_init_method}")


def _merge_usage(*usages: Dict[str, int]) -> Dict[str, int]:
    merged: Dict[str, int] = {}
    for usage in usages:
        for key, value in (usage or {}).items():
            merged[key] = int(merged.get(key, 0) + int(value or 0))
    return merged


def compute_bapr_si_loo_attribution(
    *,
    backend: Optional[LocalLlamaBackend],
    val_diag: Sequence[Dict],
    diag_rows: Sequence[Dict[str, Any]],
    instruction: str,
    parent_records: Sequence[AnchorRecord],
    parent_anchors: Sequence[Dict[str, Any]],
    proxy_influence_rows: Sequence[Dict[str, Any]],
    score_min: int,
    score_max: int,
    config: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    cfg = config.get("bapr", {}).get("influence", {})
    enabled = bool(cfg.get("loo_attribution_enabled", False))
    if not enabled or not parent_records:
        return [], {}

    max_items = int(cfg.get("loo_max_items", len(val_diag)))
    max_anchors = int(cfg.get("loo_max_anchors", len(parent_records)))
    loo_items = list(val_diag[: max(1, min(max_items, len(val_diag)))])
    loo_ids = {int(item["essay_id"]) for item in loo_items}
    diag_by_id = {int(row["essay_id"]): row for row in diag_rows}
    if len(loo_items) == len(val_diag) and all(int(item["essay_id"]) in diag_by_id for item in loo_items):
        parent_rows = [diag_by_id[int(item["essay_id"])] for item in loo_items]
        parent_usage: Dict[str, int] = {}
    else:
        parent_rows, parent_usage = score_items(backend, loo_items, instruction, parent_records, score_min, score_max)
    parent_metrics = metrics_with_anchor_stats(
        [row["gold_score"] for row in parent_rows],
        [row["pred_score"] for row in parent_rows],
        parent_anchors,
        score_min,
        score_max,
    )

    loo_metrics_by_anchor: Dict[int, Dict[str, Any]] = {}
    loo_usage: Dict[str, int] = dict(parent_usage)
    anchor_order = [int(anchor.essay_id) for anchor in parent_records[: max(0, max_anchors)]]
    for anchor_id in anchor_order:
        records_wo = [record for record in parent_records if int(record.essay_id) != anchor_id]
        anchors_wo = [anchor for anchor in parent_anchors if int(anchor["essay_id"]) != anchor_id]
        rows_wo, usage_wo = score_items(backend, loo_items, instruction, records_wo, score_min, score_max)
        loo_usage = _merge_usage(loo_usage, usage_wo)
        loo_metrics_by_anchor[anchor_id] = metrics_with_anchor_stats(
            [row["gold_score"] for row in rows_wo],
            [row["pred_score"] for row in rows_wo],
            anchors_wo,
            score_min,
            score_max,
        )

    proxy_by_id = {int(row["anchor_id"]): row for row in proxy_influence_rows if "anchor_id" in row}
    base_rows = estimate_leave_one_anchor_out_influence(parent_metrics, loo_metrics_by_anchor)
    output_rows: List[Dict[str, Any]] = []
    for row in base_rows:
        anchor_id = int(row["anchor_id"])
        proxy = proxy_by_id.get(anchor_id, {})
        metrics_wo = loo_metrics_by_anchor.get(anchor_id, {})
        parent_anchor = next((anchor for anchor in parent_anchors if int(anchor["essay_id"]) == anchor_id), {})
        delta_qwk = float(row.get("delta_qwk_without_anchor", 0.0) or 0.0)
        delta_mae = float(row.get("delta_mae_without_anchor", 0.0) or 0.0)
        delta_high = float(row.get("delta_high_recall_without_anchor", 0.0) or 0.0)
        delta_tv = float(row.get("delta_score_tv_without_anchor", 0.0) or 0.0)
        loo_harm_score = delta_qwk - delta_mae + delta_high - delta_tv
        output_rows.append(
            {
                **row,
                "anchor_score": parent_anchor.get("gold_score"),
                "anchor_band": band_for(int(parent_anchor.get("gold_score", score_min)), score_min, score_max)
                if parent_anchor
                else "",
                "anchor_slot": score_slot_for(int(parent_anchor.get("gold_score", score_min)), score_min, score_max)
                if parent_anchor
                else "",
                "loo_eval_n": len(loo_items),
                "loo_eval_ids_hash": id_list_hash(sorted(loo_ids)),
                "parent_qwk": parent_metrics.get("qwk"),
                "parent_mae": parent_metrics.get("mae"),
                "parent_high_recall": parent_metrics.get("high_recall"),
                "parent_score_tv": parent_metrics.get("score_tv"),
                "without_anchor_qwk": metrics_wo.get("qwk"),
                "without_anchor_mae": metrics_wo.get("mae"),
                "without_anchor_high_recall": metrics_wo.get("high_recall"),
                "without_anchor_score_tv": metrics_wo.get("score_tv"),
                "loo_harm_score": loo_harm_score,
                "proxy_failure_type": proxy.get("anchor_failure_type"),
                "proxy_negative_influence_score": proxy.get("negative_influence_score"),
                "proxy_stability_score": proxy.get("stability_score"),
            }
        )
    output_rows.sort(
        key=lambda row: (
            -float(row.get("loo_harm_score", 0.0) or 0.0),
            -float(row.get("proxy_negative_influence_score", 0.0) or 0.0),
            int(row["anchor_id"]),
        )
    )
    return output_rows, loo_usage


def build_influence_child_alignment_rows(
    *,
    children: Sequence[Dict[str, Any]],
    child_metrics_list: Sequence[Dict[str, Any]],
    parent_metrics: Dict[str, Any],
    guard_rows: Sequence[Dict[str, Any]],
    proxy_influence_rows: Sequence[Dict[str, Any]],
    loo_rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    guard_by_id = {str(row.get("candidate_id")): row for row in guard_rows}
    proxy_by_id = {int(row["anchor_id"]): row for row in proxy_influence_rows if "anchor_id" in row}
    loo_by_id = {int(row["anchor_id"]): row for row in loo_rows if "anchor_id" in row}
    rows: List[Dict[str, Any]] = []
    for child, metrics in zip(children, child_metrics_list):
        child_id = str(child.get("candidate_id", ""))
        removed_id = child.get("removed_anchor_id")
        removed_id_int = int(removed_id) if removed_id not in (None, "") else None
        proxy = proxy_by_id.get(removed_id_int or -1, {})
        loo = loo_by_id.get(removed_id_int or -1, {})
        expected_metric = str(child.get("expected_repair_metric") or "")
        rows.append(
            {
                "candidate_id": child_id,
                "operator": child.get("operator"),
                "removed_anchor_id": removed_id_int,
                "added_anchor_id": child.get("added_anchor_id"),
                "target_slot": child.get("target_slot"),
                "proxy_failure_type": proxy.get("anchor_failure_type"),
                "proxy_negative_influence_score": proxy.get("negative_influence_score"),
                "loo_harm_score": loo.get("loo_harm_score"),
                "loo_vetoed": child.get("loo_vetoed", proxy.get("loo_vetoed")),
                "proxy_disagrees_with_loo": child.get("proxy_disagrees_with_loo", proxy.get("proxy_disagrees_with_loo")),
                "delta_qwk_without_anchor": loo.get("delta_qwk_without_anchor"),
                "child_delta_qwk": float(metrics.get("qwk", 0.0) or 0.0) - float(parent_metrics.get("qwk", 0.0) or 0.0),
                "child_delta_mae": float(metrics.get("mae", 0.0) or 0.0) - float(parent_metrics.get("mae", 0.0) or 0.0),
                "child_delta_high_recall": float(metrics.get("high_recall", 0.0) or 0.0)
                - float(parent_metrics.get("high_recall", 0.0) or 0.0),
                "expected_repair_metric": expected_metric,
                "child_delta_expected_metric": (
                    float(metrics.get(expected_metric, 0.0) or 0.0)
                    - float(parent_metrics.get(expected_metric, 0.0) or 0.0)
                    if expected_metric
                    else None
                ),
                "accepted_by_guard": guard_by_id.get(child_id, {}).get("accepted_by_guard"),
                "target_boundary_metric_improved": guard_by_id.get(child_id, {}).get("target_boundary_metric_improved"),
                "guard_reject_reasons": guard_by_id.get(child_id, {}).get("guard_reject_reasons"),
            }
        )
    return rows


def run_bapr_one(
    *,
    method: str,
    k: int,
    config: Dict[str, Any],
    fold: int,
    seed: int,
    train: Sequence[Dict],
    val: Sequence[Dict],
    test: Sequence[Dict],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    root_out: Path,
    split_hashes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    score_min = int(config["data"]["score_min"])
    score_max = int(config["data"]["score_max"])
    prompt_id = int(config["data"]["essay_set"])
    run_name = run_name_for(method, k)
    out_dir = root_out / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)

    val_diag, val_sel, split_meta = split_val_diag_sel(
        val,
        score_min,
        score_max,
        float(config.get("bapr", {}).get("val_diag_ratio", 0.5)),
    )
    write_json(out_dir / "bapr_val_split.json", split_meta)
    forbidden_ids = {int(x["essay_id"]) for x in val_diag} | {int(x["essay_id"]) for x in val_sel} | {int(x["essay_id"]) for x in test}

    is_bapr_si = method == "bapr_si_k_anchor" or str(config.get("bapr", {}).get("repair_mode", "")) == "stability_influence"
    default_parent_method = "stability_retrieval_k_anchor" if is_bapr_si else "retrieval_grounded_stratified_rep_k_anchor_v21"
    parent_init_method = str(config.get("bapr", {}).get("parent_init_method", default_parent_method))
    stability_rows: List[Dict[str, Any]] = []
    stability_trace: List[Dict[str, Any]] = []
    if is_bapr_si and parent_init_method in {"stability_retrieval_k_anchor", "stable_retrieval"}:
        parent_records, parent_trace, stability_rows, stability_trace = stability_retrieval_artifacts(
            train,
            val_diag,
            int(k),
            score_min,
            score_max,
            config,
            instruction,
            backend,
            out_dir,
        )
        write_csv(out_dir / "anchor_stability_scores.csv", stability_rows)
        write_jsonl(out_dir / "stability_trace.jsonl", stability_trace)
        parent_candidate_id = "BAPR-SI-A0"
        final_method_name = "BAPR-SI-A*"
    else:
        parent_records, parent_trace, parent_candidate_id, final_method_name = build_bapr_parent_bank(
            parent_init_method=parent_init_method,
            train=train,
            val_diag=val_diag,
            k=int(k),
            score_min=score_min,
            score_max=score_max,
            config=config,
            instruction=instruction,
            backend=backend,
            out_dir=out_dir,
        )
    parent_anchors = [anchor_record_to_bapr(a) for a in parent_records]
    parent_trace_path = out_dir / "anchor_selection_trace.jsonl"
    write_jsonl(parent_trace_path, parent_trace)
    parent_bank = bapr_anchor_bank_payload(
        method=parent_candidate_id,
        k=int(k),
        anchors=parent_anchors,
        score_min=score_min,
        score_max=score_max,
        prompt_id=prompt_id,
        split_hashes={**(split_hashes or {}), **split_meta},
        operator="PARENT",
        parent_anchor_bank_id="",
        trace_path=parent_trace_path,
    )
    parent_bank["candidate_id"] = parent_candidate_id
    parent_bank["bapr_parent_init_method"] = parent_init_method
    write_json(out_dir / "bapr_parent_anchor_bank.json", parent_bank)

    diag_rows, diag_usage = score_items(backend, val_diag, instruction, parent_records, score_min, score_max)
    failure_profile = compute_failure_profile(
        [r["gold_score"] for r in diag_rows],
        [r["pred_score"] for r in diag_rows],
        parent_anchors,
        score_min,
        score_max,
        parent_trace,
    )
    write_json(out_dir / "bapr_failure_profile.json", failure_profile)
    ranked = rank_repair_operators(failure_profile)
    influence_rows: List[Dict[str, Any]] = []
    influence_trace: List[Dict[str, Any]] = []
    loo_influence_rows: List[Dict[str, Any]] = []
    loo_usage: Dict[str, int] = {}
    if is_bapr_si:
        if not stability_rows:
            stability_cfg = config.get("anchor_budget", {}).get("stability_retrieval", {})
            stability_rows, stability_trace = estimate_anchor_stability(
                train,
                val_diag,
                k=int(k),
                score_min=score_min,
                score_max=score_max,
                n_bootstrap=int(stability_cfg.get("n_bootstrap", 8)),
                sample_ratio=float(stability_cfg.get("sample_ratio", 0.75)),
                seed=int(stability_cfg.get("seed", config.get("debug", {}).get("seed", 42))),
                per_band_top_n=int(stability_cfg.get("per_slot_top_n", stability_cfg.get("per_band_top_n", 8))),
                rank_variance_weight=float(stability_cfg.get("rank_variance_weight", 0.10)),
                redundancy_weight=float(stability_cfg.get("redundancy_weight", 0.15)),
            )
            write_csv(out_dir / "anchor_stability_scores.csv", stability_rows)
            write_jsonl(out_dir / "stability_trace.jsonl", stability_trace)
        influence_rows, influence_trace = estimate_proxy_influence(
            parent_anchors,
            train,
            val_diag,
            failure_profile,
            stability_rows,
            score_min=score_min,
            score_max=score_max,
        )
        write_csv(out_dir / "anchor_influence_scores.csv", influence_rows)
        write_jsonl(out_dir / "anchor_influence_trace.jsonl", influence_trace)
        loo_influence_rows, loo_usage = compute_bapr_si_loo_attribution(
            backend=backend,
            val_diag=val_diag,
            diag_rows=diag_rows,
            instruction=instruction,
            parent_records=parent_records,
            parent_anchors=parent_anchors,
            proxy_influence_rows=influence_rows,
            score_min=score_min,
            score_max=score_max,
            config=config,
        )
        write_csv_with_fields(
            out_dir / "anchor_loo_influence_scores.csv",
            loo_influence_rows,
            [
                "anchor_id",
                "anchor_score",
                "anchor_band",
                "anchor_slot",
                "loo_eval_n",
                "loo_eval_ids_hash",
                "parent_qwk",
                "without_anchor_qwk",
                "delta_qwk_without_anchor",
                "parent_mae",
                "without_anchor_mae",
                "delta_mae_without_anchor",
                "parent_high_recall",
                "without_anchor_high_recall",
                "delta_high_recall_without_anchor",
                "parent_score_tv",
                "without_anchor_score_tv",
                "delta_score_tv_without_anchor",
                "loo_harm_score",
                "proxy_failure_type",
                "proxy_negative_influence_score",
                "proxy_stability_score",
            ],
        )
        influence_rows = apply_loo_veto_to_proxy_influence(
            influence_rows,
            loo_influence_rows,
            enabled=bool(config.get("bapr", {}).get("influence", {}).get("loo_veto_enabled", True)),
        )
        write_csv(out_dir / "anchor_influence_scores.csv", influence_rows)
        children, repair_trace = generate_influence_repair_children(
            parent_anchors,
            train,
            val_diag,
            stability_rows,
            influence_rows,
            score_min=score_min,
            score_max=score_max,
            k=int(k),
            forbidden_ids=forbidden_ids,
            max_children=int(config.get("bapr", {}).get("max_children", 3)),
        )
        write_jsonl(out_dir / "bapr_si_repair_trace.jsonl", repair_trace)
    else:
        children, repair_trace = generate_repaired_children(
            parent_anchors,
            train,
            val_diag,
            failure_profile,
            ranked,
            score_min,
            score_max,
            int(k),
            forbidden_ids=forbidden_ids,
            max_children=int(config.get("bapr", {}).get("max_children", 3)),
        )
    for child in children:
        child["parent_id"] = parent_candidate_id
        child["bapr_parent_init_method"] = parent_init_method
    write_jsonl(out_dir / "bapr_repair_trace.jsonl", repair_trace)
    write_jsonl(out_dir / "bapr_repair_candidates.jsonl", children)

    parent_sel_rows, parent_sel_usage = score_items(backend, val_sel, instruction, parent_records, score_min, score_max)
    parent_metrics = metrics_with_anchor_stats(
        [r["gold_score"] for r in parent_sel_rows],
        [r["pred_score"] for r in parent_sel_rows],
        parent_anchors,
        score_min,
        score_max,
    )
    stability_lookup = stability_by_id(stability_rows) if is_bapr_si else {}

    def add_anchor_stability_metrics(metrics: Dict[str, Any], anchors: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not is_bapr_si:
            return metrics
        values = [
            float(stability_lookup.get(int(anchor["essay_id"]), {}).get("stability_score", 0.0) or 0.0)
            for anchor in anchors
        ]
        freqs = [
            float(stability_lookup.get(int(anchor["essay_id"]), {}).get("selection_frequency", 0.0) or 0.0)
            for anchor in anchors
        ]
        metrics["anchor_stability_score"] = float(np.mean(values)) if values else 0.0
        metrics["anchor_stability_min"] = float(min(values)) if values else 0.0
        metrics["anchor_selection_frequency_mean"] = float(np.mean(freqs)) if freqs else 0.0
        return metrics

    parent_metrics = add_anchor_stability_metrics(parent_metrics, parent_anchors)
    write_json(out_dir / "bapr_parent_metrics.json", parent_metrics)
    child_metrics_list = []
    child_sel_rows_list = []
    for child in children:
        child_records = [bapr_to_anchor_record(a) for a in child["anchors"]]
        rows, _ = score_items(backend, val_sel, instruction, child_records, score_min, score_max)
        child_sel_rows_list.append(rows)
        metrics = metrics_with_anchor_stats(
            [r["gold_score"] for r in rows],
            [r["pred_score"] for r in rows],
            child["anchors"],
            score_min,
            score_max,
        )
        metrics = add_anchor_stability_metrics(metrics, child["anchors"])
        child_metrics_list.append(metrics)

    guard = guarded_select_repaired_bank(
        parent_metrics,
        child_metrics_list,
        parent_bank,
        children,
        config,
        parent_eval_rows=parent_sel_rows,
        child_eval_rows_list=child_sel_rows_list,
        score_min=score_min,
        score_max=score_max,
    )
    write_csv(out_dir / "bapr_guarded_selection.csv", guard["selection_rows"])
    if is_bapr_si:
        write_csv_with_fields(
            out_dir / "anchor_influence_child_alignment.csv",
            build_influence_child_alignment_rows(
                children=children,
                child_metrics_list=child_metrics_list,
                parent_metrics=parent_metrics,
                guard_rows=guard["selection_rows"],
                proxy_influence_rows=influence_rows,
                loo_rows=loo_influence_rows,
            ),
            [
                "candidate_id",
                "operator",
                "removed_anchor_id",
                "added_anchor_id",
                "target_slot",
                "proxy_failure_type",
                "proxy_negative_influence_score",
                "loo_harm_score",
                "loo_vetoed",
                "proxy_disagrees_with_loo",
                "delta_qwk_without_anchor",
                "child_delta_qwk",
                "child_delta_mae",
                "child_delta_high_recall",
                "expected_repair_metric",
                "child_delta_expected_metric",
                "accepted_by_guard",
                "target_boundary_metric_improved",
                "guard_reject_reasons",
            ],
        )
    selected_bank = guard["selected_anchor_bank"]
    final_anchors = parent_anchors if selected_bank.get("candidate_id") is None else selected_bank.get("anchors", parent_anchors)
    if selected_bank.get("anchor_ids") == parent_bank["anchor_ids"]:
        final_anchors = parent_anchors
    final_records = [bapr_to_anchor_record(a) for a in final_anchors]
    final_trace_path = out_dir / "bapr_repair_trace.jsonl"
    final_bank = bapr_anchor_bank_payload(
        method=final_method_name,
        k=int(k),
        anchors=final_anchors,
        score_min=score_min,
        score_max=score_max,
        prompt_id=prompt_id,
        split_hashes={**(split_hashes or {}), **split_meta},
        operator=str(selected_bank.get("operator", "PARENT")),
        parent_anchor_bank_id=parent_bank["anchor_bank_id"],
        trace_path=final_trace_path,
    )
    final_bank["selected_reason"] = guard["selected_reason"]
    final_bank["bapr_parent_init_method"] = parent_init_method
    final_bank["parent_candidate_id"] = parent_candidate_id
    if is_bapr_si:
        final_bank["bapr_repair_mode"] = "stability_influence"
        final_bank["anchor_stability_score"] = guard["selected_metrics"].get("anchor_stability_score")
        final_bank["anchor_stability_min"] = guard["selected_metrics"].get("anchor_stability_min")
        final_bank["anchor_selection_frequency_mean"] = guard["selected_metrics"].get("anchor_selection_frequency_mean")
    write_json(out_dir / "bapr_final_anchor_bank.json", final_bank)

    write_json(out_dir / "anchor_bank.json", final_bank)
    write_json(
        out_dir / "anchor_metrics.json",
        {
            **final_bank,
            "anchor_count": len(final_records),
            "average_anchor_length": float(np.mean([a.token_length for a in final_records])) if final_records else 0.0,
            "selected_anchors": [asdict(a) for a in final_records],
            "anchor_replacement_count": len(set(parent_bank["anchor_ids"]) - set(final_bank["anchor_ids"])),
        },
    )

    t0 = time.time()
    final_sel_rows, final_sel_usage = score_items(backend, val_sel, instruction, final_records, score_min, score_max)
    test_rows, test_usage = score_items(backend, test, instruction, final_records, score_min, score_max)
    runtime = time.time() - t0
    pred_rows = [{"split": "val_diag_parent", **row} for row in diag_rows]
    pred_rows.extend({"split": "val_sel_final", **row} for row in final_sel_rows)
    pred_rows.extend({"split": "test", **row} for row in test_rows)
    write_csv(out_dir / "predictions.csv", pred_rows)
    write_csv(out_dir / "test_predictions.csv", [row for row in pred_rows if row["split"] == "test"])

    val_metrics = guard["selected_metrics"]
    test_metrics = score_boundary_metrics(
        [r["gold_score"] for r in test_rows],
        [r["pred_score"] for r in test_rows],
        score_min,
        score_max,
    )
    write_json(out_dir / "score_boundary_metrics.json", {"val": val_metrics, "test": test_metrics})
    dist_rows = []
    for split, metrics in [("val_sel", val_metrics), ("test", test_metrics)]:
        for score in range(score_min, score_max + 1):
            dist_rows.append(
                {
                    "split": split,
                    "score": score,
                    "gold_count": metrics["gold_distribution"].get(str(score), 0) if "gold_distribution" in metrics else None,
                    "pred_count": metrics["prediction_distribution"].get(str(score), 0) if "prediction_distribution" in metrics else None,
                    "per_score_recall": None,
                }
            )
    write_csv(out_dir / "prediction_distribution.csv", dist_rows)
    usage = {
        key: int(
            diag_usage.get(key, 0)
            + loo_usage.get(key, 0)
            + parent_sel_usage.get(key, 0)
            + final_sel_usage.get(key, 0)
            + test_usage.get(key, 0)
        )
        for key in set(diag_usage) | set(loo_usage) | set(parent_sel_usage) | set(final_sel_usage) | set(test_usage)
    }
    total_tokens = int(usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0) + usage.get("representation_tokens", 0))
    summary = {
        "method": method,
        "k": int(k),
        "exp_dir": str(out_dir),
        "val_qwk": float(val_metrics.get("qwk", 0.0) or 0.0),
        "test_qwk": test_metrics["qwk"],
        "mae": test_metrics["mae"],
        "high_recall": test_metrics["high_recall"],
        "max_recall": test_metrics["max_recall"],
        "SCI": test_metrics["score_compression_index"],
        "range_coverage": test_metrics["range_coverage"],
        "score_TV": test_metrics["score_tv"],
        "tokens": total_tokens,
        "runtime_sec": runtime,
        "anchor_count": len(final_records),
        "anchor_token_cost": final_bank["token_cost"],
        "anchor_slot_coverage": val_metrics.get("anchor_slot_coverage"),
        "anchor_required_slot_count": val_metrics.get("anchor_required_slot_count"),
        "missing_anchor_slots": val_metrics.get("missing_anchor_slots"),
        "representation_changed_anchor_choice": final_bank["anchor_ids"] != parent_bank["anchor_ids"],
        "representation_features_used": [
            "bapr_repair",
            "score_boundary_diagnostics",
            "anchor_stability_estimator",
            "anchor_influence_estimator",
        ] if is_bapr_si else ["bapr_repair", "score_boundary_diagnostics"],
        "anchor_stability_score": final_bank.get("anchor_stability_score"),
        "bapr_selected_reason": guard["selected_reason"],
        "bapr_parent_init_method": parent_init_method,
        "bapr_parent_candidate_id": parent_candidate_id,
        "resumed_from_existing_outputs": False,
    }
    write_json(out_dir / "run_summary.json", summary)
    (out_dir / "summary.md").write_text(
        "# Summary\n\n"
        "## Goal\nBAPR one-step anchor-bank repair under fixed instruction and fixed raw LLM scoring.\n\n"
        f"## Results\n- selected reason: {guard['selected_reason']}\n"
        f"- val_sel QWK: {summary['val_qwk']:.4f}\n- raw test QWK: {summary['test_qwk']:.4f}\n",
        encoding="utf-8",
    )
    return summary


def run_sapl_one(
    *,
    method: str,
    k: int,
    config: Dict[str, Any],
    fold: int,
    seed: int,
    train: Sequence[Dict],
    val: Sequence[Dict],
    test: Sequence[Dict],
    backend: Optional[LocalLlamaBackend],
    root_out: Path,
    split_hashes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    score_min = int(config["data"]["score_min"])
    score_max = int(config["data"]["score_max"])
    run_name = run_name_for(method, k)
    out_dir = root_out / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)

    val_diag, val_sel, split_meta = split_val_diag_sel(
        val,
        score_min,
        score_max,
        float(config.get("sapl", {}).get("val_diag_ratio", config.get("bapr", {}).get("val_diag_ratio", 0.5))),
    )
    write_json(out_dir / "sapl_val_split.json", split_meta)
    profile = protocol_profile_from_config(config, train, val_diag)
    candidate_specs = sapl_candidate_specs(config, profile, int(k))
    if not candidate_specs:
        raise ValueError("SAPL produced no protocol candidates.")

    candidate_rows: List[Dict[str, Any]] = []
    candidate_prediction_rows: List[Dict[str, Any]] = []
    candidate_cache: Dict[str, Dict[str, Any]] = {}
    for idx, spec in enumerate(candidate_specs):
        candidate_id = str(spec.get("candidate_id", f"sapl_c{idx+1}"))
        candidate_dir = out_dir / "candidates" / _safe_filename(candidate_id)
        candidate_dir.mkdir(parents=True, exist_ok=True)
        instruction_mode = str(spec.get("instruction_mode", "base"))
        anchor_method = str(spec.get("anchor_method", "scale_ladder_k_anchor"))
        candidate_k = int(spec.get("k", k))
        candidate_instruction = compose_instruction_protocol(config, instruction_mode, profile)
        anchors, trace, rep_changed, features = build_anchor_bank(
            anchor_method,
            candidate_k,
            train,
            val_diag,
            score_min,
            score_max,
            seed,
            config,
            candidate_instruction,
            backend,
            candidate_dir,
        )
        candidate_trace_path = candidate_dir / "anchor_selection_trace.jsonl"
        write_jsonl(candidate_trace_path, trace)
        candidate_bank = _anchor_bank_payload(
            method=anchor_method,
            k=candidate_k,
            anchors=anchors,
            score_min=score_min,
            score_max=score_max,
            trace_path=candidate_trace_path,
            representation_changed_anchor_choice=rep_changed,
            representation_features_used=features,
            extra={
                "candidate_id": candidate_id,
                "instruction_mode": instruction_mode,
                "sapl_profile": profile,
            },
        )
        write_json(candidate_dir / "anchor_bank.json", candidate_bank)
        candidate_cache[candidate_id] = {
            "spec": dict(spec),
            "instruction": candidate_instruction,
            "anchors": anchors,
            "trace": trace,
            "rep_changed": rep_changed,
            "features": list(features),
            "bank": candidate_bank,
        }
        val_sel_rows, usage = score_items(backend, val_sel, candidate_instruction, anchors, score_min, score_max)
        val_sel_metrics = metrics_from_scored_rows(val_sel_rows, score_min, score_max)
        stability = bootstrap_metric_stability(
            val_sel_rows,
            score_min,
            score_max,
            n_bootstrap=int(config.get("sapl", {}).get("selection_bootstrap", 5)),
            seed=seed + idx,
        )
        objective = sapl_selection_objective(
            val_sel_metrics,
            token_cost=int(candidate_bank.get("token_cost", 0) or 0),
            score_min=score_min,
            score_max=score_max,
            config=config,
            stability=stability,
        )
        for row in val_sel_rows:
            candidate_prediction_rows.append({"candidate_id": candidate_id, "split": "val_sel", **row})
        candidate_rows.append(
            {
                "candidate_id": candidate_id,
                "instruction_mode": instruction_mode,
                "anchor_method": anchor_method,
                "k": candidate_k,
                "val_sel_qwk": float(val_sel_metrics.get("qwk", 0.0) or 0.0),
                "val_sel_mae": float(val_sel_metrics.get("mae", 0.0) or 0.0),
                "val_sel_high_recall": float(val_sel_metrics.get("high_recall", 0.0) or 0.0),
                "val_sel_max_recall": float(val_sel_metrics.get("max_recall", 0.0) or 0.0),
                "val_sel_sci": float(val_sel_metrics.get("score_compression_index", 0.0) or 0.0),
                "val_sel_range_coverage": float(val_sel_metrics.get("range_coverage", 0.0) or 0.0),
                "val_sel_score_tv": float(val_sel_metrics.get("score_tv", 0.0) or 0.0),
                "bootstrap_qwk_mean": float(stability.get("qwk_mean", 0.0) or 0.0),
                "bootstrap_qwk_std": float(stability.get("qwk_std", 0.0) or 0.0),
                "bootstrap_qwk_lower": float(stability.get("qwk_lower", 0.0) or 0.0),
                "sapl_objective": float(objective),
                "anchor_count": len(anchors),
                "anchor_token_cost": int(candidate_bank.get("token_cost", 0) or 0),
                "anchor_ids": json.dumps([int(a.essay_id) for a in anchors]),
                "anchor_scores": json.dumps([int(a.gold_score) for a in anchors]),
                "representation_changed_anchor_choice": bool(rep_changed),
                "representation_features_used": json.dumps(list(features), ensure_ascii=False),
                "candidate_dir": str(candidate_dir),
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "representation_tokens": int(usage.get("representation_tokens", 0) or 0),
            }
        )

    write_jsonl(out_dir / "sapl_protocol_candidates.jsonl", candidate_rows)
    write_csv(out_dir / "sapl_selection.csv", candidate_rows)
    if candidate_prediction_rows:
        write_csv(out_dir / "sapl_candidate_val_sel_predictions.csv", candidate_prediction_rows)
    selected_row = max(candidate_rows, key=lambda row: float(row.get("sapl_objective", 0.0) or 0.0))
    selected_cache = candidate_cache[str(selected_row["candidate_id"])]
    selected_spec = selected_cache["spec"]
    selected_instruction = str(selected_cache["instruction"])
    selected_anchors = list(selected_cache["anchors"])
    selected_trace = list(selected_cache["trace"])
    selected_rep_changed = bool(selected_cache["rep_changed"])
    selected_features = list(selected_cache["features"])
    trace_path = out_dir / "anchor_selection_trace.jsonl"
    selected_trace = [
        {
            **row,
            "sapl_selected_candidate_id": selected_row["candidate_id"],
            "sapl_instruction_mode": selected_spec["instruction_mode"],
            "sapl_anchor_method": selected_spec["anchor_method"],
        }
        for row in selected_trace
    ]
    write_jsonl(trace_path, selected_trace)
    write_jsonl(out_dir / "representation_selection_trace.jsonl", selected_trace)
    write_csv(out_dir / "representation_anchor_scores.csv", selected_trace)
    selected_protocol_payload = {
        "method": method,
        "candidate_id": selected_row["candidate_id"],
        "instruction_mode": selected_spec["instruction_mode"],
        "anchor_method": selected_spec["anchor_method"],
        "k": int(selected_spec.get("k", k)),
        "sapl_objective": float(selected_row["sapl_objective"]),
        "val_sel_metrics": {key: selected_row[key] for key in selected_row if key.startswith("val_sel_")},
        "bootstrap": {
            "qwk_mean": selected_row["bootstrap_qwk_mean"],
            "qwk_std": selected_row["bootstrap_qwk_std"],
            "qwk_lower": selected_row["bootstrap_qwk_lower"],
        },
        "profile": profile,
        "instruction": selected_instruction,
        "anchor_ids": [int(a.essay_id) for a in selected_anchors],
        "anchor_scores": [int(a.gold_score) for a in selected_anchors],
        "split_hashes": split_hashes or {},
        "selection_note": "Selected only by V_sel metrics and validation-side bootstrap; test labels are not used.",
    }
    write_json(out_dir / "sapl_selected_protocol.json", selected_protocol_payload)

    bank_payload = _anchor_bank_payload(
        method=method,
        k=int(selected_spec.get("k", k)),
        anchors=selected_anchors,
        score_min=score_min,
        score_max=score_max,
        trace_path=trace_path,
        representation_changed_anchor_choice=selected_rep_changed,
        representation_features_used=selected_features,
        extra={
            "selected_candidate_id": selected_row["candidate_id"],
            "selected_instruction_mode": selected_spec["instruction_mode"],
            "selected_anchor_method": selected_spec["anchor_method"],
            "sapl_profile": profile,
            "sapl_objective": float(selected_row["sapl_objective"]),
        },
    )
    write_json(out_dir / "anchor_bank.json", bank_payload)
    write_json(
        out_dir / "anchor_metrics.json",
        {
            **bank_payload,
            "anchor_count": len(selected_anchors),
            "average_anchor_length": float(np.mean([a.token_length for a in selected_anchors])) if selected_anchors else 0.0,
            "selected_anchors": [asdict(a) for a in selected_anchors],
            "anchor_replacement_count": 0,
        },
    )

    t0 = time.time()
    val_rows, val_usage = score_items(backend, val, selected_instruction, selected_anchors, score_min, score_max)
    test_rows, test_usage = score_items(backend, test, selected_instruction, selected_anchors, score_min, score_max)
    runtime = time.time() - t0
    pred_rows = []
    for split, rows in [("val", val_rows), ("test", test_rows)]:
        for row in rows:
            pred_rows.append({"split": split, **row})
    write_csv(out_dir / "predictions.csv", pred_rows)
    val_metrics = metrics_from_scored_rows(val_rows, score_min, score_max)
    test_metrics = metrics_from_scored_rows(test_rows, score_min, score_max)
    write_json(out_dir / "score_boundary_metrics.json", {"val": val_metrics, "test": test_metrics, "selection_val": selected_protocol_payload["val_sel_metrics"]})
    dist_rows = []
    for split, metrics in [("val", val_metrics), ("test", test_metrics)]:
        for score in range(score_min, score_max + 1):
            dist_rows.append(
                {
                    "split": split,
                    "score": score,
                    "gold_count": metrics["gold_distribution"].get(str(score), 0),
                    "pred_count": metrics["prediction_distribution"].get(str(score), 0),
                    "per_score_recall": metrics["per_score_recall"].get(str(score)),
                }
            )
    write_csv(out_dir / "prediction_distribution.csv", dist_rows)
    usage = _merge_usage(val_usage, test_usage)
    total_tokens = int(usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0) + usage.get("representation_tokens", 0))
    summary = {
        "method": method,
        "k": int(selected_spec.get("k", k)),
        "exp_dir": str(out_dir),
        "val_qwk": val_metrics["qwk"],
        "test_qwk": test_metrics["qwk"],
        "mae": test_metrics["mae"],
        "high_recall": test_metrics["high_recall"],
        "max_recall": test_metrics["max_recall"],
        "SCI": test_metrics["score_compression_index"],
        "range_coverage": test_metrics["range_coverage"],
        "score_TV": test_metrics["score_tv"],
        "tokens": total_tokens + sum(int(row.get("prompt_tokens", 0) or 0) + int(row.get("completion_tokens", 0) or 0) + int(row.get("representation_tokens", 0) or 0) for row in candidate_rows),
        "runtime_sec": runtime,
        "anchor_count": len(selected_anchors),
        "anchor_token_cost": int(bank_payload.get("token_cost", 0) or 0),
        "representation_changed_anchor_choice": bool(selected_rep_changed),
        "representation_features_used": list(selected_features),
        "sapl_selected_candidate_id": selected_row["candidate_id"],
        "sapl_selected_instruction_mode": selected_spec["instruction_mode"],
        "sapl_selected_anchor_method": selected_spec["anchor_method"],
        "sapl_selected_objective": float(selected_row["sapl_objective"]),
        "sapl_val_sel_qwk": float(selected_row["val_sel_qwk"]),
        "resumed_from_existing_outputs": False,
    }
    write_json(out_dir / "run_summary.json", summary)
    md = [
        "# SAPL Summary\n\n",
        "## Goal\nScale-aware protocol learning over structured instruction protocols and budgeted anchor banks under fixed raw LLM scoring.\n\n",
        "## Selection\n",
        f"- selected candidate: {selected_row['candidate_id']}\n",
        f"- instruction mode: {selected_spec['instruction_mode']}\n",
        f"- anchor method: {selected_spec['anchor_method']}\n",
        f"- V_sel QWK: {float(selected_row['val_sel_qwk']):.4f}\n",
        f"- SAPL objective: {float(selected_row['sapl_objective']):.4f}\n",
        "- selection data: V_sel only; test is post-selection evaluation only\n\n",
        "## Results\n",
        f"- full-val QWK: {summary['val_qwk']:.4f}\n- raw test QWK: {summary['test_qwk']:.4f}\n",
        f"- MAE: {summary['mae']:.4f}\n- high recall: {summary['high_recall']:.4f}\n",
        f"- max recall: {summary['max_recall']:.4f}\n- SCI: {summary['SCI']:.4f}\n",
        f"- range coverage: {summary['range_coverage']:.4f}\n- score TV: {summary['score_TV']:.4f}\n\n",
        "## Audit Files\n",
        "- `sapl_protocol_candidates.jsonl`\n- `sapl_selection.csv`\n- `sapl_selected_protocol.json`\n- `sapl_candidate_val_sel_predictions.csv`\n",
    ]
    (out_dir / "summary.md").write_text("".join(md), encoding="utf-8")
    return summary


def run_oag_risk_controlled_one(
    *,
    method: str,
    k: int,
    config: Dict[str, Any],
    fold: int,
    seed: int,
    train: Sequence[Dict],
    val: Sequence[Dict],
    test: Sequence[Dict],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    root_out: Path,
    split_hashes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run OAG-RC: validation-side risk-controlled selection over anchor banks.

    Anchor candidates are constructed from train + V_diag only. V_sel is used
    only to select among already constructed protocols. Test labels are scored
    once after selection for attribution.
    """

    score_min = int(config["data"]["score_min"])
    score_max = int(config["data"]["score_max"])
    run_name = run_name_for(method, k)
    out_dir = root_out / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)

    rc_cfg = config.get("anchor_budget", {}).get("oag_risk_controlled", {})
    val_diag, val_sel, split_meta = split_val_diag_sel(
        val,
        score_min,
        score_max,
        float(rc_cfg.get("val_diag_ratio", config.get("bapr", {}).get("val_diag_ratio", 0.5))),
    )
    write_json(out_dir / "oag_rc_val_split.json", split_meta)

    candidate_specs = oag_risk_controlled_candidate_specs(config, int(k), seed)
    if not candidate_specs:
        raise ValueError("OAG-RC produced no candidate specs.")

    candidate_rows: List[Dict[str, Any]] = []
    candidate_prediction_rows: List[Dict[str, Any]] = []
    candidate_cache: Dict[str, Dict[str, Any]] = {}
    protocol_profile = protocol_profile_from_config(config, train, val_diag)
    t0_candidates = time.time()
    for idx, spec in enumerate(candidate_specs):
        candidate_id = str(spec["candidate_id"])
        candidate_dir = out_dir / "candidates" / _safe_filename(candidate_id)
        candidate_dir.mkdir(parents=True, exist_ok=True)
        candidate_config = _candidate_config_for_oag_rc(config, spec)
        anchor_method = str(spec["anchor_method"])
        instruction_mode = str(spec.get("instruction_mode", "base"))
        candidate_instruction = (
            instruction
            if instruction_mode in {"base", "config", "official_raw", "identity"}
            else compose_instruction_protocol(candidate_config, instruction_mode, protocol_profile)
        )
        candidate_k = int(spec.get("k", k))
        anchors, trace, rep_changed, features = build_anchor_bank(
            anchor_method,
            candidate_k,
            train,
            val_diag,
            score_min,
            score_max,
            seed,
            candidate_config,
            instruction,
            backend,
            candidate_dir,
        )
        trace_path = candidate_dir / "anchor_selection_trace.jsonl"
        write_jsonl(trace_path, trace)
        if (
            instruction_mode in {"base", "config", "official_raw", "identity"}
            and anchor_method == "ordinal_anchor_graph_k_anchor"
            and (candidate_dir / "oag_protocol.txt").exists()
        ):
            candidate_instruction = (candidate_dir / "oag_protocol.txt").read_text(encoding="utf-8")
        (candidate_dir / "candidate_instruction.txt").write_text(candidate_instruction, encoding="utf-8")
        candidate_bank = _anchor_bank_payload(
            method=anchor_method,
            k=candidate_k,
            anchors=anchors,
            score_min=score_min,
            score_max=score_max,
            trace_path=trace_path,
            representation_changed_anchor_choice=rep_changed,
            representation_features_used=features,
            extra={
                "candidate_id": candidate_id,
                "candidate_family": spec.get("candidate_family"),
                "instruction_mode": instruction_mode,
                "oag_rc_candidate_spec": spec,
            },
        )
        write_json(candidate_dir / "anchor_bank.json", candidate_bank)
        write_json(
            candidate_dir / "anchor_metrics.json",
            {
                **candidate_bank,
                "anchor_count": len(anchors),
                "average_anchor_length": float(np.mean([a.token_length for a in anchors])) if anchors else 0.0,
                "selected_anchors": [asdict(a) for a in anchors],
                "anchor_replacement_count": 0,
            },
        )

        val_sel_rows, usage = score_items(backend, val_sel, candidate_instruction, anchors, score_min, score_max)
        val_sel_metrics = metrics_from_scored_rows(val_sel_rows, score_min, score_max)
        val_diag_metrics: Dict[str, Any] = {}
        if bool(rc_cfg.get("diag_consistency_enabled", False)):
            val_diag_rows, diag_usage = score_items(backend, val_diag, candidate_instruction, anchors, score_min, score_max)
            val_diag_metrics = metrics_from_scored_rows(val_diag_rows, score_min, score_max)
            usage["prompt_tokens"] = int(usage.get("prompt_tokens", 0) or 0) + int(diag_usage.get("prompt_tokens", 0) or 0)
            usage["completion_tokens"] = int(usage.get("completion_tokens", 0) or 0) + int(diag_usage.get("completion_tokens", 0) or 0)
            for row in val_diag_rows:
                candidate_prediction_rows.append({"candidate_id": candidate_id, "split": "val_diag", **row})
        stability = bootstrap_metric_stability(
            val_sel_rows,
            score_min,
            score_max,
            n_bootstrap=int(rc_cfg.get("selection_bootstrap", 5)),
            seed=seed + idx,
        )
        objective_metrics = dict(val_sel_metrics)
        if val_diag_metrics:
            objective_metrics.update(
                {
                    "val_diag_qwk": float(val_diag_metrics.get("qwk", 0.0) or 0.0),
                    "val_diag_mae": float(val_diag_metrics.get("mae", 0.0) or 0.0),
                }
            )
        objective = oag_risk_controlled_selection_objective(
            objective_metrics,
            token_cost=int(candidate_bank.get("token_cost", 0) or 0),
            anchor_count=len(anchors),
            score_min=score_min,
            score_max=score_max,
            config=config,
            stability=stability,
        )
        for row in val_sel_rows:
            candidate_prediction_rows.append({"candidate_id": candidate_id, "split": "val_sel", **row})
        candidate_row = {
            "candidate_id": candidate_id,
            "candidate_family": spec.get("candidate_family"),
            "anchor_method": anchor_method,
            "instruction_mode": instruction_mode,
            "k": candidate_k,
            "anchor_selection_seed": int(spec.get("anchor_selection_seed", seed)),
            "val_sel_qwk": float(val_sel_metrics.get("qwk", 0.0) or 0.0),
            "val_sel_mae": float(val_sel_metrics.get("mae", 0.0) or 0.0),
            "val_sel_high_recall": float(val_sel_metrics.get("high_recall", 0.0) or 0.0),
            "val_sel_max_recall": float(val_sel_metrics.get("max_recall", 0.0) or 0.0),
            "val_sel_sci": float(val_sel_metrics.get("score_compression_index", 0.0) or 0.0),
            "val_sel_range_coverage": float(val_sel_metrics.get("range_coverage", 0.0) or 0.0),
            "val_sel_score_tv": float(val_sel_metrics.get("score_tv", 0.0) or 0.0),
            "val_diag_qwk": float(val_diag_metrics.get("qwk", 0.0) or 0.0) if val_diag_metrics else None,
            "val_diag_mae": float(val_diag_metrics.get("mae", 0.0) or 0.0) if val_diag_metrics else None,
            "val_diag_high_recall": float(val_diag_metrics.get("high_recall", 0.0) or 0.0) if val_diag_metrics else None,
            "val_diag_score_tv": float(val_diag_metrics.get("score_tv", 0.0) or 0.0) if val_diag_metrics else None,
            "diag_sel_qwk_gap": (
                abs(float(val_sel_metrics.get("qwk", 0.0) or 0.0) - float(val_diag_metrics.get("qwk", 0.0) or 0.0))
                if val_diag_metrics
                else None
            ),
            "bootstrap_qwk_mean": float(stability.get("qwk_mean", 0.0) or 0.0),
            "bootstrap_qwk_std": float(stability.get("qwk_std", 0.0) or 0.0),
            "bootstrap_qwk_lower": float(stability.get("qwk_lower", 0.0) or 0.0),
            "oag_rc_objective": float(objective),
            "anchor_count": len(anchors),
            "anchor_token_cost": int(candidate_bank.get("token_cost", 0) or 0),
            "anchor_ids": json.dumps([int(a.essay_id) for a in anchors]),
            "anchor_scores": json.dumps([int(a.gold_score) for a in anchors]),
            "representation_changed_anchor_choice": bool(rep_changed),
            "representation_features_used": json.dumps(list(features), ensure_ascii=False),
            "candidate_dir": str(candidate_dir),
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "representation_tokens": int(usage.get("representation_tokens", 0) or 0),
        }
        candidate_rows.append(candidate_row)
        candidate_cache[candidate_id] = {
            "spec": dict(spec),
            "instruction": candidate_instruction,
            "anchors": anchors,
            "trace": trace,
            "rep_changed": rep_changed,
            "features": list(features),
            "bank": candidate_bank,
            "candidate_dir": candidate_dir,
            "row": candidate_row,
        }

    candidate_rows = annotate_oag_risk_certificate_rows(candidate_rows, config=config, base_k=int(k))
    for row in candidate_rows:
        cached = candidate_cache.get(str(row.get("candidate_id")))
        if cached is not None:
            cached["row"] = row

    candidate_bank_rows = []
    for row in candidate_rows:
        cached = candidate_cache.get(str(row.get("candidate_id"))) or {}
        bank = dict(cached.get("bank") or {})
        bank.update(
            {
                "candidate_id": row.get("candidate_id"),
                "candidate_family": row.get("candidate_family"),
                "anchor_method": row.get("anchor_method"),
                "instruction_mode": row.get("instruction_mode"),
                "candidate_dir": row.get("candidate_dir"),
                "oag_rc_objective": row.get("oag_rc_objective"),
                "oag_rc_risk_certificate_pass": row.get("oag_rc_risk_certificate_pass"),
                "oag_rc_risk_reject_reasons": row.get("oag_rc_risk_reject_reasons"),
            }
        )
        candidate_bank_rows.append(bank)

    write_jsonl(out_dir / "oag_rc_candidates.jsonl", candidate_rows)
    write_jsonl(out_dir / "oag_rc_candidate_banks.jsonl", candidate_bank_rows)
    write_csv(out_dir / "oag_rc_selection.csv", candidate_rows)
    if candidate_prediction_rows:
        write_csv(out_dir / "oag_rc_candidate_val_sel_predictions.csv", candidate_prediction_rows)

    best_row, parent_row, selected_reason = choose_oag_risk_controlled_candidate(
        candidate_rows,
        config=config,
        base_k=int(k),
    )

    selected_cache = candidate_cache[str(best_row["candidate_id"])]
    selected_anchors = list(selected_cache["anchors"])
    selected_instruction = str(selected_cache["instruction"])
    selected_trace = [
        {
            **row,
            "oag_rc_selected_candidate_id": best_row["candidate_id"],
            "oag_rc_selected_reason": selected_reason,
        }
        for row in selected_cache["trace"]
    ]
    trace_path = out_dir / "anchor_selection_trace.jsonl"
    write_jsonl(trace_path, selected_trace)
    selected_candidate_dir = Path(selected_cache["candidate_dir"])
    for filename in [
        "ordinal_anchor_graph.json",
        "boundary_unreliability.csv",
        "boundary_budget_allocation.csv",
        "oag_anchor_selection_trace.jsonl",
        "oag_instruction_patch.json",
        "oag_protocol.txt",
        "oag_diagnostic_parent.json",
    ]:
        src = selected_candidate_dir / filename
        if src.exists():
            shutil.copy2(src, out_dir / filename)

    selected_protocol_payload = {
        "method": method,
        "candidate_id": best_row["candidate_id"],
        "selected_reason": selected_reason,
        "parent_candidate_id": parent_row["candidate_id"],
        "parent_selection_reason": parent_row.get("oag_rc_parent_selection_reason"),
        "fallback_candidate_id": parent_row["candidate_id"],
        "selected_vs_parent_val_sel_qwk_gain": float(best_row.get("val_sel_qwk", 0.0) or 0.0) - float(parent_row.get("val_sel_qwk", 0.0) or 0.0),
        "selected_vs_parent_bootstrap_lower_gain": float(best_row.get("bootstrap_qwk_lower", 0.0) or 0.0) - float(parent_row.get("bootstrap_qwk_lower", 0.0) or 0.0),
        "candidate_rows_path": str(out_dir / "oag_rc_selection.csv"),
        "val_sel_metrics": {key: best_row[key] for key in best_row if key.startswith("val_sel_")},
        "bootstrap": {
            "qwk_mean": best_row["bootstrap_qwk_mean"],
            "qwk_std": best_row["bootstrap_qwk_std"],
            "qwk_lower": best_row["bootstrap_qwk_lower"],
        },
        "oag_rc_objective": float(best_row["oag_rc_objective"]),
        "anchor_method": selected_cache["spec"]["anchor_method"],
        "instruction_mode": selected_cache["spec"].get("instruction_mode", "base"),
        "instruction": selected_instruction,
        "anchor_ids": [int(a.essay_id) for a in selected_anchors],
        "anchor_scores": [int(a.gold_score) for a in selected_anchors],
        "split_hashes": split_hashes or {},
        "selection_note": "OAG-RC constructs candidates from train + V_diag and selects with V_sel only. Test labels are post-selection evaluation only.",
    }
    write_json(out_dir / "oag_rc_selected_protocol.json", selected_protocol_payload)

    bank_payload = _anchor_bank_payload(
        method=method,
        k=int(best_row.get("k", k)),
        anchors=selected_anchors,
        score_min=score_min,
        score_max=score_max,
        trace_path=trace_path,
        representation_changed_anchor_choice=str(best_row["candidate_id"]) != str(parent_row["candidate_id"]),
        representation_features_used=[
            "ordinal_score_graph",
            "boundary_unreliability_estimator",
            "validation_risk_controlled_selection",
            "bootstrap_qwk_stability",
        ],
        extra={
            "selected_candidate_id": best_row["candidate_id"],
            "selected_reason": selected_reason,
            "parent_candidate_id": parent_row["candidate_id"],
            "parent_selection_reason": parent_row.get("oag_rc_parent_selection_reason"),
            "selected_anchor_method": selected_cache["spec"]["anchor_method"],
            "selected_instruction_mode": selected_cache["spec"].get("instruction_mode", "base"),
            "oag_rc_objective": float(best_row["oag_rc_objective"]),
            "oag_rc_candidate_count": len(candidate_rows),
        },
    )
    write_json(out_dir / "anchor_bank.json", bank_payload)
    write_json(
        out_dir / "anchor_metrics.json",
        {
            **bank_payload,
            "anchor_count": len(selected_anchors),
            "average_anchor_length": float(np.mean([a.token_length for a in selected_anchors])) if selected_anchors else 0.0,
            "selected_anchors": [asdict(a) for a in selected_anchors],
            "anchor_replacement_count": 0,
        },
    )

    t0 = time.time()
    val_rows, val_usage = score_items(backend, val, selected_instruction, selected_anchors, score_min, score_max)
    test_rows, test_usage = score_items(backend, test, selected_instruction, selected_anchors, score_min, score_max)
    runtime = time.time() - t0
    pred_rows = []
    for split, rows in [("val", val_rows), ("test", test_rows)]:
        for row in rows:
            pred_rows.append({"split": split, **row})
    write_csv(out_dir / "predictions.csv", pred_rows)
    val_metrics = metrics_from_scored_rows(val_rows, score_min, score_max)
    test_metrics = metrics_from_scored_rows(test_rows, score_min, score_max)
    diag_rows_for_audit = [row for row in val_rows if int(row["essay_id"]) in {int(x["essay_id"]) for x in val_diag}]
    sel_rows_for_audit = [row for row in val_rows if int(row["essay_id"]) in {int(x["essay_id"]) for x in val_sel}]
    metrics_payload = {
        "val": val_metrics,
        "test": test_metrics,
        "val_diag": metrics_from_scored_rows(diag_rows_for_audit, score_min, score_max),
        "val_sel": metrics_from_scored_rows(sel_rows_for_audit, score_min, score_max),
        "selection_val": selected_protocol_payload["val_sel_metrics"],
    }
    write_json(out_dir / "score_boundary_metrics.json", metrics_payload)
    dist_rows = []
    for split, metrics in [("val", val_metrics), ("test", test_metrics)]:
        for score in range(score_min, score_max + 1):
            dist_rows.append(
                {
                    "split": split,
                    "score": score,
                    "gold_count": metrics["gold_distribution"].get(str(score), 0),
                    "pred_count": metrics["prediction_distribution"].get(str(score), 0),
                    "per_score_recall": metrics["per_score_recall"].get(str(score)),
                }
            )
    write_csv(out_dir / "prediction_distribution.csv", dist_rows)
    usage = _merge_usage(val_usage, test_usage)
    candidate_tokens = sum(
        int(row.get("prompt_tokens", 0) or 0) + int(row.get("completion_tokens", 0) or 0) + int(row.get("representation_tokens", 0) or 0)
        for row in candidate_rows
    )
    total_tokens = int(usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0) + usage.get("representation_tokens", 0) + candidate_tokens)
    summary = {
        "method": method,
        "k": int(k),
        "selected_candidate_k": int(best_row.get("k", k)),
        "exp_dir": str(out_dir),
        "val_qwk": val_metrics["qwk"],
        "val_diag_qwk": metrics_payload["val_diag"].get("qwk"),
        "val_sel_qwk": metrics_payload["val_sel"].get("qwk"),
        "test_qwk": test_metrics["qwk"],
        "mae": test_metrics["mae"],
        "high_recall": test_metrics["high_recall"],
        "max_recall": test_metrics["max_recall"],
        "SCI": test_metrics["score_compression_index"],
        "range_coverage": test_metrics["range_coverage"],
        "score_TV": test_metrics["score_tv"],
        "tokens": total_tokens,
        "runtime_sec": runtime + (time.time() - t0_candidates),
        "anchor_count": len(selected_anchors),
        "anchor_token_cost": int(bank_payload.get("token_cost", 0) or 0),
        "representation_changed_anchor_choice": str(best_row["candidate_id"]) != str(parent_row["candidate_id"]),
        "representation_features_used": list(bank_payload["representation_features_used"]),
        "oag_rc_selected_candidate_id": best_row["candidate_id"],
        "oag_rc_selected_reason": selected_reason,
        "oag_rc_selected_objective": float(best_row["oag_rc_objective"]),
        "oag_rc_parent_candidate_id": parent_row["candidate_id"],
        "oag_rc_parent_selection_reason": parent_row.get("oag_rc_parent_selection_reason"),
        "oag_rc_selected_vs_parent_val_sel_qwk_gain": float(selected_protocol_payload["selected_vs_parent_val_sel_qwk_gain"]),
        "oag_rc_selected_vs_parent_bootstrap_lower_gain": float(selected_protocol_payload["selected_vs_parent_bootstrap_lower_gain"]),
        "oag_rc_candidate_count": len(candidate_rows),
        "resumed_from_existing_outputs": False,
    }
    write_json(out_dir / "run_summary.json", summary)
    md = [
        "# OAG-RC Summary\n\n",
        "## Goal\nRisk-controlled ordinal-anchor-graph selection under fixed raw LLM scoring.\n\n",
        "## Selection\n",
        f"- parent candidate: {parent_row['candidate_id']} ({parent_row.get('oag_rc_parent_selection_reason')})\n",
        f"- selected candidate: {best_row['candidate_id']}\n",
        f"- selected reason: {selected_reason}\n",
        f"- candidate count: {len(candidate_rows)}\n",
        "- selection data: V_sel only; test is post-selection evaluation only\n\n",
        "## Results\n",
        f"- val QWK: {summary['val_qwk']:.4f}\n- raw test QWK: {summary['test_qwk']:.4f}\n",
        f"- MAE: {summary['mae']:.4f}\n- high recall: {summary['high_recall']:.4f}\n",
        f"- SCI: {summary['SCI']:.4f}\n- score TV: {summary['score_TV']:.4f}\n\n",
        "## Required Outputs\n",
        "- `oag_rc_candidates.jsonl`\n- `oag_rc_selection.csv`\n- `oag_rc_selected_protocol.json`\n- `oag_rc_candidate_val_sel_predictions.csv`\n",
    ]
    (out_dir / "summary.md").write_text("".join(md), encoding="utf-8")
    return summary


def run_one(
    *,
    method: str,
    k: Optional[int],
    config: Dict[str, Any],
    fold: int,
    seed: int,
    train: Sequence[Dict],
    val: Sequence[Dict],
    test: Sequence[Dict],
    instruction: str,
    backend: Optional[LocalLlamaBackend],
    root_out: Path,
    split_hashes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if method == "oag_risk_controlled_k_anchor":
        if k is None:
            raise ValueError("oag_risk_controlled_k_anchor requires an explicit k value")
        return run_oag_risk_controlled_one(
            method=method,
            k=int(k),
            config=config,
            fold=fold,
            seed=seed,
            train=train,
            val=val,
            test=test,
            instruction=instruction,
            backend=backend,
            root_out=root_out,
            split_hashes=split_hashes,
        )
    if method == "sapl_k_anchor":
        if k is None:
            raise ValueError("sapl_k_anchor requires an explicit k value")
        return run_sapl_one(
            method=method,
            k=int(k),
            config=config,
            fold=fold,
            seed=seed,
            train=train,
            val=val,
            test=test,
            backend=backend,
            root_out=root_out,
            split_hashes=split_hashes,
        )
    if method in {"bapr_repair_k_anchor", "bapr_si_k_anchor"}:
        if k is None:
            raise ValueError(f"{method} requires an explicit k value")
        return run_bapr_one(
            method=method,
            k=int(k),
            config=config,
            fold=fold,
            seed=seed,
            train=train,
            val=val,
            test=test,
            instruction=instruction,
            backend=backend,
            root_out=root_out,
            split_hashes=split_hashes,
        )

    score_min = int(config["data"]["score_min"])
    score_max = int(config["data"]["score_max"])
    run_name = run_name_for(method, k)
    out_dir = root_out / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    selection_val = val
    val_diag_ids_for_audit: set[int] = set()
    val_sel_ids_for_audit: set[int] = set()
    if method in {"sisa_k_anchor", "coverage_first_sisa_k_anchor"} or method in OAG_METHODS:
        val_diag, val_sel, split_meta = split_val_diag_sel(
            val,
            score_min,
            score_max,
            float(config.get("sisa", config.get("bapr", {})).get("val_diag_ratio", config.get("bapr", {}).get("val_diag_ratio", 0.5))),
        )
        selection_val = val_diag
        if method == "coverage_first_sisa_k_anchor":
            split_name = "coverage_first_sisa_val_split.json"
        elif method in OAG_METHODS:
            split_name = "oag_val_split.json"
        else:
            split_name = "sisa_val_split.json"
        write_json(out_dir / split_name, split_meta)
        val_diag_ids_for_audit = {int(row["essay_id"]) for row in val_diag}
        val_sel_ids_for_audit = {int(row["essay_id"]) for row in val_sel}
    anchors, trace, rep_changed, features = build_anchor_bank(
        method, k, train, selection_val, score_min, score_max, seed, config, instruction, backend, out_dir
    )
    trace_path = out_dir / "anchor_selection_trace.jsonl"
    write_jsonl(trace_path, trace)
    if method in {
        "representation_guided_k_anchor",
        "stratified_rep_guided_k_anchor",
        "retrieval_grounded_stratified_rep_k_anchor",
        "retrieval_grounded_stratified_rep_k_anchor_v21",
        "retrieval_grounded_no_rep_k_anchor",
        "sisa_k_anchor",
        "coverage_first_sisa_k_anchor",
        "profile_adaptive_k_anchor",
    }:
        write_jsonl(out_dir / "representation_selection_trace.jsonl", trace)
        write_csv(out_dir / "representation_anchor_scores.csv", trace)
    if method == "stability_retrieval_k_anchor":
        write_jsonl(out_dir / "stability_selection_trace.jsonl", trace)
    bank = AnchorBank(
        anchor_bank_id=stable_hash({"method": method, "k": k, "anchors": [a.essay_id for a in anchors]}),
        method=method,
        k=int(k or len(anchors)),
        anchor_ids=[a.essay_id for a in anchors],
        score_coverage=score_coverage(anchors, score_min, score_max),
        token_cost=sum(a.token_length for a in anchors),
        score_range=[score_min, score_max],
        selection_trace_path=str(trace_path),
        representation_changed_anchor_choice=rep_changed,
        representation_features_used=features,
    )
    bank_payload = asdict(bank)
    if method == "coverage_first_sisa_k_anchor":
        bank_payload["target_score_ladder"] = trace[0].get("target_score_ladder", []) if trace else []
        bank_payload["exact_score_coverage"] = {
            str(row.get("target_score")): bool(row.get("exact_score_match"))
            for row in trace
            if row.get("selected_reason") != "coverage_first_sisa: no candidate available"
        }
        bank_payload["coverage_gaps"] = {
            str(row.get("target_score")): int(row.get("coverage_gap", 0) or 0)
            for row in trace
            if row.get("target_score") is not None
        }
    if method in OAG_METHODS:
        graph_path = out_dir / "ordinal_anchor_graph.json"
        allocation_path = out_dir / "boundary_budget_allocation.csv"
        boundary_path = out_dir / "boundary_unreliability.csv"
        protocol_path = out_dir / "oag_protocol.txt"
        bank_payload["ordinal_anchor_graph_path"] = str(graph_path)
        bank_payload["boundary_budget_allocation_path"] = str(allocation_path)
        bank_payload["boundary_unreliability_path"] = str(boundary_path)
        bank_payload["oag_protocol_path"] = str(protocol_path)
        bank_payload["boundary_allocated_targets"] = [
            {
                "target_score": row.get("target_score"),
                "role": row.get("role"),
                "edge_id": row.get("edge_id"),
                "boundary_unreliability_score": row.get("boundary_unreliability_score"),
            }
            for row in trace
            if row.get("selected")
        ]
    write_json(out_dir / "anchor_bank.json", bank_payload)
    write_json(
        out_dir / "anchor_metrics.json",
        {
            **bank_payload,
            "anchor_count": len(anchors),
            "average_anchor_length": float(np.mean([a.token_length for a in anchors])) if anchors else 0.0,
            "selected_anchors": [asdict(a) for a in anchors],
            "anchor_replacement_count": 0,
        },
    )

    scoring_instruction = instruction
    if method in OAG_METHODS and (out_dir / "oag_protocol.txt").exists():
        scoring_instruction = (out_dir / "oag_protocol.txt").read_text(encoding="utf-8")
    t0 = time.time()
    val_rows, val_usage = score_items(backend, val, scoring_instruction, anchors, score_min, score_max)
    test_rows, test_usage = score_items(backend, test, scoring_instruction, anchors, score_min, score_max)
    runtime = time.time() - t0
    pred_rows = []
    for split, rows in [("val", val_rows), ("test", test_rows)]:
        for row in rows:
            pred_rows.append({"split": split, **row})
    write_csv(out_dir / "predictions.csv", pred_rows)

    val_metrics = score_boundary_metrics(
        [r["gold_score"] for r in val_rows],
        [r["pred_score"] for r in val_rows],
        score_min,
        score_max,
    )
    test_metrics = score_boundary_metrics(
        [r["gold_score"] for r in test_rows],
        [r["pred_score"] for r in test_rows],
        score_min,
        score_max,
    )
    metrics_payload = {"val": val_metrics, "test": test_metrics}
    if val_diag_ids_for_audit or val_sel_ids_for_audit:
        diag_rows_for_audit = [row for row in val_rows if int(row["essay_id"]) in val_diag_ids_for_audit]
        sel_rows_for_audit = [row for row in val_rows if int(row["essay_id"]) in val_sel_ids_for_audit]
        metrics_payload["val_diag"] = score_boundary_metrics(
            [r["gold_score"] for r in diag_rows_for_audit],
            [r["pred_score"] for r in diag_rows_for_audit],
            score_min,
            score_max,
        )
        metrics_payload["val_sel"] = score_boundary_metrics(
            [r["gold_score"] for r in sel_rows_for_audit],
            [r["pred_score"] for r in sel_rows_for_audit],
            score_min,
            score_max,
        )
    write_json(out_dir / "score_boundary_metrics.json", metrics_payload)
    dist_rows = []
    for split, metrics in [("val", val_metrics), ("test", test_metrics)]:
        for score in range(score_min, score_max + 1):
            dist_rows.append(
                {
                    "split": split,
                    "score": score,
                    "gold_count": metrics["gold_distribution"].get(str(score), 0),
                    "pred_count": metrics["prediction_distribution"].get(str(score), 0),
                    "per_score_recall": metrics["per_score_recall"].get(str(score)),
                }
            )
    write_csv(out_dir / "prediction_distribution.csv", dist_rows)
    usage = {k: int(val_usage.get(k, 0) + test_usage.get(k, 0)) for k in set(val_usage) | set(test_usage)}
    total_tokens = int(usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0) + usage.get("representation_tokens", 0))
    summary = {
        "method": method,
        "k": int(k or len(anchors)),
        "exp_dir": str(out_dir),
        "val_qwk": val_metrics["qwk"],
        "val_diag_qwk": metrics_payload.get("val_diag", {}).get("qwk"),
        "val_sel_qwk": metrics_payload.get("val_sel", {}).get("qwk"),
        "test_qwk": test_metrics["qwk"],
        "mae": test_metrics["mae"],
        "high_recall": test_metrics["high_recall"],
        "max_recall": test_metrics["max_recall"],
        "SCI": test_metrics["score_compression_index"],
        "range_coverage": test_metrics["range_coverage"],
        "score_TV": test_metrics["score_tv"],
        "tokens": total_tokens,
        "runtime_sec": runtime,
        "anchor_count": len(anchors),
        "anchor_token_cost": bank.token_cost,
        "representation_changed_anchor_choice": rep_changed,
        "representation_features_used": features,
        "resumed_from_existing_outputs": False,
    }
    write_json(out_dir / "run_summary.json", summary)
    md = [
        "# Summary\n\n",
        "## Goal\nBudgeted anchor protocol baseline for raw LLM essay scoring.\n\n",
        "## Setup\n",
        f"- method: {method}\n- k: {summary['k']}\n- final_pace_calibrated: false\n- test-time calibration: none\n\n",
        "## Results\n",
        f"- val QWK: {summary['val_qwk']:.4f}\n- raw test QWK: {summary['test_qwk']:.4f}\n",
        f"- MAE: {summary['mae']:.4f}\n- high recall: {summary['high_recall']:.4f}\n",
        f"- max recall: {summary['max_recall']:.4f}\n- SCI: {summary['SCI']:.4f}\n",
        f"- range coverage: {summary['range_coverage']:.4f}\n- score TV: {summary['score_TV']:.4f}\n\n",
        "## Anchor Analysis\n",
        f"- selected anchor ids: {bank.anchor_ids}\n- score coverage: {bank.score_coverage}\n",
        f"- token cost: {bank.token_cost}\n- representation changed choice: {rep_changed}\n\n",
    ]
    (out_dir / "summary.md").write_text("".join(md), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/anchor_budget_phase1_p1.yaml")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--ks", nargs="*", type=int, default=None)
    parser.add_argument("--output-root", default=None, help="Reuse an existing experiment root and resume incomplete runs.")
    parser.add_argument("--split_manifest", default=None, help="Use fixed train/val/test essay IDs from a split manifest JSON.")
    parser.add_argument("--no-resume-existing", action="store_true", help="Recompute runs even if required outputs already exist.")
    parser.add_argument("--fake-scoring", action="store_true", help="Use deterministic fake scores and do not load the local LLM.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    if args.fake_scoring:
        config["fake_scoring"] = True
    seed = int(config.get("debug", {}).get("seed", 42 + args.fold))
    random.seed(seed)
    np.random.seed(seed)
    split_manifest_path = Path(args.split_manifest) if args.split_manifest else None
    train, val, test = load_asap_split(config, args.fold, split_manifest=split_manifest_path)
    split_hashes = split_hash_summary(train, val, test)
    if split_manifest_path is not None:
        config["fixed_split_manifest"] = {
            "path": str(split_manifest_path),
            **split_hashes,
        }
    instruction = instruction_from_config(config)
    methods = args.methods or list(config.get("anchor_budget", {}).get("methods", []))
    ks = args.ks or list(config.get("anchor_budget", {}).get("k_values", [3, 6, 9]))
    if args.output_root:
        out_root = Path(args.output_root)
    else:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        out_root = Path(config.get("output", {}).get("root", "logs/anchor_budget")) / f"phase1_p{config['data']['essay_set']}_fold{args.fold}_{timestamp}"
    out_root.mkdir(parents=True, exist_ok=True)
    write_json(out_root / "config.yaml.json", config)
    with open(out_root / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)

    plan = []
    for method in methods:
        if method in {"no_anchor", "full_static_anchor"}:
            plan.append((method, None))
        else:
            for k in ks:
                plan.append((method, int(k)))
    if args.dry_run:
        print(json.dumps({"output_root": str(out_root), "plan": plan, "split": split_hashes}, ensure_ascii=False, indent=2))
        return

    if args.fake_scoring:
        backend: Optional[LocalLlamaBackend] = None
        print("[AnchorBudget] Fake scoring enabled; local LLM will not be loaded.")
    else:
        backend = LocalLlamaBackend(
            config=config,
            model_path=config.get("pace", {}).get("model_path", config.get("model", {}).get("name")),
            dtype=config.get("pace", {}).get("dtype", "bfloat16"),
            load_in_4bit=bool(config.get("pace", {}).get("load_in_4bit", False)),
        )
    summaries = []
    for method, k in plan:
        run_dir = out_root / run_name_for(method, k)
        if not args.no_resume_existing and is_run_complete(run_dir, method):
            print(f"[AnchorBudget] Reusing completed {method} k={k} from {run_dir}")
            summaries.append(load_existing_run_summary(run_dir, method, k))
            continue
        print(f"[AnchorBudget] Running {method} k={k}")
        summaries.append(
            run_one(
                method=method,
                k=k,
                config=config,
                fold=args.fold,
                seed=seed,
                train=train,
                val=val,
                test=test,
                instruction=instruction,
                backend=backend,
                root_out=out_root,
                split_hashes=split_hashes,
            )
        )
    write_csv(out_root / "phase1_comparison_table.csv", summaries)
    write_curve_files(out_root, summaries)
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    if any(row["method"] in {"bapr_repair_k_anchor", "bapr_si_k_anchor"} for row in summaries):
        decision = bapr_decision(summaries)
        summary_text = render_bapr_summary(config, args.fold, out_root, summaries, decision)
        (out_root / "bapr_v1_summary.md").write_text(summary_text, encoding="utf-8")
        (logs_dir / "bapr_v1_summary.md").write_text(summary_text, encoding="utf-8")
    else:
        decision = phase1_decision(summaries)
        summary_text = render_phase1_summary(config, args.fold, out_root, summaries, decision)
        (out_root / "new_mainline_phase1_anchor_budget_summary.md").write_text(summary_text, encoding="utf-8")
        (logs_dir / "new_mainline_phase1_anchor_budget_summary.md").write_text(summary_text, encoding="utf-8")
    print(f"[AnchorBudget] Output root: {out_root}")
    print(f"[AnchorBudget] Decision: {decision['decision']} - {decision['reason']}")


def write_curve_files(out_root: Path, rows: Sequence[Dict[str, Any]]) -> None:
    curve_specs = {
        "qwk_vs_k.csv": "test_qwk",
        "high_recall_vs_k.csv": "high_recall",
        "sci_vs_k.csv": "SCI",
        "range_coverage_vs_k.csv": "range_coverage",
        "token_cost_vs_qwk.csv": "tokens",
    }
    for filename, metric in curve_specs.items():
        curve_rows = []
        for row in rows:
            curve_rows.append(
                {
                    "method": row["method"],
                    "k": row["k"],
                    "metric": metric,
                    "value": row.get(metric),
                    "test_qwk": row.get("test_qwk"),
                    "tokens": row.get("tokens"),
                }
            )
        write_csv(out_root / filename, curve_rows)


def phase1_decision(rows: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    by = {(r["method"], int(r["k"])): r for r in rows}
    sapl_rows = [r for r in rows if r["method"] == "sapl_k_anchor"]
    if sapl_rows:
        reasons = []
        for sapl in sapl_rows:
            k = int(sapl["k"])
            baselines = [
                row
                for row in [
                    by.get(("static_k_anchor", k)),
                    by.get(("retrieval_k_anchor", k)),
                    by.get(("scale_ladder_k_anchor", k)),
                ]
                if row
            ]
            if not baselines:
                reasons.append(f"SAPL k={k} completed without same-k baseline")
                continue
            best_base = max(baselines, key=lambda row: float(row.get("test_qwk", 0.0) or 0.0))
            boundary_gain = any(
                float(sapl.get(metric, 0.0) or 0.0) > float(best_base.get(metric, 0.0) or 0.0)
                for metric in ["high_recall", "SCI", "range_coverage"]
            ) or float(sapl.get("score_TV", 1.0) or 1.0) < float(best_base.get("score_TV", 1.0) or 1.0)
            qwk_close = float(sapl.get("test_qwk", 0.0) or 0.0) >= float(best_base.get("test_qwk", 0.0) or 0.0) - 0.03
            if qwk_close and boundary_gain:
                return {
                    "decision": "PASS",
                    "reason": f"SAPL k={k} is close to {best_base['method']} QWK and improves at least one boundary metric",
                }
            reasons.append(
                f"SAPL k={k} vs {best_base['method']}: test_qwk {sapl['test_qwk']:.4f}/{best_base['test_qwk']:.4f}, boundary_gain={boundary_gain}"
            )
        return {"decision": "INCONCLUSIVE", "reason": "; ".join(reasons)}
    oag_rows = [r for r in rows if r["method"] in (OAG_METHODS | {"oag_risk_controlled_k_anchor"})]
    if oag_rows:
        reasons = []
        for oag in oag_rows:
            k = int(oag["k"])
            baselines = [
                row
                for row in [
                    by.get(("static_k_anchor", k)),
                    by.get(("retrieval_k_anchor", k)),
                    by.get(("coverage_first_sisa_k_anchor", k)),
                    by.get(("scale_ladder_k_anchor", k)),
                ]
                if row
            ]
            if not baselines:
                reasons.append(f"OAG k={k} completed without same-k baseline")
                continue
            best_base = max(baselines, key=lambda row: float(row.get("test_qwk", 0.0) or 0.0))
            boundary_gain = any(
                float(oag.get(metric, 0.0) or 0.0) > float(best_base.get(metric, 0.0) or 0.0)
                for metric in ["high_recall", "SCI", "range_coverage"]
            ) or float(oag.get("score_TV", 1.0) or 1.0) < float(best_base.get("score_TV", 1.0) or 1.0)
            qwk_close = float(oag.get("test_qwk", 0.0) or 0.0) >= float(best_base.get("test_qwk", 0.0) or 0.0) - 0.03
            if qwk_close and boundary_gain:
                return {
                    "decision": "PASS",
                    "reason": f"OAG k={k} is close to {best_base['method']} QWK and improves at least one boundary metric",
                }
            reasons.append(
                f"OAG k={k} vs {best_base['method']}: test_qwk {oag['test_qwk']:.4f}/{best_base['test_qwk']:.4f}, boundary_gain={boundary_gain}"
            )
        return {"decision": "INCONCLUSIVE", "reason": "; ".join(reasons)}
    support = []
    for k in sorted({int(r["k"]) for r in rows if r["method"] != "full_static_anchor"}):
        rep = by.get(("representation_guided_k_anchor", k))
        if not rep:
            continue
        for baseline in ["static_k_anchor", "stratified_k_anchor", "retrieval_k_anchor"]:
            base = by.get((baseline, k))
            if base and (
                rep["val_qwk"] > base["val_qwk"]
                or rep["high_recall"] > base["high_recall"]
                or rep["SCI"] > base["SCI"]
                or rep["range_coverage"] > base["range_coverage"]
            ):
                support.append(f"rep k={k} improves over {baseline}")
    changed = any(r.get("representation_changed_anchor_choice") for r in rows if r["method"] == "representation_guided_k_anchor")
    if support and changed:
        return {"decision": "PASS", "reason": "; ".join(support[:4])}
    if support:
        return {"decision": "INCONCLUSIVE", "reason": "some metric improved, but representation did not change anchor choice"}
    return {"decision": "FAIL", "reason": "representation-guided anchors did not beat same-budget baselines"}


def bapr_decision(rows: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    bapr_rows = [row for row in rows if row["method"] in {"bapr_repair_k_anchor", "bapr_si_k_anchor"}]
    if not bapr_rows:
        return {"decision": "NO_BAPR_RUNS", "reason": "no BAPR method rows were found"}
    reasons = []
    for row in bapr_rows:
        selected = row.get("bapr_selected_reason", "")
        reasons.append(f"k={row.get('k')}: {selected or 'completed'}")
    return {
        "decision": "BAPR_RUN_COMPLETE",
        "reason": "; ".join(reasons),
    }


def render_phase1_summary(config: Dict[str, Any], fold: int, out_root: Path, rows: Sequence[Dict[str, Any]], decision: Dict[str, str]) -> str:
    commit = os.environ.get("WISE_PACE_COMMIT", "")
    lines = [
        "# Summary\n\n",
        "## Goal\n",
        "Test budgeted anchor protocol selection for raw LLM essay scoring under a fixed local model. "
        "OAG runs evaluate whether ordinal boundary-aware anchor allocation improves score-scale grounding.\n\n",
        "## Setup\n",
        f"- commit: `{commit}`\n",
        f"- model: `{config.get('model', {}).get('name')}`\n",
        f"- prompt / essay set: {config['data']['essay_set']}\n",
        f"- fold: {fold}\n",
        f"- seed: {config.get('debug', {}).get('seed')}\n",
        f"- split_manifest: `{config.get('fixed_split_manifest', {}).get('path', '')}`\n",
        f"- train_ids_hash: `{config.get('fixed_split_manifest', {}).get('train_ids_hash', '')}`\n",
        f"- val_ids_hash: `{config.get('fixed_split_manifest', {}).get('val_ids_hash', '')}`\n",
        f"- test_ids_hash: `{config.get('fixed_split_manifest', {}).get('test_ids_hash', '')}`\n",
        f"- methods: {config.get('anchor_budget', {}).get('methods')}\n",
        f"- k values: {config.get('anchor_budget', {}).get('k_values')}\n",
        "- anchor pool: train split only\n",
        "- final_pace_calibrated: false\n",
        "- parser: LocalLlamaBackend raw JSON score parser\n\n",
        "## Results Table\n",
        "| method | k | val_qwk | test_qwk | mae | high_recall | max_recall | SCI | range_coverage | score_TV | tokens | runtime_sec |\n",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['k']} | {r['val_qwk']:.4f} | {r['test_qwk']:.4f} | "
            f"{r['mae']:.4f} | {r['high_recall']:.4f} | {r['max_recall']:.4f} | "
            f"{r['SCI']:.4f} | {r['range_coverage']:.4f} | {r['score_TV']:.4f} | "
            f"{r['tokens']} | {r['runtime_sec']:.1f} |\n"
        )
    lines.extend(
        [
            "\n## Anchor Analysis\n",
            f"- combined output root: `{out_root}`\n",
            "- each run contains `anchor_bank.json`, `anchor_selection_trace.jsonl`, `anchor_metrics.json`, predictions, boundary metrics, and summary.\n",
            "- representation-guided runs record `representation_anchor_scores.csv` and `representation_selection_trace.jsonl`.\n\n",
            "- OAG runs record `ordinal_anchor_graph.json`, `boundary_unreliability.csv`, `boundary_budget_allocation.csv`, `oag_anchor_selection_trace.jsonl`, and `oag_protocol.txt`.\n\n",
            "## Score-Boundary Analysis\n",
            "- See each run's `score_boundary_metrics.json` and `prediction_distribution.csv` for compression, range usage, per-score recall, and high-tail under-scoring.\n\n",
            "## Decision\n",
            f"- {decision['decision']}: {decision['reason']}\n",
            f"- Can proceed: {'yes' if decision['decision'] == 'PASS' else 'no'}\n",
        ]
    )
    return "".join(lines)


def render_bapr_summary(config: Dict[str, Any], fold: int, out_root: Path, rows: Sequence[Dict[str, Any]], decision: Dict[str, str]) -> str:
    commit = os.environ.get("WISE_PACE_COMMIT", "")
    lines = [
        "# BAPR v1 Summary\n\n",
        "## Goal\n",
        "Run boundary-aware one-step anchor-bank repair under a fixed instruction and fixed raw scoring model. "
        "This summary does not apply the old representation-guided Phase 1 pass/fail logic.\n\n",
        "## Setup\n",
        f"- commit: `{commit}`\n",
        f"- model: `{config.get('model', {}).get('name')}`\n",
        f"- prompt / essay set: {config['data']['essay_set']}\n",
        f"- fold: {fold}\n",
        f"- seed: {config.get('debug', {}).get('seed')}\n",
        f"- methods: {config.get('anchor_budget', {}).get('methods')}\n",
        f"- k values: {config.get('anchor_budget', {}).get('k_values')}\n",
        f"- fake_scoring: {bool(config.get('fake_scoring', False))}\n",
        "- anchor pool: train split only; V_sel and test are excluded from repair candidates\n",
        "- final_pace_calibrated: false\n",
        "- test-time calibration: none\n\n",
        "## Results Table\n",
        "| method | k | val_sel_qwk | test_qwk | mae | high_recall | max_recall | SCI | range_coverage | score_TV | selected_reason | tokens | runtime_sec |\n",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|\n",
    ]
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['k']} | {r['val_qwk']:.4f} | {r['test_qwk']:.4f} | "
            f"{r['mae']:.4f} | {r['high_recall']:.4f} | {r['max_recall']:.4f} | "
            f"{r['SCI']:.4f} | {r['range_coverage']:.4f} | {r['score_TV']:.4f} | "
            f"{r.get('bapr_selected_reason', '')} | {r['tokens']} | {r['runtime_sec']:.1f} |\n"
        )
    lines.extend(
        [
            "\n## Required Outputs\n",
            f"- combined output root: `{out_root}`\n",
            "- each BAPR run writes `bapr_parent_anchor_bank.json`, `bapr_parent_metrics.json`, "
            "`bapr_failure_profile.json`, `bapr_repair_candidates.jsonl`, "
            "`bapr_guarded_selection.csv`, `bapr_final_anchor_bank.json`, and `bapr_repair_trace.jsonl`.\n\n",
            "## Decision\n",
            f"- {decision['decision']}: {decision['reason']}\n",
            "- This is a pipeline validity decision only; it is not a full-fold or main-claim decision.\n",
        ]
    )
    return "".join(lines)


if __name__ == "__main__":
    main()
