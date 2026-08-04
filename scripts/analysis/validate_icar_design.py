"""Local validation probes for ICAR model design.

This script is intentionally LLM-free. It reads completed APRC/OAG candidate
logs, reconstructs fold-0 ASAP train pools, and tests whether the proposed
ICAR direction is structurally justified before spending GPU time.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_ROOT = REPO_ROOT / "logs" / "anchor_budget_fullfold_aprc_oag"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "logs" / "icar_design_validation"

PROMPT_SCORE_RANGES = {
    1: (2, 12),
    2: (1, 6),
    3: (0, 3),
    4: (0, 3),
    5: (0, 4),
    6: (0, 4),
    7: (2, 24),
    8: (0, 60),
}


def score_band_label(score: int, score_min: int, score_max: int) -> str:
    low_max = math.floor(score_min + (score_max - score_min) / 3.0)
    high_min = math.ceil(score_min + 2.0 * (score_max - score_min) / 3.0)
    if score <= low_max:
        return "low"
    if score >= high_min:
        return "high"
    return "mid"


def score_band_labels(items: Sequence[Dict[str, Any]], score_min: int, score_max: int) -> List[str]:
    return [score_band_label(int(x["domain1_score"]), score_min, score_max) for x in items]


def token_len(text: str) -> int:
    return len(str(text).split())


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def parse_jsonish_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


def read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_asap_prompt(prompt: int) -> List[Dict[str, Any]]:
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    path = REPO_ROOT / "data" / "raw" / "training_set_rel3.tsv"
    df = pd.read_csv(path, sep="\t", encoding="latin-1")
    df = df[df["essay_set"] == int(prompt)]
    rows = []
    for _, row in df.iterrows():
        score = int(row["domain1_score"])
        if score_min <= score <= score_max:
            rows.append(
                {
                    "essay_id": int(row["essay_id"]),
                    "essay_text": str(row["essay"]),
                    "domain1_score": score,
                }
            )
    return rows


def load_fold0_split(prompt: int, fold: int = 0) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Mirror the non-debug split used by run_anchor_budget_experiment.py.
    fold defaults to 0 (the audited fold); fold>0 selects another CV fold's test set
    for the single-fold robustness check (same 5-fold StratifiedKFold, random_state=42)."""
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    all_data = load_asap_prompt(prompt)
    labels = score_band_labels(all_data, score_min, score_max)
    try:
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(all_data, labels))
    except Exception as e:
        import warnings
        warnings.warn(f"[load_fold0_split] StratifiedKFold failed for prompt {prompt}: {e}; falling back to KFold")
        folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(all_data))
    train_val_idx, test_idx = folds[fold % len(folds)]
    train_val = [all_data[i] for i in train_val_idx]
    test = [all_data[i] for i in test_idx]
    train_val_labels = score_band_labels(train_val, score_min, score_max)
    try:
        train, val = train_test_split(
            train_val,
            test_size=0.2,
            stratify=train_val_labels,
            random_state=42,
        )
        return list(train), list(val), test
    except Exception as e:
        import warnings
        warnings.warn(f"[load_fold0_split] stratified train_test_split failed for prompt {prompt}: {e}; using 80/20 slice")
        split = int(len(train_val) * 0.8)
        return train_val[:split], train_val[split:], test


def parse_run_meta(path: Path) -> Optional[Dict[str, int]]:
    for part in path.parts:
        match = re.match(r"p(\d+)_fold(\d+)_seed(\d+)$", part)
        if match:
            return {
                "prompt": int(match.group(1)),
                "fold": int(match.group(2)),
                "seed": int(match.group(3)),
            }
    return None


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def candidate_feature(row: Dict[str, Any], prompt: int) -> Dict[str, Any]:
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    span = max(1, score_max - score_min)
    scores = [int(x) for x in parse_jsonish_list(row.get("anchor_scores"))]
    ids = [int(x) for x in parse_jsonish_list(row.get("anchor_ids"))]
    high_min = math.ceil(score_min + 2.0 * span / 3.0)
    low_max = math.floor(score_min + span / 3.0)
    score_span = (max(scores) - min(scores)) if scores else 0
    return {
        "anchor_ids_parsed": ids,
        "anchor_scores_parsed": scores,
        "n_levels": len(set(scores)),
        "score_span_norm": score_span / span,
        "has_min": int(bool(scores) and min(scores) <= score_min),
        "has_max": int(bool(scores) and max(scores) >= score_max),
        "low_anchor_frac": float(sum(1 for s in scores if s <= low_max) / max(1, len(scores))),
        "high_anchor_frac": float(sum(1 for s in scores if s >= high_min) / max(1, len(scores))),
        "mid_anchor_frac": float(sum(1 for s in scores if low_max < s < high_min) / max(1, len(scores))),
    }


def failure_profile(row: Dict[str, Any], prompt: int) -> List[str]:
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    span = max(1, score_max - score_min)
    failures = []
    high_recall = safe_float(row.get("val_sel_high_recall"), 1.0)
    max_recall = safe_float(row.get("val_sel_max_recall"), 1.0)
    sci = safe_float(row.get("val_sel_sci"), 1.0)
    range_cov = safe_float(row.get("val_sel_range_coverage"), 1.0)
    qwk_gap = abs(safe_float(row.get("diag_sel_qwk_gap"), 0.0))
    boot_std = safe_float(row.get("bootstrap_qwk_std"), 0.0)
    if max_recall <= 0.0 or high_recall < 0.2:
        failures.append("high_tail_under_scoring")
    if sci < 0.8:
        failures.append("scale_compression")
    if range_cov < min(0.75, max(0.35, 9.0 / (span + 1.0))):
        failures.append("range_underuse")
    if qwk_gap > 0.30:
        failures.append("split_inconsistency")
    if boot_std > 0.06:
        failures.append("bootstrap_instability")
    return failures


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) < 3 or len(y) < 3:
        return float("nan")
    xr = pd.Series(x).rank(method="average").to_numpy(dtype=float)
    yr = pd.Series(y).rank(method="average").to_numpy(dtype=float)
    if float(np.std(xr)) == 0.0 or float(np.std(yr)) == 0.0:
        return float("nan")
    return float(np.corrcoef(xr, yr)[0, 1])


def select_candidate_for_run(rows: Sequence[Dict[str, Any]], summary: Dict[str, Any]) -> Dict[str, Any]:
    selected_id = summary.get("oag_rc_selected_candidate_id")
    if selected_id:
        for row in rows:
            if row.get("candidate_id") == selected_id:
                return row
    cert = [r for r in rows if bool(r.get("oag_rc_risk_certificate_pass"))]
    if cert:
        return max(cert, key=lambda r: safe_float(r.get("oag_rc_objective"), -999.0))
    return max(rows, key=lambda r: safe_float(r.get("oag_rc_objective"), -999.0)) if rows else {}


def same_budget_parent(rows: Sequence[Dict[str, Any]], summary: Dict[str, Any], k: int = 9) -> Dict[str, Any]:
    parent_id = summary.get("oag_rc_parent_candidate_id")
    if parent_id:
        for row in rows:
            if row.get("candidate_id") == parent_id:
                return row
    k_rows = [r for r in rows if int(r.get("k") or 0) == k]
    cert = [r for r in k_rows if bool(r.get("oag_rc_risk_certificate_pass"))]
    pool = cert or k_rows
    return max(pool, key=lambda r: safe_float(r.get("oag_rc_objective"), -999.0)) if pool else {}


def candidate_k(row: Dict[str, Any], default: int = 0) -> int:
    try:
        return int(row.get("k") or row.get("anchor_count") or default or 0)
    except Exception:
        return int(default or 0)


def best_expanded_reference(rows: Sequence[Dict[str, Any]], k: int = 9) -> Dict[str, Any]:
    """Return the strongest larger-budget candidate as a distillation reference."""
    expanded = [row for row in rows if candidate_k(row, default=k) > int(k)]
    if not expanded:
        return {}
    return max(
        expanded,
        key=lambda row: (
            safe_float(row.get("oag_rc_objective"), -999.0),
            safe_float(row.get("val_sel_qwk"), -999.0),
            safe_float(row.get("bootstrap_qwk_lower"), -999.0),
            -safe_float(row.get("anchor_token_cost"), 999999.0),
        ),
    )


def rows_by_id(rows: Iterable[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    return {int(x["essay_id"]): x for x in rows}


def score_quality(bank: Sequence[Dict[str, Any]], score_min: int, score_max: int) -> Dict[str, Any]:
    scores = [int(x["domain1_score"]) for x in bank]
    span = max(1, score_max - score_min)
    high_min = math.ceil(score_min + 2.0 * span / 3.0)
    low_max = math.floor(score_min + span / 3.0)
    counts = Counter(scores)
    return {
        "scores": scores,
        "n": len(bank),
        "n_levels": len(counts),
        "span_norm": ((max(scores) - min(scores)) / span) if scores else 0.0,
        "has_min": bool(scores) and min(scores) <= score_min,
        "has_max": bool(scores) and max(scores) >= score_max,
        "low_count": sum(1 for s in scores if s <= low_max),
        "mid_count": sum(1 for s in scores if low_max < s < high_min),
        "high_count": sum(1 for s in scores if s >= high_min),
        "token_cost": sum(token_len(x["essay_text"]) for x in bank),
    }


def pick_by_score(
    train: Sequence[Dict[str, Any]],
    scores: Sequence[int],
    forbidden: set[int],
    limit: int,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    by_score: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in train:
        if int(row["essay_id"]) in forbidden:
            continue
        by_score[int(row["domain1_score"])].append(row)
    picks = []
    for score in scores:
        options = sorted(
            [x for x in by_score.get(int(score), []) if int(x["essay_id"]) not in forbidden],
            key=lambda x: (token_len(x["essay_text"]), int(x["essay_id"])),
        )
        if options:
            pick = options[(offset + len(picks)) % len(options)]
            picks.append(pick)
            forbidden.add(int(pick["essay_id"]))
        if len(picks) >= limit:
            break
    return picks


def ladder_scores(all_scores: Sequence[int], k: int, offset: int = 0) -> List[int]:
    """Return a deterministic score scaffold that always keeps both extremes."""
    scores = sorted(set(int(x) for x in all_scores))
    if not scores:
        return []
    if len(scores) <= k:
        return scores
    interior = scores[1:-1]
    n_inner = max(0, k - 2)
    if n_inner <= 0:
        return [scores[0], scores[-1]][:k]
    if len(interior) <= n_inner:
        chosen = list(interior)
    else:
        raw = np.linspace(0, len(interior) - 1, n_inner)
        chosen_idx = []
        for i, idx in enumerate(raw):
            base = int(round(float(idx)))
            # Small deterministic jitter creates multiple candidate banks while
            # preserving full-scale coverage.
            jitter = ((offset + i) % 3) - 1
            chosen_idx.append(max(0, min(len(interior) - 1, base + jitter)))
        chosen = [interior[i] for i in sorted(set(chosen_idx))]
        cursor = 0
        while len(chosen) < n_inner and cursor < len(interior):
            val = interior[cursor]
            if val not in chosen:
                chosen.append(val)
            cursor += 1
    result = sorted(set([scores[0], *chosen, scores[-1]]))
    if len(result) < min(k, len(scores)):
        for score in scores:
            if score not in result:
                result.append(score)
            if len(result) >= min(k, len(scores)):
                break
    return sorted(result)[:k]


def scaffold_bank(
    train: Sequence[Dict[str, Any]],
    target_scores: Sequence[int],
    forbidden: set[int],
    k: int,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    bank = pick_by_score(train, target_scores, forbidden, k, offset=offset)
    if len(bank) < k:
        available_scores = sorted({int(x["domain1_score"]) for x in train})
        bank.extend(pick_by_score(train, ladder_scores(available_scores, k), forbidden, k - len(bank), offset=offset))
    return bank[:k]


def parent_conditioned_scaffold_bank(
    train: Sequence[Dict[str, Any]],
    target_scores: Sequence[int],
    parent_bank: Sequence[Dict[str, Any]],
    failure: str,
    score_min: int,
    score_max: int,
    k: int,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    """Fill a score scaffold while retaining parent anchors outside the repair focus."""
    span = max(1, score_max - score_min)
    high_min = math.ceil(score_min + 2.0 * span / 3.0)
    low_max = math.floor(score_min + span / 3.0)
    parent_by_score: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for anchor in parent_bank:
        parent_by_score[int(anchor["domain1_score"])].append(anchor)
    for rows in parent_by_score.values():
        rows.sort(key=lambda x: (token_len(x["essay_text"]), int(x["essay_id"])))

    bank = []
    used: set[int] = set()
    for i, score in enumerate(target_scores):
        score = int(score)
        keep_parent = False
        if failure == "high_tail_under_scoring":
            keep_parent = score < high_min
        elif failure == "range_underuse":
            keep_parent = low_max < score < high_min
        elif failure == "bootstrap_instability":
            keep_parent = False
        elif failure == "scale_compression":
            keep_parent = False
        elif failure == "split_inconsistency":
            keep_parent = False
        if keep_parent and parent_by_score.get(score):
            options = [x for x in parent_by_score[score] if int(x["essay_id"]) not in used]
            if options:
                pick = options[(offset + i) % len(options)]
                bank.append(pick)
                used.add(int(pick["essay_id"]))
                continue

        pick = pick_by_score(train, [score], used, 1, offset=offset + i)
        if pick:
            bank.extend(pick)

    if len(bank) < k:
        bank.extend(pick_by_score(train, target_scores, used, k - len(bank), offset=offset))
    return bank[:k]


def conservative_tail_swap_bank(
    train: Sequence[Dict[str, Any]],
    parent_bank: Sequence[Dict[str, Any]],
    all_scores: Sequence[int],
    score_min: int,
    score_max: int,
    k: int,
    offset: int = 0,
    n_new: int = 2,
) -> List[Dict[str, Any]]:
    """Repair high-tail failures by swapping in only a few new high anchors."""
    span = max(1, score_max - score_min)
    high_min = math.ceil(score_min + 2.0 * span / 3.0)
    n_new = max(2, min(n_new, max(2, k // 3)))
    used: set[int] = set()

    # Keep the lower and middle scale stable; replace high-band evidence first
    # because the failure says the current high-tail anchors are uninformative.
    stable_parent = sorted(
        parent_bank,
        key=lambda x: (
            int(x["domain1_score"]) >= high_min,
            token_len(x["essay_text"]),
            int(x["essay_id"]),
        ),
    )[: max(0, k - n_new)]
    bank = []
    for row in stable_parent:
        essay_id = int(row["essay_id"])
        if essay_id not in used:
            bank.append(row)
            used.add(essay_id)

    high_scores = [s for s in sorted(set(int(x) for x in all_scores)) if s >= high_min]
    # Prioritize the maximum score and rotate the remaining high band.
    if high_scores:
        high_scores = [high_scores[-1], *high_scores[:-1]]
    rotated = high_scores[offset:] + high_scores[:offset]
    new_tail = pick_by_score(train, rotated + rotated, used, k - len(bank), offset=offset)
    bank.extend(new_tail)

    if len(bank) < k:
        scaffold = ladder_scores(all_scores, k, offset=offset)
        bank.extend(pick_by_score(train, scaffold, used, k - len(bank), offset=offset))
    return bank[:k]


def pick_from_bank_by_score(
    bank: Sequence[Dict[str, Any]],
    scores: Sequence[int],
    used: set[int],
    limit: int,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    by_score: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in bank:
        if int(row["essay_id"]) in used:
            continue
        by_score[int(row["domain1_score"])].append(row)
    for rows in by_score.values():
        rows.sort(key=lambda x: (token_len(x["essay_text"]), int(x["essay_id"])))

    picks: List[Dict[str, Any]] = []
    for score in scores:
        options = [x for x in by_score.get(int(score), []) if int(x["essay_id"]) not in used]
        if not options:
            continue
        pick = options[(offset + len(picks)) % len(options)]
        picks.append(pick)
        used.add(int(pick["essay_id"]))
        if len(picks) >= limit:
            break
    return picks


def expanded_distillation_bank(
    train: Sequence[Dict[str, Any]],
    reference_row: Dict[str, Any],
    parent_bank: Sequence[Dict[str, Any]],
    score_min: int,
    score_max: int,
    k: int,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    """Compress a strong expanded candidate into a same-budget k bank."""
    train_by_id = rows_by_id(train)
    ref_ids = [int(x) for x in parse_jsonish_list(reference_row.get("anchor_ids"))]
    reference_bank = [train_by_id[x] for x in ref_ids if x in train_by_id]
    if len(reference_bank) < k:
        return []

    used: set[int] = set()
    ref_scores = sorted({int(x["domain1_score"]) for x in reference_bank})
    if offset % 3 == 0:
        target_scores = ladder_scores(ref_scores, k, offset=offset)
        bank = pick_from_bank_by_score(reference_bank, target_scores, used, k, offset=offset)
    elif offset % 3 == 1:
        # Keep high-signal parent anchors, then fill missing scale support from
        # the expanded reference. This tests whether k19 gains can be compressed
        # without discarding the stable parent core.
        span = max(1, score_max - score_min)
        high_min = math.ceil(score_min + 2.0 * span / 3.0)
        stable_parent = sorted(
            parent_bank,
            key=lambda x: (
                int(x["domain1_score"]) < high_min,
                token_len(x["essay_text"]),
                int(x["essay_id"]),
            ),
        )[: max(0, k // 2)]
        bank = []
        for row in stable_parent:
            essay_id = int(row["essay_id"])
            if essay_id not in used:
                bank.append(row)
                used.add(essay_id)
        target_scores = ladder_scores(ref_scores, k, offset=offset)
        bank.extend(pick_from_bank_by_score(reference_bank, target_scores, used, k - len(bank), offset=offset))
    else:
        # Quantile compression over the expanded candidate's actual anchor
        # order, keeping both ends of the score scale when present.
        sorted_ref = sorted(reference_bank, key=lambda x: (int(x["domain1_score"]), token_len(x["essay_text"]), int(x["essay_id"])))
        raw_idx = np.linspace(0, len(sorted_ref) - 1, k)
        chosen_idx = []
        for i, idx in enumerate(raw_idx):
            jitter = ((offset + i) % 3) - 1
            chosen_idx.append(max(0, min(len(sorted_ref) - 1, int(round(float(idx))) + jitter)))
        bank = []
        for idx in chosen_idx:
            row = sorted_ref[idx]
            essay_id = int(row["essay_id"])
            if essay_id not in used:
                bank.append(row)
                used.add(essay_id)

    if len(bank) < k:
        target_scores = ladder_scores(ref_scores, k, offset=offset)
        bank.extend(pick_from_bank_by_score(reference_bank, target_scores, used, k - len(bank), offset=offset))
    if len(bank) < k:
        all_scores = sorted({int(x["domain1_score"]) for x in train})
        bank.extend(pick_by_score(train, ladder_scores(all_scores, k, offset=offset), used, k - len(bank), offset=offset))
    return bank[:k]


def repair_proposals(
    train: Sequence[Dict[str, Any]],
    base_row: Dict[str, Any],
    prompt: int,
    failures: Sequence[str],
    k: int = 9,
    max_per_failure: int = 5,
    reference_row: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    score_min, score_max = PROMPT_SCORE_RANGES[prompt]
    span = max(1, score_max - score_min)
    train_by_id = rows_by_id(train)
    base_ids = [int(x) for x in parse_jsonish_list(base_row.get("anchor_ids"))]
    base_bank = [train_by_id[x] for x in base_ids if x in train_by_id]
    if not base_bank:
        base_bank = []
    proposals = []
    all_scores = sorted({int(x["domain1_score"]) for x in train})
    evenly_spaced = [all_scores[i] for i in np.linspace(0, len(all_scores) - 1, min(k, len(all_scores)), dtype=int)]
    high_scores = [s for s in all_scores if s >= max(score_min, score_max - max(1, math.ceil(0.15 * span)))]
    extreme_scores = [all_scores[0], all_scores[-1]] if all_scores else []
    boundary_scores = []
    current_scores = sorted(int(x["domain1_score"]) for x in base_bank)
    if current_scores:
        gaps = sorted(
            ((b - a, a, b) for a, b in zip(current_scores, current_scores[1:])),
            reverse=True,
        )
        for _, a, b in gaps[:3]:
            mid = int(round((a + b) / 2))
            boundary_scores.extend([max(score_min, mid - 1), mid, min(score_max, mid + 1)])
    else:
        boundary_scores = evenly_spaced

    mode_targets = {
        "high_tail_under_scoring": high_scores or [score_max],
        "scale_compression": evenly_spaced,
        "range_underuse": extreme_scores + evenly_spaced,
        "split_inconsistency": evenly_spaced,
        "bootstrap_instability": current_scores or evenly_spaced,
    }

    for failure in failures:
        targets = [s for s in mode_targets.get(failure, evenly_spaced) if s in all_scores]
        if failure == "boundary_confusion":
            targets = [s for s in boundary_scores if s in all_scores]
        if not targets:
            continue
        for offset in range(max_per_failure):
            forbidden = {int(x["essay_id"]) for x in base_bank}
            rotated = targets[offset:] + targets[:offset]
            if failure in {"high_tail_under_scoring", "scale_compression", "range_underuse", "split_inconsistency"}:
                # Scaffold repairs are allowed to retain a base anchor when it
                # is the only clean representative of an extreme score. Novelty
                # is measured separately; the first invariant is scale coverage.
                forbidden = set()
                scaffold = ladder_scores(all_scores, k, offset=offset)
                if failure == "high_tail_under_scoring":
                    new = conservative_tail_swap_bank(
                        train,
                        base_bank,
                        all_scores,
                        score_min,
                        score_max,
                        k,
                        offset=offset,
                        n_new=2 + (offset % 2),
                    )
                    stable = []
                elif failure == "range_underuse":
                    scaffold = ladder_scores(all_scores, k, offset=offset)
                    stable = []
                    new = parent_conditioned_scaffold_bank(
                        train,
                        scaffold,
                        base_bank,
                        failure,
                        score_min,
                        score_max,
                        k,
                        offset=offset,
                    )
                elif failure == "scale_compression":
                    scaffold = ladder_scores(all_scores, k, offset=offset)
                    stable = []
                    new = parent_conditioned_scaffold_bank(
                        train,
                        scaffold,
                        base_bank,
                        failure,
                        score_min,
                        score_max,
                        k,
                        offset=offset,
                    )
                elif failure == "split_inconsistency":
                    stable = []
                    new = parent_conditioned_scaffold_bank(
                        train,
                        scaffold,
                        base_bank,
                        failure,
                        score_min,
                        score_max,
                        k,
                        offset=offset,
                    )
            elif failure == "bootstrap_instability":
                stable = sorted(base_bank, key=lambda x: (token_len(x["essay_text"]), int(x["essay_id"])))[: max(0, k - 3)]
                new = pick_by_score(train, evenly_spaced[offset:] + evenly_spaced[:offset], forbidden, k - len(stable), offset=offset)
            else:
                stable = sorted(base_bank, key=lambda x: (int(x["domain1_score"]), int(x["essay_id"])))[: max(0, k // 2)]
                new = pick_by_score(train, rotated, forbidden, k - len(stable), offset=offset)
            bank = (stable + new)[:k]
            if len({int(x["essay_id"]) for x in bank}) != len(bank) or len(bank) < k:
                continue
            quality = score_quality(bank, score_min, score_max)
            proposals.append(
                {
                    "failure": failure,
                    "proposal_idx": offset,
                    "anchor_ids": [int(x["essay_id"]) for x in bank],
                    "anchor_scores": quality["scores"],
                    "quality": quality,
                }
            )

    if reference_row and candidate_k(reference_row, default=k) > int(k):
        for offset in range(max_per_failure):
            bank = expanded_distillation_bank(
                train,
                reference_row,
                base_bank,
                score_min,
                score_max,
                k,
                offset=offset,
            )
            if len({int(x["essay_id"]) for x in bank}) != len(bank) or len(bank) < k:
                continue
            quality = score_quality(bank, score_min, score_max)
            proposals.append(
                {
                    "failure": "expanded_distillation",
                    "proposal_idx": offset,
                    "anchor_ids": [int(x["essay_id"]) for x in bank],
                    "anchor_scores": quality["scores"],
                    "quality": quality,
                    "reference_candidate": reference_row.get("candidate_id"),
                }
            )
    # Deduplicate by bank identity.
    seen = set()
    deduped = []
    for prop in proposals:
        key = tuple(sorted(prop["anchor_ids"]))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(prop)
    return deduped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--k", type=int, default=9)
    args = parser.parse_args()

    candidate_files = sorted(args.log_root.rglob("oag_rc_candidates.jsonl"))
    if not candidate_files:
        raise SystemExit(f"No candidate files found under {args.log_root}")

    all_rows = []
    run_summaries = []
    prompt_existing_anchor_ids: Dict[int, set[int]] = defaultdict(set)
    repair_checks = []

    for cand_path in candidate_files:
        meta = parse_run_meta(cand_path)
        if not meta:
            continue
        rows = read_jsonl(cand_path)
        summary = read_json(cand_path.parent / "run_summary.json")
        selected = select_candidate_for_run(rows, summary)
        parent = same_budget_parent(rows, summary, k=args.k)
        for row in rows:
            row_meta = dict(meta)
            row_meta.update(candidate_feature(row, meta["prompt"]))
            row_meta.update(
                {
                    "candidate_id": row.get("candidate_id"),
                    "candidate_family": row.get("candidate_family"),
                    "k": int(row.get("k") or 0),
                    "val_sel_qwk": safe_float(row.get("val_sel_qwk")),
                    "val_sel_mae": safe_float(row.get("val_sel_mae")),
                    "val_sel_sci": safe_float(row.get("val_sel_sci")),
                    "val_sel_range_coverage": safe_float(row.get("val_sel_range_coverage")),
                    "val_sel_high_recall": safe_float(row.get("val_sel_high_recall")),
                    "val_sel_max_recall": safe_float(row.get("val_sel_max_recall")),
                    "diag_sel_qwk_gap": safe_float(row.get("diag_sel_qwk_gap")),
                    "bootstrap_qwk_std": safe_float(row.get("bootstrap_qwk_std")),
                    "bootstrap_qwk_lower": safe_float(row.get("bootstrap_qwk_lower")),
                    "objective": safe_float(row.get("oag_rc_objective")),
                    "cert_pass": bool(row.get("oag_rc_risk_certificate_pass")),
                    "is_selected": row.get("candidate_id") == selected.get("candidate_id"),
                    "run_test_qwk_if_selected": safe_float(summary.get("test_qwk"), float("nan"))
                    if row.get("candidate_id") == selected.get("candidate_id")
                    else float("nan"),
                }
            )
            all_rows.append(row_meta)
            for essay_id in row_meta["anchor_ids_parsed"]:
                prompt_existing_anchor_ids[meta["prompt"]].add(int(essay_id))

        if parent:
            train, _, _ = load_fold0_split(meta["prompt"])
            failures = failure_profile(parent, meta["prompt"])
            expanded_reference = best_expanded_reference(rows, k=args.k)
            props = repair_proposals(train, parent, meta["prompt"], failures, k=args.k, reference_row=expanded_reference)
            parent_quality = score_quality(
                [rows_by_id(train)[x] for x in parse_jsonish_list(parent.get("anchor_ids")) if x in rows_by_id(train)],
                *PROMPT_SCORE_RANGES[meta["prompt"]],
            )
            existing_ids = prompt_existing_anchor_ids[meta["prompt"]]
            useful_props = []
            for prop in props:
                new_frac = sum(1 for x in prop["anchor_ids"] if x not in existing_ids) / max(1, len(prop["anchor_ids"]))
                q = prop["quality"]
                useful_props.append(
                    {
                        **prop,
                        "new_anchor_fraction_vs_existing_pool": new_frac,
                        "delta_span_norm_vs_parent": q["span_norm"] - parent_quality.get("span_norm", 0.0),
                        "delta_levels_vs_parent": q["n_levels"] - parent_quality.get("n_levels", 0),
                    }
                )
            repair_checks.append(
                {
                    **meta,
                    "selected_candidate": selected.get("candidate_id"),
                    "parent_candidate": parent.get("candidate_id"),
                    "parent_failures": failures,
                    "parent_quality": parent_quality,
                    "n_repair_proposals": len(useful_props),
                    "repair_proposals": useful_props[:12],
                }
            )
        run_summaries.append({**meta, **summary})

    df = pd.DataFrame(all_rows)
    k9 = df[df["k"] == args.k].copy()

    feature_cols = [
        "score_span_norm",
        "n_levels",
        "has_min",
        "has_max",
        "high_anchor_frac",
        "mid_anchor_frac",
        "val_sel_sci",
        "val_sel_range_coverage",
        "val_sel_high_recall",
        "diag_sel_qwk_gap",
        "bootstrap_qwk_std",
        "bootstrap_qwk_lower",
        "objective",
    ]
    correlations = []
    for prompt, group in k9.groupby("prompt"):
        for col in feature_cols:
            correlations.append(
                {
                    "prompt": int(prompt),
                    "feature": col,
                    "spearman_with_val_sel_qwk": spearman(group[col].tolist(), group["val_sel_qwk"].tolist()),
                    "n": int(len(group)),
                }
            )
    for col in feature_cols:
        correlations.append(
            {
                "prompt": "all",
                "feature": col,
                "spearman_with_val_sel_qwk": spearman(k9[col].tolist(), k9["val_sel_qwk"].tolist()),
                "n": int(len(k9)),
            }
        )

    headroom_rows = []
    for (prompt, seed), group in df.groupby(["prompt", "seed"]):
        same_run_k9 = group[group["k"] == args.k]
        selected = group[group["is_selected"]]
        same_budget_selected = same_run_k9.sort_values("objective", ascending=False).head(1)
        same_budget_qwk = (
            float(same_budget_selected["val_sel_qwk"].iloc[0])
            if len(same_budget_selected)
            else float(selected["val_sel_qwk"].iloc[0])
            if len(selected)
            else float("nan")
        )
        selected_qwk = float(selected["val_sel_qwk"].iloc[0]) if len(selected) else float("nan")
        within_k9 = float(same_run_k9["val_sel_qwk"].max()) if len(same_run_k9) else float("nan")
        prompt_k9 = k9[k9["prompt"] == prompt]
        cross_seed = float(prompt_k9["val_sel_qwk"].max()) if len(prompt_k9) else float("nan")
        headroom_rows.append(
            {
                "prompt": int(prompt),
                "seed": int(seed),
                "selected_any_budget_val_sel_qwk": selected_qwk,
                "same_budget_reference_val_sel_qwk": same_budget_qwk,
                "within_run_k9_oracle": within_k9,
                "cross_seed_k9_oracle": cross_seed,
                "within_run_k9_headroom": within_k9 - same_budget_qwk,
                "cross_seed_k9_headroom": cross_seed - same_budget_qwk,
            }
        )

    coverage_rows = []
    for prompt in sorted(PROMPT_SCORE_RANGES):
        if prompt not in set(df["prompt"]):
            continue
        train, _, _ = load_fold0_split(prompt)
        train_ids = {int(x["essay_id"]) for x in train}
        used_ids = prompt_existing_anchor_ids[prompt]
        coverage_rows.append(
            {
                "prompt": prompt,
                "train_pool_size": len(train_ids),
                "unique_anchor_ids_in_current_pool": len(used_ids),
                "anchor_pool_coverage_rate": len(used_ids) / max(1, len(train_ids)),
            }
        )

    repair_summary = []
    for item in repair_checks:
        props = item["repair_proposals"]
        if props:
            repair_summary.append(
                {
                    "prompt": item["prompt"],
                    "seed": item["seed"],
                    "parent_candidate": item["parent_candidate"],
                    "failures": item["parent_failures"],
                    "n_repair_proposals": item["n_repair_proposals"],
                    "avg_new_anchor_fraction": float(np.mean([p["new_anchor_fraction_vs_existing_pool"] for p in props])),
                    "avg_delta_span_norm": float(np.mean([p["delta_span_norm_vs_parent"] for p in props])),
                    "avg_delta_levels": float(np.mean([p["delta_levels_vs_parent"] for p in props])),
                }
            )
        else:
            repair_summary.append(
                {
                    "prompt": item["prompt"],
                    "seed": item["seed"],
                    "parent_candidate": item["parent_candidate"],
                    "failures": item["parent_failures"],
                    "n_repair_proposals": 0,
                    "avg_new_anchor_fraction": 0.0,
                    "avg_delta_span_norm": 0.0,
                    "avg_delta_levels": 0.0,
                }
            )

    out_dir = args.output_root / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["anchor_ids_parsed", "anchor_scores_parsed"]).to_csv(out_dir / "candidate_features.csv", index=False)
    pd.DataFrame(correlations).to_csv(out_dir / "feature_correlations.csv", index=False)
    pd.DataFrame(headroom_rows).to_csv(out_dir / "headroom.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(out_dir / "pool_coverage.csv", index=False)
    pd.DataFrame(repair_summary).to_csv(out_dir / "repair_summary.csv", index=False)
    (out_dir / "repair_checks.json").write_text(json.dumps(repair_checks, ensure_ascii=False, indent=2), encoding="utf-8")

    headroom_df = pd.DataFrame(headroom_rows)
    coverage_df = pd.DataFrame(coverage_rows)
    corr_df = pd.DataFrame(correlations)
    repair_df = pd.DataFrame(repair_summary)
    top_corr = (
        corr_df[corr_df["prompt"].astype(str) == "all"]
        .assign(abs_corr=lambda x: x["spearman_with_val_sel_qwk"].abs())
        .sort_values("abs_corr", ascending=False)
        .head(8)
    )
    report = [
        "# ICAR Local Design Validation",
        "",
        f"- candidate files: {len(candidate_files)}",
        f"- candidates: {len(df)}",
        f"- k={args.k} candidates: {len(k9)}",
        "",
        "## Current Candidate Pool Coverage",
        coverage_df.to_markdown(index=False),
        "",
        "## Same-Budget Headroom",
        headroom_df.groupby("prompt")[
            ["within_run_k9_headroom", "cross_seed_k9_headroom"]
        ].mean().reset_index().to_markdown(index=False),
        "",
        "## Strongest Global Correlations With k9 V_sel QWK",
        top_corr[["feature", "spearman_with_val_sel_qwk", "n"]].to_markdown(index=False),
        "",
        "## Repair Generator Structural Check",
        repair_df.groupby("prompt")[
            ["n_repair_proposals", "avg_new_anchor_fraction", "avg_delta_span_norm", "avg_delta_levels"]
        ].mean().reset_index().to_markdown(index=False),
        "",
        "## Interpretation",
        "- A positive cross-seed k9 headroom with low anchor-pool coverage supports candidate-generation bottleneck rather than selector-only failure.",
        "- Positive repair proposal novelty means ICAR can explore anchor banks outside the existing hand-built families without changing the rubric instruction.",
        "- Structural checks are necessary but not sufficient; candidate proposals still require LLM scoring on V_diag/V_sel before formal claims.",
    ]
    (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")

    print(f"[ICAR validation] output={out_dir}")
    print(coverage_df.to_string(index=False))
    print()
    print(headroom_df.groupby("prompt")[["within_run_k9_headroom", "cross_seed_k9_headroom"]].mean().to_string())
    print()
    print(top_corr[["feature", "spearman_with_val_sel_qwk", "n"]].to_string(index=False))
    print()
    print(repair_df.groupby("prompt")[["n_repair_proposals", "avg_new_anchor_fraction", "avg_delta_span_norm", "avg_delta_levels"]].mean().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
