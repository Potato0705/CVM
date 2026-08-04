from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from scripts.anchor_stability import target_score_ladder
from scripts.bapr_repair import (
    SCORE_SLOT_ORDER,
    band_for,
    score_slot_for,
    stable_hash,
    text_jaccard,
    token_len,
    tokenize_simple,
)


def _score_of(item: Dict[str, Any]) -> int:
    return int(item.get("domain1_score", item.get("gold_score")))


def _text_of(item: Dict[str, Any]) -> str:
    return str(item.get("essay_text", item.get("essay", "")))


def retrieval_scores(train_pool: Sequence[Dict[str, Any]], val_diag: Sequence[Dict[str, Any]]) -> Dict[int, float]:
    terms = Counter()
    for item in val_diag:
        terms.update(tokenize_simple(_text_of(item)))
    scores: Dict[int, float] = {}
    for item in train_pool:
        toks = tokenize_simple(_text_of(item))
        scores[int(item["essay_id"])] = float(sum(terms[t] for t in toks) - 0.0005 * token_len(_text_of(item)))
    return scores


def build_ordinal_score_graph(
    train_pool: Sequence[Dict[str, Any]],
    *,
    score_min: int,
    score_max: int,
) -> Dict[str, Any]:
    supported_scores = sorted(
        {
            _score_of(item)
            for item in train_pool
            if int(score_min) <= _score_of(item) <= int(score_max)
        }
    )
    counts = Counter(_score_of(item) for item in train_pool)
    nodes = [
        {
            "node_id": f"score_{score}",
            "score": int(score),
            "band": band_for(int(score), int(score_min), int(score_max)),
            "score_slot": score_slot_for(int(score), int(score_min), int(score_max)),
            "train_count": int(counts[int(score)]),
        }
        for score in supported_scores
    ]
    edges = []
    for lower, upper in zip(supported_scores, supported_scores[1:]):
        edges.append(
            {
                "edge_id": f"{lower}_to_{upper}",
                "lower_score": int(lower),
                "upper_score": int(upper),
                "lower_slot": score_slot_for(int(lower), int(score_min), int(score_max)),
                "upper_slot": score_slot_for(int(upper), int(score_min), int(score_max)),
                "is_top_boundary": bool(int(upper) == int(score_max)),
                "is_high_boundary": bool(score_slot_for(int(upper), int(score_min), int(score_max)) in {"high_tail", "max_or_top"}),
            }
        )
    return {
        "graph_id": stable_hash({"scores": supported_scores, "score_min": int(score_min), "score_max": int(score_max)}),
        "score_min": int(score_min),
        "score_max": int(score_max),
        "supported_scores": supported_scores,
        "nodes": nodes,
        "edges": edges,
    }


def _safe_std_ratio(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if not y_true:
        return 0.0
    gold_std = float(np.std([int(x) for x in y_true]))
    pred_std = float(np.std([int(x) for x in y_pred]))
    return float(pred_std / gold_std) if gold_std > 0 else 0.0


def estimate_boundary_unreliability(
    graph: Dict[str, Any],
    diag_rows: Sequence[Dict[str, Any]],
    *,
    n_bootstrap: int = 5,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Estimate validation-side unreliability for adjacent score boundaries.

    The estimator consumes only V_diag gold/predicted scores. It is deliberately
    model-agnostic and does not call an LLM. Empty boundary slices keep their
    local metrics as None and receive no severity from local errors.
    """

    score_min = int(graph["score_min"])
    score_max = int(graph["score_max"])
    y_true = [int(row["gold_score"]) for row in diag_rows]
    y_pred = [int(row["pred_score"]) for row in diag_rows]
    sci = _safe_std_ratio(y_true, y_pred)
    compression_penalty = max(0.0, 1.0 - sci)
    rng = np.random.default_rng(int(seed))
    rows: List[Dict[str, Any]] = []

    for edge in graph.get("edges", []):
        lower = int(edge["lower_score"])
        upper = int(edge["upper_score"])
        idx = [i for i, gold in enumerate(y_true) if gold in {lower, upper}]
        local_count = len(idx)
        if local_count:
            local_abs_errors = [abs(y_pred[i] - y_true[i]) for i in idx]
            local_mae = float(np.mean(local_abs_errors))
            crossing_errors = [
                i
                for i in idx
                if (y_true[i] <= lower and y_pred[i] >= upper)
                or (y_true[i] >= upper and y_pred[i] <= lower)
            ]
            boundary_error_rate = float(len(crossing_errors) / local_count)
            upper_idx = [i for i in idx if y_true[i] == upper]
            lower_idx = [i for i in idx if y_true[i] == lower]
            upper_under_score_rate = (
                float(sum(1 for i in upper_idx if y_pred[i] < upper) / len(upper_idx))
                if upper_idx
                else None
            )
            lower_over_score_rate = (
                float(sum(1 for i in lower_idx if y_pred[i] > lower) / len(lower_idx))
                if lower_idx
                else None
            )
            max_under_score_rate = (
                float(sum(1 for i in upper_idx if y_pred[i] < score_max) / len(upper_idx))
                if upper == score_max and upper_idx
                else None
            )
            boot_values = []
            if local_count > 1:
                for _ in range(max(1, int(n_bootstrap))):
                    sample = rng.choice(idx, size=local_count, replace=True)
                    boot_values.append(
                        sum(
                            1
                            for i in sample
                            if (y_true[int(i)] <= lower and y_pred[int(i)] >= upper)
                            or (y_true[int(i)] >= upper and y_pred[int(i)] <= lower)
                        )
                        / float(local_count)
                    )
            bootstrap_instability = float(np.std(boot_values)) if boot_values else 0.0
        else:
            local_mae = None
            boundary_error_rate = None
            upper_under_score_rate = None
            lower_over_score_rate = None
            max_under_score_rate = None
            bootstrap_instability = 0.0

        local_mae_norm = float(local_mae / max(1, score_max - score_min)) if local_mae is not None else 0.0
        high_tail_under = float(upper_under_score_rate or 0.0) if edge.get("is_high_boundary") else 0.0
        max_under = float(max_under_score_rate or 0.0)
        if local_count:
            severity = (
                0.35 * float(boundary_error_rate or 0.0)
                + 0.20 * local_mae_norm
                + 0.20 * high_tail_under
                + 0.15 * compression_penalty
                + 0.10 * float(bootstrap_instability)
                + 0.20 * max_under
            )
            severity_source = "local_boundary_and_global_compression"
        else:
            # Empty boundary slices do not provide evidence of boundary failure.
            # They remain visible in the audit file but must not trigger budget
            # allocation as if they were empirically unreliable.
            severity = 0.0
            severity_source = "empty_boundary_no_severity"
        rows.append(
            {
                **edge,
                "local_count": int(local_count),
                "local_mae": local_mae,
                "local_mae_normalized": local_mae_norm if local_count else None,
                "boundary_error_rate": boundary_error_rate,
                "upper_under_score_rate": upper_under_score_rate,
                "lower_over_score_rate": lower_over_score_rate,
                "max_under_score_rate": max_under_score_rate,
                "score_compression_index": float(sci),
                "compression_penalty": float(compression_penalty),
                "bootstrap_instability": float(bootstrap_instability),
                "unreliability_score": float(severity),
                "unreliability_source": severity_source,
            }
        )
    rows.sort(key=lambda row: (-float(row["unreliability_score"]), int(row["lower_score"]), int(row["upper_score"])))
    return rows


def _nearest_supported_score(target: int, supported_scores: Sequence[int]) -> int | None:
    if not supported_scores:
        return None
    return int(min(supported_scores, key=lambda score: (abs(int(score) - int(target)), int(score))))


def _median_supported_score(supported_scores: Sequence[int]) -> int | None:
    if not supported_scores:
        return None
    return int(supported_scores[len(supported_scores) // 2])


def allocate_boundary_budget(
    graph: Dict[str, Any],
    boundary_rows: Sequence[Dict[str, Any]],
    *,
    k: int,
    allocation_policy: str = "unreliability",
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Allocate anchor slots to scale endpoints, median, and unstable boundaries."""

    supported = [int(x) for x in graph.get("supported_scores", [])]
    if k <= 0 or not supported:
        return []
    score_min = int(graph["score_min"])
    score_max = int(graph["score_max"])
    allocation: List[Dict[str, Any]] = []
    used_targets: Counter[int] = Counter()

    def add(
        target_score: int | None,
        role: str,
        reason: str,
        edge: Dict[str, Any] | None = None,
        *,
        allow_duplicate: bool = False,
    ) -> bool:
        if target_score is None or len(allocation) >= k:
            return False
        target = _nearest_supported_score(int(target_score), supported)
        if target is None:
            return False
        if used_targets[int(target)] and not allow_duplicate:
            return False
        allocation.append(
            {
                "allocation_step": len(allocation) + 1,
                "target_score": int(target),
                "requested_score": int(target_score),
                "role": role,
                "reason": reason,
                "edge_id": edge.get("edge_id") if edge else None,
                "lower_score": edge.get("lower_score") if edge else None,
                "upper_score": edge.get("upper_score") if edge else None,
                "boundary_unreliability_score": float(edge.get("unreliability_score", 0.0)) if edge else 0.0,
                "target_multiplicity_before": int(used_targets[int(target)]),
                "target_score_slot": score_slot_for(int(target), score_min, score_max),
            }
        )
        used_targets[int(target)] += 1
        return True

    add(supported[0], "scale_endpoint_min", "mandatory minimum score-scale coverage")
    add(supported[-1], "scale_endpoint_max", "mandatory maximum score-scale coverage")
    add(_median_supported_score(supported), "scale_median", "mandatory median score-scale coverage")

    policy = str(allocation_policy or "unreliability").lower()
    edges_for_policy = list(boundary_rows)

    def add_boundary_pair(edge: Dict[str, Any], prefix: str, reason: str) -> None:
        if len(allocation) >= k:
            return
        allow_duplicate = not has_uncovered_supported_score()
        add(
            int(edge["lower_score"]),
            f"{prefix}_lower",
            reason,
            edge,
            allow_duplicate=allow_duplicate,
        )
        if len(allocation) >= k:
            return
        add(
            int(edge["upper_score"]),
            f"{prefix}_upper",
            reason,
            edge,
            allow_duplicate=allow_duplicate,
        )

    def has_uncovered_supported_score() -> bool:
        return any(used_targets[int(score)] == 0 for score in supported)

    if policy in {"uniform_boundary", "uniform_boundary_allocation"}:
        edges_sorted = sorted(edges_for_policy, key=lambda row: (int(row.get("lower_score", 0)), int(row.get("upper_score", 0))))
        remaining_slots = max(0, k - len(allocation))
        pair_count = max(1, math.ceil(remaining_slots / 2)) if remaining_slots else 0
        if edges_sorted and pair_count:
            if pair_count >= len(edges_sorted):
                chosen_edges = edges_sorted
            else:
                chosen_indices = sorted(
                    {
                        int(round(i * (len(edges_sorted) - 1) / max(1, pair_count - 1)))
                        for i in range(pair_count)
                    }
                )
                chosen_edges = [edges_sorted[i] for i in chosen_indices]
            cursor = 0
            while len(allocation) < k and chosen_edges and cursor < len(chosen_edges) * max(2, k + 1):
                add_boundary_pair(
                    chosen_edges[cursor % len(chosen_edges)],
                    "uniform_boundary",
                    "uniform boundary allocation ablation; does not prioritize unreliability",
                )
                cursor += 1
        for i, row in enumerate(allocation, start=1):
            row["allocation_step"] = i
            row["target_multiplicity_final"] = int(sum(1 for x in allocation if int(x["target_score"]) == int(row["target_score"])))
            row["allocation_policy"] = policy
        return allocation[:k]

    if policy in {"random_boundary", "random_boundary_expansion"}:
        rng = np.random.default_rng(int(seed))
        edges_random = list(edges_for_policy)
        if edges_random:
            order = list(rng.permutation(len(edges_random)))
            cursor = 0
            while len(allocation) < k and order and cursor < len(order) * max(2, k + 1):
                add_boundary_pair(
                    edges_random[int(order[cursor % len(order)])],
                    "random_boundary",
                    "random boundary expansion ablation; deterministic seed controls allocation",
                )
                cursor += 1
        for i, row in enumerate(allocation, start=1):
            row["allocation_step"] = i
            row["target_multiplicity_final"] = int(sum(1 for x in allocation if int(x["target_score"]) == int(row["target_score"])))
            row["allocation_policy"] = policy
        return allocation[:k]

    sorted_edges = sorted(
        list(boundary_rows),
        key=lambda row: (
            -float(row.get("unreliability_score", 0.0) or 0.0),
            -int(bool(row.get("is_high_boundary", False))),
            int(row.get("lower_score", 0)),
        ),
    )
    for edge in sorted_edges:
        if len(allocation) >= k:
            break
        if float(edge.get("unreliability_score", 0.0) or 0.0) <= 0.0:
            continue
        upper_under = float(edge.get("upper_under_score_rate") or 0.0)
        lower_over = float(edge.get("lower_over_score_rate") or 0.0)
        max_under = float(edge.get("max_under_score_rate") or 0.0)
        allow_duplicate = not has_uncovered_supported_score()
        if max_under > 0 or upper_under >= lower_over:
            add(
                int(edge["upper_score"]),
                "unstable_boundary_upper",
                "boundary unreliability prioritizes upper-side anchor",
                edge,
                allow_duplicate=allow_duplicate,
            )
            if len(allocation) < k and float(edge.get("unreliability_score", 0.0) or 0.0) > 0:
                add(
                    int(edge["lower_score"]),
                    "unstable_boundary_lower_pair",
                    "paired lower-side anchor for unstable boundary",
                    edge,
                    allow_duplicate=allow_duplicate,
                )
        else:
            add(
                int(edge["lower_score"]),
                "unstable_boundary_lower",
                "boundary unreliability prioritizes lower-side anchor",
                edge,
                allow_duplicate=allow_duplicate,
            )
            if len(allocation) < k and float(edge.get("unreliability_score", 0.0) or 0.0) > 0:
                add(
                    int(edge["upper_score"]),
                    "unstable_boundary_upper_pair",
                    "paired upper-side anchor for unstable boundary",
                    edge,
                    allow_duplicate=allow_duplicate,
                )

    fill_order = target_score_ladder(supported, k, score_min=score_min, score_max=score_max, strategy="auto")
    fill_order.extend([score for score in supported if score not in set(fill_order)])
    cursor = 0
    while len(allocation) < k and fill_order:
        allow_duplicate = not has_uncovered_supported_score()
        add(
            fill_order[cursor % len(fill_order)],
            "scale_ladder_fill",
            "fill remaining budget with supported score ladder",
            allow_duplicate=allow_duplicate,
        )
        cursor += 1
        if cursor > len(fill_order) * max(2, k + 1):
            break

    for i, row in enumerate(allocation, start=1):
        row["allocation_step"] = i
        row["target_multiplicity_final"] = int(sum(1 for x in allocation if int(x["target_score"]) == int(row["target_score"])))
        row["allocation_policy"] = policy
    return allocation[:k]


def select_oag_anchor_rows(
    train_pool: Sequence[Dict[str, Any]],
    val_diag: Sequence[Dict[str, Any]],
    allocation_rows: Sequence[Dict[str, Any]],
    stability_rows: Sequence[Dict[str, Any]],
    *,
    k: int,
    score_min: int,
    score_max: int,
    candidate_pool_per_node: int = 8,
    retrieval_weight: float = 0.55,
    stability_weight: float = 0.20,
    boundary_weight: float = 0.15,
    diversity_weight: float = 0.08,
    token_weight: float = 0.02,
    local_selection_policy: str = "weighted_local",
    anchor_order_policy: str = "allocation_order",
    seed: int = 42,
    max_fallback_abs_gap: int | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    by_id = {int(item["essay_id"]): item for item in train_pool}
    retrieval = retrieval_scores(train_pool, val_diag)
    max_retrieval = max((abs(v) for v in retrieval.values()), default=1.0) or 1.0
    stability = {int(row["essay_id"]): row for row in stability_rows}
    rows_by_score: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for item in train_pool:
        essay_id = int(item["essay_id"])
        score = _score_of(item)
        row = {
            "item": item,
            "essay_id": essay_id,
            "gold_score": int(score),
            "score_slot": score_slot_for(int(score), int(score_min), int(score_max)),
            "band": band_for(int(score), int(score_min), int(score_max)),
            "retrieval_score": float(retrieval.get(essay_id, 0.0)),
            "retrieval_score_normalized": float(retrieval.get(essay_id, 0.0) / max_retrieval),
            "stability_score": float(stability.get(essay_id, {}).get("stability_score", 0.0) or 0.0),
            "selection_frequency": float(stability.get(essay_id, {}).get("selection_frequency", 0.0) or 0.0),
            "token_length": token_len(_text_of(item)),
        }
        rows_by_score[int(score)].append(row)

    selected: List[Dict[str, Any]] = []
    trace: List[Dict[str, Any]] = []
    used_ids: set[int] = set()
    supported_scores = sorted(rows_by_score)

    def local_candidates(target_score: int) -> Tuple[List[Dict[str, Any]], bool, int, str]:
        exact = [row for row in rows_by_score.get(int(target_score), []) if int(row["essay_id"]) not in used_ids]
        if exact:
            return exact, True, 0, ""
        available_scores = [
            int(score)
            for score in supported_scores
            if any(int(row["essay_id"]) not in used_ids for row in rows_by_score.get(int(score), []))
        ]
        nearest = _nearest_supported_score(int(target_score), available_scores)
        if nearest is None:
            return [], False, 0, "no_supported_scores"
        gap = int(nearest - int(target_score))
        if max_fallback_abs_gap is not None and abs(gap) > int(max_fallback_abs_gap):
            return [], False, gap, "nearest_score_fallback_exceeds_max_gap"
        fallback = [row for row in rows_by_score.get(int(nearest), []) if int(row["essay_id"]) not in used_ids]
        return fallback, False, gap, "nearest_score_fallback"

    def score_row(row: Dict[str, Any], allocation: Dict[str, Any]) -> Dict[str, float]:
        item = by_id[int(row["essay_id"])]
        redundancy = max(
            (text_jaccard(_text_of(item), _text_of(by_id[int(prev["essay_id"])])) for prev in selected),
            default=0.0,
        )
        retrieval_component = float(retrieval_weight) * float(row.get("retrieval_score_normalized", 0.0) or 0.0)
        stability_component = float(stability_weight) * float(row.get("stability_score", 0.0) or 0.0)
        boundary_component = float(boundary_weight) * float(allocation.get("boundary_unreliability_score", 0.0) or 0.0)
        diversity_penalty = float(diversity_weight) * float(redundancy)
        token_penalty = float(token_weight) * (int(row["token_length"]) / 400.0)
        return {
            "combined_score": float(retrieval_component + stability_component + boundary_component - diversity_penalty - token_penalty),
            "retrieval_component": float(retrieval_component),
            "stability_component": float(stability_component),
            "boundary_component": float(boundary_component),
            "diversity_penalty": float(diversity_penalty),
            "redundancy_score": float(redundancy),
            "token_cost_penalty": float(token_penalty),
        }

    for allocation in allocation_rows:
        if len(selected) >= k:
            break
        target = int(allocation["target_score"])
        candidates, exact, gap, fallback_reason = local_candidates(target)
        if not candidates:
            trace.append(
                {
                    **allocation,
                    "selected": False,
                    "selected_reason": "oag: no candidate available",
                    "coverage_gap": int(gap),
                    "fallback_reason": fallback_reason,
                }
            )
            continue
        policy = str(local_selection_policy or "weighted_local").lower()
        if policy in {"static_score_coverage", "score_coverage_seed", "deterministic_score"}:
            pool = list(candidates)
            top_n_enforced = False
        elif policy in {"retrieval_grounded", "retrieval_grounded_weighted"}:
            # Retrieval-grounded OAG is the conservative variant: boundary
            # allocation decides where budget goes, but local anchor quality is
            # constrained to the retrieval top-N candidates for that score node.
            # This keeps it distinct from weighted_local below, which is allowed
            # to use stability/boundary evidence over the full local pool.
            pool = sorted(
                candidates,
                key=lambda row: (-float(row["retrieval_score_normalized"]), -float(row["stability_score"]), int(row["essay_id"])),
            )[: max(1, int(candidate_pool_per_node))]
            top_n_enforced = True
        else:
            pool = list(candidates)
            top_n_enforced = False
        scored = []
        for row in pool:
            parts = score_row(row, allocation)
            scored.append((parts["combined_score"], parts["redundancy_score"], int(row["essay_id"]), row, parts))
        if policy in {"static_score_coverage", "score_coverage_seed", "deterministic_score"}:
            scored.sort(key=lambda item: (int(item[3]["gold_score"]) != target, int(item[2])))
        else:
            scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        _, _, _, best, parts = scored[0]
        used_ids.add(int(best["essay_id"]))
        retrieval_top = sorted(pool, key=lambda row: (-float(row["retrieval_score_normalized"]), int(row["essay_id"])))[0]
        enriched = {
            **best,
            **allocation,
            "step": len(trace) + 1,
            "selected": True,
            "anchor_id": int(best["essay_id"]),
            "score": int(best["gold_score"]),
            "exact_score_match": bool(exact),
            "coverage_gap": int(gap),
            "fallback_reason": fallback_reason,
            "candidate_pool_size": int(len(pool)),
            "raw_candidate_pool_size": int(len(candidates)),
            "candidate_pool_per_node": int(candidate_pool_per_node),
            "retrieval_top_essay_id": int(retrieval_top["essay_id"]),
            "stability_changed_local_choice": int(retrieval_top["essay_id"]) != int(best["essay_id"]),
            "retrieval_grounded_top_n_enforced": bool(top_n_enforced),
            **parts,
            "selected_reason": "oag: boundary-allocated local anchor selection",
            "selection_parts": {
                "retrieval_weight": float(retrieval_weight),
                "stability_weight": float(stability_weight),
                "boundary_weight": float(boundary_weight),
                "diversity_weight": float(diversity_weight),
                "token_weight": float(token_weight),
                "local_selection_policy": policy,
            },
        }
        selected.append(enriched)
        trace.append(
            {
                key: value
                for key, value in enriched.items()
                if key not in {"item"}
            }
        )

    selected_out = selected[:k]
    order_policy = str(anchor_order_policy or "allocation_order").lower()
    if order_policy in {"deterministic_score_covered", "static_score_coverage", "cyclic_score_ladder"} and supported_scores:
        offset = int(seed) % len(supported_scores)
        score_sequence = supported_scores[offset:] + supported_scores[:offset]
        buckets: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for row in selected_out:
            buckets[int(row.get("gold_score", row.get("score", score_min)))].append(row)
        for score in list(buckets):
            buckets[score].sort(key=lambda row: int(row["essay_id"]))
        ordered: List[Dict[str, Any]] = []
        cursor = 0
        max_steps = len(score_sequence) * max(2, len(selected_out) + 1)
        while len(ordered) < len(selected_out) and cursor < max_steps:
            score = int(score_sequence[cursor % len(score_sequence)])
            if buckets.get(score):
                ordered.append(buckets[score].pop(0))
            cursor += 1
        if len(ordered) < len(selected_out):
            remainder = [row for rows in buckets.values() for row in rows]
            ordered.extend(sorted(remainder, key=lambda row: (int(row.get("gold_score", row.get("score", score_min))), int(row["essay_id"]))))
        selected_out = ordered
        for prompt_order, row in enumerate(selected_out, start=1):
            row["prompt_order_step"] = int(prompt_order)
            row["anchor_order_policy"] = order_policy
            row["anchor_order_sequence"] = score_sequence
        by_anchor = {int(row["essay_id"]): row for row in selected_out}
        for row in trace:
            anchor_id = row.get("anchor_id", row.get("essay_id"))
            if anchor_id is not None and int(anchor_id) in by_anchor:
                ordered = by_anchor[int(anchor_id)]
                row["prompt_order_step"] = int(ordered["prompt_order_step"])
                row["anchor_order_policy"] = order_policy
                row["anchor_order_sequence"] = score_sequence
    return selected_out, trace


def compile_boundary_instruction_patch(
    graph: Dict[str, Any],
    boundary_rows: Sequence[Dict[str, Any]],
    allocation_rows: Sequence[Dict[str, Any]],
    selected_trace: Sequence[Dict[str, Any]],
    *,
    max_boundary_rules: int = 4,
) -> List[Dict[str, Any]]:
    """Compile deterministic scoring instructions from ordinal boundary risk.

    This is intentionally not LLM-authored prompt mutation. The patch is a
    reproducible protocol compiler output derived only from V_diag boundary
    diagnostics and the selected anchor allocation.
    """

    score_min = int(graph.get("score_min", 0))
    score_max = int(graph.get("score_max", score_min))
    span = max(1, score_max - score_min)
    by_edge = {str(row.get("edge_id")): row for row in boundary_rows if row.get("edge_id")}
    selected_edges = []
    seen_edges: set[str] = set()
    for row in allocation_rows:
        edge_id = str(row.get("edge_id") or "")
        if edge_id and edge_id in by_edge and edge_id not in seen_edges:
            selected_edges.append(by_edge[edge_id])
            seen_edges.add(edge_id)
    if not selected_edges:
        selected_edges = [row for row in boundary_rows if float(row.get("unreliability_score", 0.0) or 0.0) > 0.0]
    selected_edges = sorted(
        selected_edges,
        key=lambda row: (-float(row.get("unreliability_score", 0.0) or 0.0), int(row.get("lower_score", score_min))),
    )[: max(0, int(max_boundary_rules))]

    patch: List[Dict[str, Any]] = [
        {
            "rule_id": "scale_first",
            "rule_type": "scale_grounding",
            "source": "score_range",
            "text": (
                f"Use the complete {score_min}-{score_max} score scale. First locate the essay in a coarse "
                "region of the scale, then choose the nearest justified integer score."
            ),
        }
    ]

    compression = max((float(row.get("compression_penalty", 0.0) or 0.0) for row in boundary_rows), default=0.0)
    if compression >= 0.10:
        patch.append(
            {
                "rule_id": "decompress_scale",
                "rule_type": "score_compression_guard",
                "source": "boundary_unreliability",
                "compression_penalty": float(compression),
                "text": (
                    "Avoid compressing most essays into a narrow middle band. If the essay clearly matches "
                    "a low, high, or top anchor, assign the corresponding region of the scale."
                ),
            }
        )

    if any(bool(row.get("is_high_boundary")) or bool(row.get("is_top_boundary")) for row in selected_edges):
        patch.append(
            {
                "rule_id": "high_tail_attainable",
                "rule_type": "high_tail_guard",
                "source": "selected_unstable_boundaries",
                "text": (
                    "The maximum and near-maximum scores are attainable. Do not reserve them only for flawless "
                    "essays; compare strong essays directly against the high and top anchors."
                ),
            }
        )

    anchors_by_edge: Dict[str, List[int]] = defaultdict(list)
    for row in selected_trace:
        if row.get("selected") and row.get("edge_id"):
            anchors_by_edge[str(row["edge_id"])].append(int(row.get("anchor_id", row.get("essay_id", -1))))

    for idx, edge in enumerate(selected_edges, start=1):
        lower = int(edge.get("lower_score", score_min))
        upper = int(edge.get("upper_score", lower + 1))
        edge_id = str(edge.get("edge_id", f"{lower}_to_{upper}"))
        risk = float(edge.get("unreliability_score", 0.0) or 0.0)
        focus_bits = []
        if float(edge.get("upper_under_score_rate") or 0.0) > 0:
            focus_bits.append("avoid under-scoring essays that meet the upper score description")
        if float(edge.get("lower_over_score_rate") or 0.0) > 0:
            focus_bits.append("avoid over-scoring essays that still match the lower score description")
        if edge.get("is_top_boundary"):
            focus_bits.append("distinguish top-score essays from merely near-top essays")
        focus = "; ".join(focus_bits) if focus_bits else "compare evidence, organization, language control, and task fulfillment"
        patch.append(
            {
                "rule_id": f"boundary_{idx}_{edge_id}",
                "rule_type": "adjacent_boundary_rule",
                "source": "boundary_unreliability",
                "edge_id": edge_id,
                "lower_score": lower,
                "upper_score": upper,
                "unreliability_score": risk,
                "anchor_ids": anchors_by_edge.get(edge_id, []),
                "text": (
                    f"When deciding between {lower} and {upper}, use the anchors tied to this boundary. "
                    f"Focus: {focus}. Choose {upper} only when the essay is closer to the upper anchor's "
                    f"quality; otherwise choose {lower} or an adjacent lower score."
                ),
            }
        )

    return patch


def compile_oag_protocol(
    base_instruction: str,
    graph: Dict[str, Any],
    allocation_rows: Sequence[Dict[str, Any]],
    selected_trace: Sequence[Dict[str, Any]],
    *,
    mode: str = "graph_verbose",
    boundary_rows: Sequence[Dict[str, Any]] | None = None,
    instruction_patch: Sequence[Dict[str, Any]] | None = None,
) -> str:
    mode_norm = str(mode or "graph_verbose").lower()
    if mode_norm in {"plain", "base", "base_instruction"}:
        return str(base_instruction)
    patch_rows = list(instruction_patch or compile_boundary_instruction_patch(graph, boundary_rows or [], allocation_rows, selected_trace))
    if mode_norm in {"boundary_compact", "protocol_compiler", "risk_certified_compact"}:
        patch_text = "\n".join(f"{idx}. {row['text']}" for idx, row in enumerate(patch_rows, start=1))
        return (
            f"{base_instruction}\n\n"
            "Boundary-Grounded Scoring Protocol:\n"
            "The following rules are deterministically compiled from validation-side ordinal boundary diagnostics, "
            "not from test labels.\n"
            f"{patch_text}\n\n"
            "Use the reference anchors as score-scale grounding evidence. Return the final raw integer score only "
            "through the required JSON final_score field."
        )
    if mode_norm in {"selection_only", "anchor_selection_only"}:
        return (
            f"{base_instruction}\n\n"
            "Anchor Selection Note: The reference anchors were selected to cover the allowed score scale and "
            "important adjacent score boundaries. Use them only as score-labeled reference essays; do not treat "
            "the selection note as an additional scoring criterion. Return the final raw integer score through "
            "the required JSON final_score field."
        )

    supported = ", ".join(str(x) for x in graph.get("supported_scores", []))
    patch_lines = [f"- {row['text']}" for row in patch_rows]
    edge_lines = []
    for row in allocation_rows:
        if row.get("edge_id"):
            edge_lines.append(
                f"- Boundary {row['edge_id']}: allocate score {row['target_score']} as {row['role']} "
                f"(unreliability={float(row.get('boundary_unreliability_score', 0.0)):.3f})."
            )
    anchor_lines = []
    for row in selected_trace:
        if not row.get("selected"):
            continue
        anchor_lines.append(
            f"- Anchor {row['anchor_id']}: score {row['gold_score']} / slot {row['score_slot']} "
            f"grounds {row['role']} target {row['target_score']}."
        )
    return (
        f"{base_instruction}\n\n"
        "Ordinal Anchor Graph Protocol:\n"
        f"The supported score nodes in this prompt are: {supported}.\n"
        "Use anchors as an ordered score-scale graph, not as independent examples.\n"
        "Scoring procedure:\n"
        "1. First locate the essay in a coarse score region: low, middle, high, or top.\n"
        "2. Compare the essay against the nearest lower and upper graph anchors when deciding across a boundary.\n"
        "3. Pay special attention to boundaries marked as unreliable; these are validation-side scale-grounding risks.\n"
        "4. Use the full allowed score range when the essay quality matches top or bottom graph nodes.\n"
        "5. Return the final raw integer score only through the required JSON final_score field.\n\n"
        "Boundary-Grounded Instruction Patch:\n"
        + ("\n".join(patch_lines) if patch_lines else "- No additional boundary patch was compiled.")
        + "\n\n"
        "Boundary Allocation:\n"
        + ("\n".join(edge_lines) if edge_lines else "- No unstable boundary received extra budget beyond mandatory scale coverage.")
        + "\n\nSelected Graph Anchors:\n"
        + ("\n".join(anchor_lines) if anchor_lines else "- No anchors selected.")
    )
