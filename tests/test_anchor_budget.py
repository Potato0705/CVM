from __future__ import annotations

import json
import csv
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_anchor_budget_experiment as runner  # noqa: E402
from scripts.run_anchor_budget_experiment import (  # noqa: E402
    deterministic_score_covered,
    coverage_first_sisa_anchors,
    load_asap_split,
    ordinal_anchor_graph_anchors,
    phase1_decision,
    profile_adaptive_anchors,
    representation_guided_anchors,
    retrieval_anchors,
    retrieval_grounded_no_rep_anchors,
    retrieval_grounded_stratified_rep_anchors,
    retrieval_grounded_stratified_rep_anchors_v21,
    score_boundary_metrics,
    sisa_anchors,
    stability_retrieval_anchors,
    stratified_rep_guided_anchors,
    stratified_anchors,
)
from scripts.ordinal_anchor_graph import (  # noqa: E402
    allocate_boundary_budget,
    build_ordinal_score_graph,
    compile_boundary_instruction_patch,
    compile_oag_protocol,
    estimate_boundary_unreliability,
    select_oag_anchor_rows,
)
from scripts.anchor_stability import (  # noqa: E402
    estimate_anchor_stability,
    select_coverage_first_sisa_anchor_rows,
    select_sisa_anchor_rows,
    select_stable_anchor_rows,
    target_score_ladder,
)


def _toy_items():
    rows = []
    eid = 1
    for score in range(2, 13):
        for j in range(3):
            text = (
                f"essay score {score} sample {j} "
                + ("excellent evidence organization language " * score)
                + ("weak vague " * max(0, 12 - score))
            )
            rows.append({"essay_id": eid, "essay_text": text, "domain1_score": score})
            eid += 1
    return rows


def test_score_boundary_metrics_include_compression_and_recall():
    metrics = score_boundary_metrics([2, 8, 10, 12], [2, 8, 8, 10], 2, 12)
    assert metrics["high_recall"] == 0.0
    assert metrics["max_recall"] == 0.0
    assert 0.0 < metrics["score_compression_index"] < 1.0
    assert metrics["range_coverage"] == pytest.approx(3 / 11)
    assert metrics["high_tail_under_score_rate"] == 1.0


def test_static_and_stratified_anchor_selection_are_score_range_generic():
    items = _toy_items()
    static = deterministic_score_covered(items, 6, 2, 12, seed=42, method="static_k_anchor")
    stratified = stratified_anchors(items, 6, 2, 12, seed=42)
    assert len(static) == 6
    assert len(stratified) == 6
    assert len({a.gold_score for a in static}) >= 5
    assert {"low", "mid", "high"} <= {
        "low" if a.gold_score <= 5 else "high" if a.gold_score >= 9 else "mid"
        for a in stratified
    }


def test_retrieval_anchors_use_score_slot_coverage_for_budgeted_selection():
    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "middle organized evidence", "domain1_score": 7},
        {"essay_id": 1003, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    anchors = retrieval_anchors(items, val, 9, 2, 12)
    scores = [a.gold_score for a in anchors]

    assert len(anchors) == 9
    assert any(score <= 3 for score in scores)
    assert any(score in {6, 7} for score in scores)
    assert any(score >= 11 for score in scores)


def test_representation_guided_tfidf_changes_anchor_choice(tmp_path):
    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    cfg = {
        "data": {"score_min": 2, "score_max": 12},
        "anchor_budget": {
            "representation": {
                "mode": "tfidf",
                "max_candidates_per_score": 3,
                "token_cost_penalty": 0.0,
            }
        },
    }
    anchors, trace = representation_guided_anchors(
        items,
        val,
        4,
        2,
        12,
        cfg,
        "Rubric",
        backend=None,
        out_dir=tmp_path,
    )
    assert len(anchors) == 4
    assert len(trace) == 4
    assert all("selection_parts" in row for row in trace)
    assert all(a.selection_reason.startswith("representation_guided:tfidf") for a in anchors)


def test_representation_guided_local_hidden_uses_same_val_sample_for_high_indices(tmp_path):
    class FakeBackend:
        def encode_scoring_context(self, **kwargs):
            text = kwargs.get("essay_text", "")
            score = float(kwargs.get("known_score") or (12 if "excellent" in text else 2))
            return torch.tensor([score, len(text) % 7, 1.0], dtype=torch.float32)

    items = _toy_items()
    # More than max_val_representations, with high-score items after the cutoff.
    val = [
        {"essay_id": 2000 + i, "essay_text": f"validation low {i}", "domain1_score": 2}
        for i in range(6)
    ] + [
        {"essay_id": 3000 + i, "essay_text": f"excellent high validation {i}", "domain1_score": 12}
        for i in range(6)
    ]
    cfg = {
        "data": {"score_min": 2, "score_max": 12},
        "anchor_budget": {
            "representation": {
                "mode": "local_hidden",
                "max_candidates_per_score": 2,
                "max_val_representations": 4,
                "token_cost_penalty": 0.0,
            }
        },
    }
    anchors, trace = representation_guided_anchors(
        items,
        val,
        3,
        2,
        12,
        cfg,
        "Rubric",
        backend=FakeBackend(),
        out_dir=tmp_path,
    )
    assert len(anchors) == 3
    assert len(trace) == 3
    assert all(row["representation_mode"] == "local_hidden" for row in trace)


def test_stratified_rep_guided_enforces_score_band_quota(tmp_path):
    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "middle organized evidence", "domain1_score": 7},
        {"essay_id": 1003, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    cfg = {
        "data": {"score_min": 2, "score_max": 12},
        "anchor_budget": {
            "representation": {
                "mode": "tfidf",
                "max_candidates_per_score": 3,
                "token_cost_penalty": 0.0,
            }
        },
    }
    anchors, trace = stratified_rep_guided_anchors(
        items,
        val,
        9,
        2,
        12,
        cfg,
        "Rubric",
        backend=None,
        out_dir=tmp_path,
    )
    assert len(anchors) == 9
    assert len(trace) == 9
    bands = [row["requested_band"] for row in trace]
    assert bands.count("low") == 3
    assert bands.count("mid") == 3
    assert bands.count("high") == 3
    assert all(a.selection_reason.startswith("stratified_rep_guided:") for a in anchors)


def test_retrieval_grounded_rep_uses_retrieval_candidates_within_each_band(tmp_path):
    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "middle organized evidence", "domain1_score": 7},
        {"essay_id": 1003, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    cfg = {
        "data": {"score_min": 2, "score_max": 12},
        "anchor_budget": {
            "representation": {"mode": "tfidf", "token_cost_penalty": 0.0},
            "retrieval_grounded_rep": {
                "per_band_top_n": 2,
                "retrieval_weight": 0.6,
                "representation_weight": 0.4,
                "fallback_epsilon": -1.0,
            },
        },
    }
    anchors, trace = retrieval_grounded_stratified_rep_anchors(
        items, val, 6, 2, 12, cfg, "Rubric", backend=None, out_dir=tmp_path
    )
    assert len(anchors) == 6
    assert len(trace) == 6
    for row in trace:
        assert row["essay_id"] in row["retrieval_candidate_ids_in_band"]
        assert row["retrieval_rank"] <= 2


def test_retrieval_grounded_rep_satisfies_score_band_quota(tmp_path):
    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "middle organized evidence", "domain1_score": 7},
        {"essay_id": 1003, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    cfg = {
        "anchor_budget": {
            "representation": {"mode": "tfidf", "token_cost_penalty": 0.0},
            "retrieval_grounded_rep": {"per_band_top_n": 3, "fallback_epsilon": -1.0},
        }
    }
    _, trace = retrieval_grounded_stratified_rep_anchors(
        items, val, 9, 2, 12, cfg, "Rubric", backend=None, out_dir=tmp_path
    )
    slots = [row["requested_slot"] for row in trace]
    assert slots.count("low_tail") == 1
    assert slots.count("lower_mid") == 1
    assert slots.count("median") == 2
    assert slots.count("upper_mid") == 2
    assert slots.count("high_tail") == 2
    assert slots.count("max_or_top") == 1
    assert all("requested_band" in row for row in trace)


def test_retrieval_grounded_rep_fallback_prefers_retrieval_when_margin_small(tmp_path):
    class FakeBackend:
        def encode_scoring_context(self, **kwargs):
            text = kwargs.get("essay_text", "")
            if "repbest" in text:
                return torch.tensor([1.0, 0.0], dtype=torch.float32)
            return torch.tensor([0.0, 1.0], dtype=torch.float32)

    items = [
        {"essay_id": 1, "essay_text": "retrieval anchor low", "domain1_score": 2},
        {"essay_id": 2, "essay_text": "repbest anchor low", "domain1_score": 2},
        {"essay_id": 3, "essay_text": "other anchor low", "domain1_score": 2},
    ]
    val = [
        {"essay_id": 1001, "essay_text": "retrieval repbest validation", "domain1_score": 2},
    ]
    cfg = {
        "anchor_budget": {
            "representation": {"mode": "local_hidden", "token_cost_penalty": 0.0},
            "retrieval_grounded_rep": {
                "per_band_top_n": 3,
                "retrieval_weight": 0.0,
                "representation_weight": 1.0,
                "fallback_epsilon": 999.0,
            },
        }
    }
    _, trace = retrieval_grounded_stratified_rep_anchors(
        items, val, 1, 2, 12, cfg, "Rubric", backend=FakeBackend(), out_dir=tmp_path
    )
    assert all(row["retrieval_rank"] == 1 for row in trace)
    assert all(row["whether_fallback_to_retrieval"] in {True, False} for row in trace)
    assert any(row["whether_fallback_to_retrieval"] for row in trace)


def test_retrieval_grounded_rep_logging_fields_exist(tmp_path):
    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "middle organized evidence", "domain1_score": 7},
        {"essay_id": 1003, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    cfg = {"anchor_budget": {"representation": {"mode": "tfidf"}}}
    _, trace = retrieval_grounded_stratified_rep_anchors(
        items, val, 3, 2, 12, cfg, "Rubric", backend=None, out_dir=tmp_path
    )
    required = {
        "anchor_id",
        "score",
        "band",
        "retrieval_rank",
        "retrieval_score",
        "representation_score",
        "combined_score",
        "redundancy_score",
        "token_length",
        "selected_reason",
        "whether_selected_by_rep_rerank",
        "whether_fallback_to_retrieval",
    }
    assert required <= set(trace[0])


def test_retrieval_grounded_v21_weights_are_configurable(tmp_path):
    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "middle organized evidence", "domain1_score": 7},
        {"essay_id": 1003, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    cfg = {
        "anchor_budget": {
            "representation": {"mode": "tfidf", "token_cost_penalty": 0.0},
            "retrieval_grounded_rep_v21": {
                "per_band_top_n": 3,
                "retrieval_weight": 0.9,
                "representation_weight": 0.1,
            },
        }
    }
    _, trace = retrieval_grounded_stratified_rep_anchors_v21(
        items, val, 3, 2, 12, cfg, "Rubric", backend=None, out_dir=tmp_path
    )
    assert trace[0]["retrieval_weight"] == pytest.approx(0.9)
    assert trace[0]["representation_weight"] == pytest.approx(0.1)


def test_retrieval_grounded_v21_fallback_margin_blocks_small_rep_gain(tmp_path):
    class FakeBackend:
        def encode_scoring_context(self, **kwargs):
            text = kwargs.get("essay_text", "")
            if "repbest" in text:
                return torch.tensor([1.0, 0.0], dtype=torch.float32)
            return torch.tensor([0.0, 1.0], dtype=torch.float32)

    items = [
        {"essay_id": 1, "essay_text": "retrieval anchor low", "domain1_score": 2},
        {"essay_id": 2, "essay_text": "repbest anchor low", "domain1_score": 2},
    ]
    val = [{"essay_id": 1001, "essay_text": "retrieval repbest validation", "domain1_score": 2}]
    cfg = {
        "anchor_budget": {
            "representation": {"mode": "local_hidden", "token_cost_penalty": 0.0},
            "retrieval_grounded_rep_v21": {
                "per_band_top_n": 2,
                "retrieval_weight": 0.0,
                "representation_weight": 1.0,
                "fallback_margin": 999.0,
                "max_rep_replacements": 3,
            },
        }
    }
    _, trace = retrieval_grounded_stratified_rep_anchors_v21(
        items, val, 1, 2, 12, cfg, "Rubric", backend=FakeBackend(), out_dir=tmp_path
    )
    assert trace[0]["retrieval_rank"] == 1
    assert trace[0]["fallback_to_retrieval"] is True
    assert trace[0]["fallback_reason"] == "small_rerank_margin"


def test_retrieval_grounded_v21_max_rep_replacements_is_enforced(tmp_path):
    class FakeBackend:
        def encode_scoring_context(self, **kwargs):
            text = kwargs.get("essay_text", "")
            if "repbest" in text:
                return torch.tensor([1.0, 0.0], dtype=torch.float32)
            return torch.tensor([0.0, 1.0], dtype=torch.float32)

    items = [
        {"essay_id": 1, "essay_text": "retrieval low a", "domain1_score": 2},
        {"essay_id": 2, "essay_text": "repbest low b", "domain1_score": 2},
        {"essay_id": 3, "essay_text": "retrieval mid a", "domain1_score": 7},
        {"essay_id": 4, "essay_text": "repbest mid b", "domain1_score": 7},
        {"essay_id": 5, "essay_text": "retrieval high a", "domain1_score": 12},
        {"essay_id": 6, "essay_text": "repbest high b", "domain1_score": 12},
    ]
    val = [{"essay_id": 1001, "essay_text": "retrieval repbest validation", "domain1_score": 7}]
    cfg = {
        "anchor_budget": {
            "representation": {"mode": "local_hidden", "token_cost_penalty": 0.0},
            "retrieval_grounded_rep_v21": {
                "per_band_top_n": 2,
                "retrieval_weight": 0.0,
                "representation_weight": 1.0,
                "fallback_margin": -1.0,
                "max_rep_replacements": 1,
            },
        }
    }
    _, trace = retrieval_grounded_stratified_rep_anchors_v21(
        items, val, 3, 2, 12, cfg, "Rubric", backend=FakeBackend(), out_dir=tmp_path
    )
    assert sum(bool(row["selected_by_rep_rerank"]) for row in trace) <= 1
    assert all(row["max_rep_replacements"] == 1 for row in trace)
    assert any(row["fallback_reason"] == "max_rep_replacements_reached" for row in trace)


def test_retrieval_grounded_v21_band_quota_and_no_test_leakage(tmp_path):
    items = _toy_items()
    test_ids = {9001, 9002}
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "middle organized evidence", "domain1_score": 7},
        {"essay_id": 1003, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    cfg = {
        "anchor_budget": {
            "representation": {"mode": "tfidf", "token_cost_penalty": 0.0},
            "retrieval_grounded_rep_v21": {"per_band_top_n": 3},
        }
    }
    anchors, trace = retrieval_grounded_stratified_rep_anchors_v21(
        items, val, 9, 2, 12, cfg, "Rubric", backend=None, out_dir=tmp_path
    )
    assert len(anchors) == 9
    slots = [row["requested_slot"] for row in trace]
    assert slots.count("low_tail") == 1
    assert slots.count("lower_mid") == 1
    assert slots.count("median") == 2
    assert slots.count("upper_mid") == 2
    assert slots.count("high_tail") == 2
    assert slots.count("max_or_top") == 1
    assert all("requested_band" in row for row in trace)
    assert not ({a.essay_id for a in anchors} & test_ids)


def test_retrieval_grounded_v21_logging_fields_exist(tmp_path):
    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "middle organized evidence", "domain1_score": 7},
        {"essay_id": 1003, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    cfg = {"anchor_budget": {"representation": {"mode": "tfidf"}}}
    _, trace = retrieval_grounded_stratified_rep_anchors_v21(
        items, val, 3, 2, 12, cfg, "Rubric", backend=None, out_dir=tmp_path
    )
    required = {
        "anchor_id",
        "score",
        "band",
        "retrieval_rank",
        "retrieval_score",
        "representation_score",
        "combined_score",
        "selected_by_rep_rerank",
        "fallback_to_retrieval",
        "fallback_reason",
        "replacement_index",
        "max_rep_replacements",
        "margin_to_retrieval_top",
        "redundancy_score",
        "token_length",
    }
    assert required <= set(trace[0])


def test_retrieval_grounded_no_rep_disables_representation_backend_and_rerank(tmp_path):
    class FailingBackend:
        def encode_scoring_context(self, **kwargs):
            raise AssertionError("no-rep selector must not encode representation")

    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "middle organized evidence", "domain1_score": 7},
        {"essay_id": 1003, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    cfg = {
        "anchor_budget": {
            "representation": {"mode": "local_hidden"},
            "retrieval_grounded_no_rep": {"per_band_top_n": 3},
        }
    }
    anchors, trace = retrieval_grounded_no_rep_anchors(
        items, val, 9, 2, 12, cfg, "Rubric", backend=FailingBackend(), out_dir=tmp_path
    )
    assert len(anchors) == 9
    assert all(row["method_has_representation"] is False for row in trace)
    assert all(row["representation_score"] == 0.0 for row in trace)
    assert not any(row["selected_by_rep_rerank"] for row in trace)


def test_retrieval_grounded_no_rep_preserves_band_quota_and_logging(tmp_path):
    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "middle organized evidence", "domain1_score": 7},
        {"essay_id": 1003, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    cfg = {
        "anchor_budget": {
            "representation": {"mode": "tfidf"},
            "retrieval_grounded_no_rep": {"per_band_top_n": 3},
        }
    }
    anchors, trace = retrieval_grounded_no_rep_anchors(
        items, val, 9, 2, 12, cfg, "Rubric", backend=None, out_dir=tmp_path
    )
    slots = [row["requested_slot"] for row in trace]
    assert slots.count("low_tail") == 1
    assert slots.count("lower_mid") == 1
    assert slots.count("median") == 2
    assert slots.count("upper_mid") == 2
    assert slots.count("high_tail") == 2
    assert slots.count("max_or_top") == 1
    assert all("requested_band" in row for row in trace)
    assert all(a.selection_reason.startswith("retrieval_grounded_no_rep") for a in anchors)
    required = {
        "anchor_id",
        "score",
        "band",
        "retrieval_rank",
        "retrieval_score",
        "representation_score",
        "combined_score",
        "fallback_to_retrieval",
        "fallback_reason",
        "method_has_representation",
        "redundancy_score",
        "token_length",
    }
    assert required <= set(trace[0])


def test_anchor_stability_estimator_outputs_frequency_and_rank_variance():
    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "weak vague limited", "domain1_score": 2},
        {"essay_id": 1003, "essay_text": "middle evidence organized", "domain1_score": 7},
    ]
    rows, trace = estimate_anchor_stability(
        items,
        val,
        k=9,
        score_min=2,
        score_max=12,
        n_bootstrap=4,
        sample_ratio=0.75,
        seed=7,
        per_band_top_n=3,
    )

    assert rows
    assert trace
    assert {"selection_frequency", "mean_rank", "rank_variance", "stability_score"} <= set(rows[0])
    assert all(0.0 <= row["selection_frequency"] <= 1.0 for row in rows)


def test_stability_retrieval_selector_satisfies_band_quota_and_no_test_leakage(tmp_path):
    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "middle organized evidence", "domain1_score": 7},
        {"essay_id": 1003, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    cfg = {"anchor_budget": {"stability_retrieval": {"n_bootstrap": 4, "per_band_top_n": 3}}}
    anchors, trace = stability_retrieval_anchors(
        items, val, 9, 2, 12, cfg, "Rubric", backend=None, out_dir=tmp_path
    )

    assert len(anchors) == 9
    slots = [row["requested_slot"] for row in trace]
    assert slots.count("low_tail") == 1
    assert slots.count("lower_mid") == 1
    assert slots.count("median") == 2
    assert slots.count("upper_mid") == 2
    assert slots.count("high_tail") == 2
    assert slots.count("max_or_top") == 1
    assert all("requested_band" in row for row in trace)
    assert not ({a.essay_id for a in anchors} & {1001, 1002, 1003})
    assert (tmp_path / "anchor_stability_scores.csv").exists()
    assert (tmp_path / "stability_trace.jsonl").exists()


def test_select_stable_anchor_rows_prefers_stability_with_coverage():
    items = _toy_items()
    rows, _ = estimate_anchor_stability(
        items,
        [
            {"essay_id": 1001, "essay_text": "excellent evidence organization language", "domain1_score": 12},
            {"essay_id": 1002, "essay_text": "weak vague limited", "domain1_score": 2},
            {"essay_id": 1003, "essay_text": "middle evidence organized", "domain1_score": 7},
        ],
        k=6,
        score_min=2,
        score_max=12,
        n_bootstrap=3,
        seed=42,
    )
    selected, trace = select_stable_anchor_rows(items, rows, k=6, score_min=2, score_max=12)

    assert len(selected) == 6
    assert len(trace) == 6
    assert {"low", "mid", "high"} <= {row["band"] for row in trace}


def test_select_stable_anchor_rows_can_force_top_tail_coverage():
    items = _toy_items()
    rows = []
    for item in items:
        score = int(item["domain1_score"])
        rows.append(
            {
                "essay_id": int(item["essay_id"]),
                "gold_score": score,
                "band": "low" if score <= 5 else "high" if score >= 9 else "mid",
                "selection_frequency": 1.0 if score == 10 else 0.5,
                "mean_rank": 1.0,
                "rank_variance": 0.0,
                "mean_retrieval_score": 1.0,
                "redundancy_score": 0.0,
                "stability_score": 1.0 if score == 10 else 0.5,
                "selected_count": 1,
                "bootstrap_count": 1,
                "token_length": 10,
            }
        )

    selected, trace = select_stable_anchor_rows(
        items,
        rows,
        k=9,
        score_min=2,
        score_max=12,
        tail_coverage_enabled=True,
        min_top_score_anchors=1,
        top_score_margin=0,
    )

    assert len(selected) == 9
    assert any(int(row["gold_score"]) == 12 for row in selected)
    assert any(row["selected_reason"] == "stability_retrieval: top-tail coverage" for row in trace)


def test_sisa_selector_uses_loo_influence_to_change_ranking():
    items = _toy_items()
    rows = []
    for item in items:
        score = int(item["domain1_score"])
        rows.append(
            {
                "essay_id": int(item["essay_id"]),
                "gold_score": score,
                "band": "low" if score <= 5 else "high" if score >= 9 else "mid",
                "score_slot": "median",
                "selection_frequency": 0.5,
                "mean_rank": 2.0,
                "rank_variance": 0.0,
                "mean_retrieval_score": 1.0,
                "redundancy_score": 0.0,
                "stability_score": 0.5,
                "selected_count": 1,
                "bootstrap_count": 1,
                "token_length": 10,
            }
        )
    # Two median candidates: essay 15 has weaker stability but LOO says it is useful.
    for row in rows:
        if row["essay_id"] == 15:
            row["score_slot"] = "median"
            row["stability_score"] = 0.20
        if row["essay_id"] == 16:
            row["score_slot"] = "median"
            row["stability_score"] = 0.60
    loo_rows = [{"anchor_id": 15, "delta_qwk_without_anchor": -0.30, "delta_mae_without_anchor": 0.20}]

    selected, trace = select_sisa_anchor_rows(
        items,
        rows,
        loo_rows,
        k=1,
        score_min=2,
        score_max=12,
        stability_weight=0.1,
        retrieval_weight=0.0,
        influence_weight=1.0,
        redundancy_weight=0.0,
        token_weight=0.0,
        tail_coverage_enabled=False,
    )

    assert selected[0]["essay_id"] == 15
    assert trace[0]["loo_available"] is True
    assert trace[0]["loo_influence_score"] > 0


def test_sisa_selector_keeps_singleton_top_tail_anchor():
    items = _toy_items()
    rows, _ = estimate_anchor_stability(
        items,
        [{"essay_id": 1001, "essay_text": "excellent evidence organization language", "domain1_score": 12}],
        k=9,
        score_min=2,
        score_max=12,
        n_bootstrap=3,
    )
    selected, trace = select_sisa_anchor_rows(
        items,
        rows,
        [],
        k=9,
        score_min=2,
        score_max=12,
        tail_coverage_enabled=True,
        min_top_score_anchors=1,
        top_score_margin=0,
    )

    assert len(selected) == 9
    assert any(int(row["gold_score"]) == 12 for row in selected)
    assert any(row["selected_reason"] == "sisa: protected top-tail scale anchor" for row in trace)


def test_sisa_anchors_outputs_complete_trace_without_real_llm(tmp_path):
    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "middle organized evidence", "domain1_score": 7},
        {"essay_id": 1003, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    cfg = {
        "anchor_budget": {
            "stability_retrieval": {"n_bootstrap": 3, "per_slot_top_n": 3},
            "sisa": {"loo_parent_selection_enabled": True, "loo_max_anchors": 3, "loo_max_items": 3},
        },
        "bapr": {"val_diag_ratio": 0.5},
    }
    anchors, trace = sisa_anchors(items, val, 9, 2, 12, cfg, "Rubric", backend=None, out_dir=tmp_path)

    assert len(anchors) == 9
    assert trace
    required = {
        "retrieval_score_normalized",
        "stability_score",
        "loo_influence_score",
        "score_slot",
        "redundancy_score",
        "token_cost_penalty",
        "selection_parts",
    }
    assert required <= set(trace[0])
    assert (tmp_path / "sisa_initial_anchor_bank.json").exists()
    assert (tmp_path / "sisa_loo_influence_scores.csv").exists()


def test_sisa_run_one_uses_v_diag_not_full_val_or_test(monkeypatch, tmp_path):
    train = _toy_items()[:12]
    val = [
        {"essay_id": 100 + i, "essay_text": f"val {score}", "domain1_score": score}
        for i, score in enumerate([2, 2, 7, 7, 12, 12])
    ]
    test = [{"essay_id": 900 + i, "essay_text": f"test {score}", "domain1_score": score} for i, score in enumerate([2, 7, 12])]
    expected_diag, expected_sel, _ = runner.split_val_diag_sel(val, 2, 12, 0.5)
    captured = {}

    def fake_sisa(train_rows, val_rows, k, score_min, score_max, config, instruction, backend, out_dir):
        captured["val_ids"] = [int(row["essay_id"]) for row in val_rows]
        anchors = [
            runner.AnchorRecord(
                essay_id=int(row["essay_id"]),
                gold_score=int(row["domain1_score"]),
                prompt_id=1,
                token_length=8,
                source_split="train",
                selection_score=1.0,
                selection_reason="fake_sisa",
                essay_text=row["essay_text"],
            )
            for row in train_rows[: int(k)]
        ]
        return anchors, [{"essay_id": anchor.essay_id, "score_slot": "toy"} for anchor in anchors]

    monkeypatch.setattr(runner, "sisa_anchors", fake_sisa)
    summary = runner.run_one(
        method="sisa_k_anchor",
        k=3,
        config={"data": {"score_min": 2, "score_max": 12, "essay_set": 1}, "bapr": {"val_diag_ratio": 0.5}},
        fold=0,
        seed=42,
        train=train,
        val=val,
        test=test,
        instruction="Rubric",
        backend=None,
        root_out=tmp_path,
        split_hashes={},
    )

    assert captured["val_ids"] == [int(row["essay_id"]) for row in expected_diag]
    assert set(captured["val_ids"]).isdisjoint({int(row["essay_id"]) for row in expected_sel})
    assert set(captured["val_ids"]).isdisjoint({int(row["essay_id"]) for row in test})
    assert (Path(summary["exp_dir"]) / "sisa_val_split.json").exists()


def test_target_score_ladder_adapts_without_hardcoded_p1_scores():
    p1 = target_score_ladder(range(2, 13), 9, score_min=2, score_max=12, strategy="auto")
    p2 = target_score_ladder(range(1, 7), 9)
    p7 = target_score_ladder(range(0, 31), 9)

    assert p1 == [2, 5, 6, 7, 8, 9, 10, 11, 12]
    assert p2 == [1, 2, 3, 4, 5, 6]
    assert p7[0] == 0 and p7[-1] == 30 and len(p7) == 9
    assert 12 not in p7


def test_target_score_ladder_auto_uses_tail_dense_for_near_budget_scales():
    supported = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    ladder = target_score_ladder(supported, 9, score_min=2, score_max=12, strategy="auto")

    assert ladder == [2, 5, 6, 7, 8, 9, 10, 11, 12]


def test_coverage_first_sisa_prefers_exact_target_score_before_adjacent():
    items = [
        {"essay_id": 1, "essay_text": "target exact weak", "domain1_score": 5},
        {"essay_id": 2, "essay_text": "adjacent strong excellent evidence", "domain1_score": 6},
    ]
    rows = [
        {
            "essay_id": 1,
            "gold_score": 5,
            "band": "mid",
            "score_slot": "lower_mid",
            "selection_frequency": 0.1,
            "mean_rank": 9.0,
            "rank_variance": 0.0,
            "mean_retrieval_score": 1.0,
            "redundancy_score": 0.0,
            "stability_score": 0.1,
            "selected_count": 0,
            "bootstrap_count": 1,
            "token_length": 10,
        },
        {
            "essay_id": 2,
            "gold_score": 6,
            "band": "mid",
            "score_slot": "median",
            "selection_frequency": 1.0,
            "mean_rank": 1.0,
            "rank_variance": 0.0,
            "mean_retrieval_score": 100.0,
            "redundancy_score": 0.0,
            "stability_score": 1.0,
            "selected_count": 1,
            "bootstrap_count": 1,
            "token_length": 10,
        },
    ]

    selected, trace = select_coverage_first_sisa_anchor_rows(
        items,
        rows,
        [],
        k=1,
        score_min=2,
        score_max=12,
        supported_scores=[5],
        retrieval_weight=1.0,
        stability_weight=1.0,
        influence_weight=0.0,
        diversity_weight=0.0,
        token_weight=0.0,
    )

    assert selected[0]["essay_id"] == 1
    assert trace[0]["target_score"] == 5
    assert trace[0]["exact_score_match"] is True


def test_coverage_first_sisa_adjacent_fallback_is_recorded():
    items = [
        {"essay_id": 1, "essay_text": "near below", "domain1_score": 4},
        {"essay_id": 2, "essay_text": "far above", "domain1_score": 7},
    ]
    rows = []
    for item in items:
        rows.append(
            {
                "essay_id": int(item["essay_id"]),
                "gold_score": int(item["domain1_score"]),
                "band": "mid",
                "score_slot": "median",
                "selection_frequency": 1.0,
                "mean_rank": 1.0,
                "rank_variance": 0.0,
                "mean_retrieval_score": 1.0,
                "redundancy_score": 0.0,
                "stability_score": 1.0,
                "selected_count": 1,
                "bootstrap_count": 1,
                "token_length": 10,
            }
        )

    selected, trace = select_coverage_first_sisa_anchor_rows(
        items,
        rows,
        [],
        k=1,
        score_min=2,
        score_max=12,
        supported_scores=[5],
    )

    assert selected[0]["gold_score"] == 4
    assert trace[0]["exact_score_match"] is False
    assert trace[0]["coverage_gap"] == -1
    assert trace[0]["fallback_reason"] == "adjacent_score_fallback"


def test_coverage_first_sisa_uses_local_influence_without_breaking_ladder():
    items = [
        {"essay_id": 1, "essay_text": "score five stable", "domain1_score": 5},
        {"essay_id": 2, "essay_text": "score five useful", "domain1_score": 5},
        {"essay_id": 3, "essay_text": "score seven unrelated", "domain1_score": 7},
    ]
    rows = []
    for item in items:
        rows.append(
            {
                "essay_id": int(item["essay_id"]),
                "gold_score": int(item["domain1_score"]),
                "band": "mid",
                "score_slot": "median",
                "selection_frequency": 1.0,
                "mean_rank": 1.0,
                "rank_variance": 0.0,
                "mean_retrieval_score": 1.0 if int(item["essay_id"]) != 1 else 2.0,
                "redundancy_score": 0.0,
                "stability_score": 0.5,
                "selected_count": 1,
                "bootstrap_count": 1,
                "token_length": 10,
            }
        )

    selected, trace = select_coverage_first_sisa_anchor_rows(
        items,
        rows,
        [{"anchor_id": 2, "delta_qwk_without_anchor": -0.8, "delta_mae_without_anchor": 0.0}],
        k=1,
        score_min=2,
        score_max=12,
        supported_scores=[5],
        retrieval_weight=0.1,
        stability_weight=0.0,
        influence_weight=1.0,
        diversity_weight=0.0,
        token_weight=0.0,
    )

    assert selected[0]["essay_id"] == 2
    assert selected[0]["gold_score"] == 5
    assert trace[0]["stability_or_influence_changed_local_choice"] is True


def test_coverage_first_sisa_anchors_outputs_complete_trace_without_real_llm(tmp_path):
    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "middle organized evidence", "domain1_score": 7},
        {"essay_id": 1003, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    cfg = {
        "anchor_budget": {
            "stability_retrieval": {"n_bootstrap": 3, "per_slot_top_n": 3},
            "coverage_first_sisa": {"loo_enabled": True, "loo_max_anchors": 3, "loo_max_items": 3},
        },
        "bapr": {"val_diag_ratio": 0.5},
    }
    anchors, trace = coverage_first_sisa_anchors(items, val, 9, 2, 12, cfg, "Rubric", backend=None, out_dir=tmp_path)

    assert len(anchors) == 9
    assert trace
    assert all("target_score" in row for row in trace if row.get("selected_reason") != "coverage_first_sisa: no candidate available")
    assert (tmp_path / "coverage_first_sisa_initial_anchor_bank.json").exists()
    assert (tmp_path / "coverage_first_sisa_loo_influence_scores.csv").exists()


def test_coverage_first_sisa_run_one_uses_v_diag_not_full_val_or_test(monkeypatch, tmp_path):
    train = _toy_items()[:12]
    val = [
        {"essay_id": 100 + i, "essay_text": f"val {score}", "domain1_score": score}
        for i, score in enumerate([2, 2, 7, 7, 12, 12])
    ]
    test = [{"essay_id": 900 + i, "essay_text": f"test {score}", "domain1_score": score} for i, score in enumerate([2, 7, 12])]
    expected_diag, expected_sel, _ = runner.split_val_diag_sel(val, 2, 12, 0.5)
    captured = {}

    def fake_coverage(train_rows, val_rows, k, score_min, score_max, config, instruction, backend, out_dir):
        captured["val_ids"] = [int(row["essay_id"]) for row in val_rows]
        anchors = [
            runner.AnchorRecord(
                essay_id=int(row["essay_id"]),
                gold_score=int(row["domain1_score"]),
                prompt_id=1,
                token_length=8,
                source_split="train",
                selection_score=1.0,
                selection_reason="fake_coverage_first_sisa",
                essay_text=row["essay_text"],
            )
            for row in train_rows[: int(k)]
        ]
        return anchors, [{"essay_id": anchor.essay_id, "target_score": anchor.gold_score} for anchor in anchors]

    monkeypatch.setattr(runner, "coverage_first_sisa_anchors", fake_coverage)
    summary = runner.run_one(
        method="coverage_first_sisa_k_anchor",
        k=3,
        config={"data": {"score_min": 2, "score_max": 12, "essay_set": 1}, "bapr": {"val_diag_ratio": 0.5}},
        fold=0,
        seed=42,
        train=train,
        val=val,
        test=test,
        instruction="Rubric",
        backend=None,
        root_out=tmp_path,
        split_hashes={},
    )

    assert captured["val_ids"] == [int(row["essay_id"]) for row in expected_diag]
    assert set(captured["val_ids"]).isdisjoint({int(row["essay_id"]) for row in expected_sel})
    assert set(captured["val_ids"]).isdisjoint({int(row["essay_id"]) for row in test})
    assert (Path(summary["exp_dir"]) / "coverage_first_sisa_val_split.json").exists()


def test_oag_graph_and_boundaries_are_score_range_generic():
    items = _toy_items()
    graph = build_ordinal_score_graph(items, score_min=2, score_max=12)
    assert graph["supported_scores"] == list(range(2, 13))
    assert graph["nodes"][0]["score_slot"] == "low_tail"
    assert graph["nodes"][-1]["score_slot"] == "max_or_top"
    assert graph["edges"][0]["edge_id"] == "2_to_3"

    diag_rows = [
        {"gold_score": 11, "pred_score": 8},
        {"gold_score": 12, "pred_score": 9},
        {"gold_score": 10, "pred_score": 10},
        {"gold_score": 2, "pred_score": 2},
    ]
    boundaries = estimate_boundary_unreliability(graph, diag_rows, n_bootstrap=3, seed=1)
    top_edge = next(row for row in boundaries if row["upper_score"] == 12)
    assert top_edge["max_under_score_rate"] == 1.0
    assert top_edge["unreliability_score"] > 0.0


def test_oag_empty_boundary_does_not_receive_compression_severity():
    items = _toy_items()
    graph = build_ordinal_score_graph(items, score_min=2, score_max=12)
    boundaries = estimate_boundary_unreliability(
        graph,
        [
            {"gold_score": 2, "pred_score": 7},
            {"gold_score": 12, "pred_score": 7},
        ],
        n_bootstrap=3,
        seed=1,
    )
    empty_edge = next(row for row in boundaries if row["edge_id"] == "5_to_6")
    assert empty_edge["local_count"] == 0
    assert empty_edge["local_mae"] is None
    assert empty_edge["unreliability_score"] == 0.0
    assert empty_edge["unreliability_source"] == "empty_boundary_no_severity"


def test_oag_budget_allocation_covers_endpoints_median_and_unstable_boundary():
    items = _toy_items()
    graph = build_ordinal_score_graph(items, score_min=2, score_max=12)
    boundaries = []
    for edge in graph["edges"]:
        row = dict(edge)
        row.update({"unreliability_score": 0.0, "upper_under_score_rate": 0.0, "lower_over_score_rate": 0.0})
        if edge["edge_id"] == "11_to_12":
            row.update({"unreliability_score": 1.0, "upper_under_score_rate": 1.0, "max_under_score_rate": 1.0})
        boundaries.append(row)

    allocation = allocate_boundary_budget(graph, boundaries, k=5)
    targets = [row["target_score"] for row in allocation]
    assert 2 in targets
    assert 12 in targets
    assert 7 in targets
    assert allocation[3]["edge_id"] == "11_to_12"
    assert allocation[3]["target_score"] == 11
    assert allocation[3]["role"] == "unstable_boundary_lower_pair"


def test_oag_budget_allocation_avoids_duplicate_targets_before_ladder_coverage():
    items = _toy_items()
    graph = build_ordinal_score_graph(items, score_min=2, score_max=12)
    boundaries = []
    for edge in graph["edges"]:
        row = dict(edge)
        row.update({"unreliability_score": 0.0, "upper_under_score_rate": 0.0, "lower_over_score_rate": 0.0})
        if edge["edge_id"] == "9_to_10":
            row.update({"unreliability_score": 1.0, "upper_under_score_rate": 1.0})
        if edge["edge_id"] == "10_to_11":
            row.update({"unreliability_score": 0.8, "upper_under_score_rate": 1.0})
        boundaries.append(row)

    allocation = allocate_boundary_budget(graph, boundaries, k=9)
    targets = [row["target_score"] for row in allocation]
    assert len(targets) == 9
    assert len(set(targets)) == 9
    assert {2, 5, 6, 7, 8, 9, 10, 11, 12}.issubset(set(targets))


def test_oag_anchor_selection_uses_train_and_v_diag_only(tmp_path):
    train = _toy_items()
    val_diag = [
        {"essay_id": 501, "essay_text": "excellent evidence organization language", "domain1_score": 12},
        {"essay_id": 502, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    graph = build_ordinal_score_graph(train, score_min=2, score_max=12)
    boundaries = estimate_boundary_unreliability(
        graph,
        [{"essay_id": 501, "gold_score": 12, "pred_score": 8}, {"essay_id": 502, "gold_score": 2, "pred_score": 2}],
        n_bootstrap=3,
        seed=1,
    )
    allocation = allocate_boundary_budget(graph, boundaries, k=4)
    stability_rows = []
    for item in train:
        stability_rows.append(
            {
                "essay_id": item["essay_id"],
                "gold_score": item["domain1_score"],
                "band": runner.band_for(item["domain1_score"], 2, 12),
                "score_slot": runner.score_slot_for(item["domain1_score"], 2, 12),
                "stability_score": 0.5,
                "selection_frequency": 1.0,
            }
        )
    selected, trace = select_oag_anchor_rows(train, val_diag, allocation, stability_rows, k=4, score_min=2, score_max=12)
    assert len(selected) == 4
    assert set(int(row["essay_id"]) for row in selected).issubset({int(row["essay_id"]) for row in train})
    assert set(int(row["essay_id"]) for row in selected).isdisjoint({501, 502})
    assert all("boundary_component" in row for row in trace if row.get("selected"))


def test_oag_static_score_coverage_policy_preserves_local_static_anchor_choice():
    train = [
        {"essay_id": 20, "essay_text": "very relevant long excellent", "domain1_score": 8},
        {"essay_id": 10, "essay_text": "short", "domain1_score": 8},
        {"essay_id": 25, "essay_text": "very relevant long excellent excellent", "domain1_score": 8},
        {"essay_id": 30, "essay_text": "other", "domain1_score": 9},
    ]
    val_diag = [{"essay_id": 900, "essay_text": "excellent relevant", "domain1_score": 8}]
    allocation = [
        {
            "target_score": 8,
            "role": "scale_median",
            "edge_id": None,
            "boundary_unreliability_score": 0.0,
        }
    ]
    selected, trace = select_oag_anchor_rows(
        train,
        val_diag,
        allocation,
        stability_rows=[],
        k=1,
        score_min=2,
        score_max=12,
        candidate_pool_per_node=1,
        local_selection_policy="static_score_coverage",
    )
    assert selected[0]["essay_id"] == 10
    assert trace[0]["selection_parts"]["local_selection_policy"] == "static_score_coverage"


def test_oag_anchor_order_policy_can_match_static_score_coverage_order():
    scores = [2, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    train = [
        {"essay_id": 100 + score, "essay_text": f"essay score {score}", "domain1_score": score}
        for score in scores
    ]
    val_diag = [{"essay_id": 900, "essay_text": "diagnostic", "domain1_score": 8}]
    allocation = [
        {"target_score": score, "role": "allocated", "edge_id": None, "boundary_unreliability_score": 0.0}
        for score in [2, 12, 8, 10, 9, 11, 7, 5, 6]
    ]

    selected, trace = select_oag_anchor_rows(
        train,
        val_diag,
        allocation,
        stability_rows=[],
        k=9,
        score_min=2,
        score_max=12,
        local_selection_policy="static_score_coverage",
        anchor_order_policy="deterministic_score_covered",
        seed=42,
    )

    assert [row["gold_score"] for row in selected] == [5, 6, 7, 8, 9, 10, 11, 12, 2]
    assert all(row["anchor_order_policy"] == "deterministic_score_covered" for row in selected)
    assert {row["prompt_order_step"] for row in trace if row.get("selected")} == set(range(1, 10))


def test_oag_anchor_order_policy_cycles_duplicate_score_anchors():
    scores = [2, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    train = []
    for score in scores:
        for offset in range(2):
            train.append(
                {
                    "essay_id": 1000 + score * 10 + offset,
                    "essay_text": f"essay score {score} copy {offset}",
                    "domain1_score": score,
                }
            )
    val_diag = [{"essay_id": 900, "essay_text": "diagnostic", "domain1_score": 8}]
    allocation = []
    for _ in range(2):
        allocation.extend(
            {"target_score": score, "role": "allocated", "edge_id": None, "boundary_unreliability_score": 0.0}
            for score in [2, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        )

    selected, _ = select_oag_anchor_rows(
        train,
        val_diag,
        allocation,
        stability_rows=[],
        k=20,
        score_min=2,
        score_max=12,
        local_selection_policy="static_score_coverage",
        anchor_order_policy="deterministic_score_covered",
        seed=42,
    )

    assert [row["gold_score"] for row in selected[:10]] == [5, 6, 7, 8, 9, 10, 11, 12, 2, 4]
    assert [row["gold_score"] for row in selected[10:]] == [5, 6, 7, 8, 9, 10, 11, 12, 2, 4]


def test_oag_selection_fallback_uses_nearest_score_with_remaining_candidates():
    train = [
        {"essay_id": 1, "essay_text": "only low", "domain1_score": 2},
        {"essay_id": 20, "essay_text": "nearby lower mid one", "domain1_score": 4},
        {"essay_id": 21, "essay_text": "nearby lower mid two", "domain1_score": 4},
    ]
    val_diag = [{"essay_id": 900, "essay_text": "diagnostic", "domain1_score": 2}]
    allocation = [
        {"target_score": 2, "role": "min", "edge_id": None, "boundary_unreliability_score": 0.0},
        {"target_score": 2, "role": "duplicate_min", "edge_id": None, "boundary_unreliability_score": 0.0},
    ]

    selected, trace = select_oag_anchor_rows(
        train,
        val_diag,
        allocation,
        stability_rows=[],
        k=2,
        score_min=2,
        score_max=12,
        local_selection_policy="static_score_coverage",
    )

    assert len(selected) == 2
    assert [row["gold_score"] for row in selected] == [2, 4]
    assert trace[1]["exact_score_match"] is False
    assert trace[1]["coverage_gap"] == 2
    assert trace[1]["fallback_reason"] == "nearest_score_fallback"


def test_oag_selection_can_underfill_when_fallback_gap_is_too_large():
    train = [
        {"essay_id": 1, "essay_text": "only low", "domain1_score": 2},
        {"essay_id": 20, "essay_text": "far fallback", "domain1_score": 6},
    ]
    val_diag = [{"essay_id": 900, "essay_text": "diagnostic", "domain1_score": 2}]
    allocation = [
        {"target_score": 2, "role": "min", "edge_id": None, "boundary_unreliability_score": 0.0},
        {"target_score": 2, "role": "duplicate_min", "edge_id": None, "boundary_unreliability_score": 0.0},
    ]

    selected, trace = select_oag_anchor_rows(
        train,
        val_diag,
        allocation,
        stability_rows=[],
        k=2,
        score_min=2,
        score_max=12,
        local_selection_policy="static_score_coverage",
        max_fallback_abs_gap=1,
    )

    assert len(selected) == 1
    assert trace[1]["selected"] is False
    assert trace[1]["coverage_gap"] == 4
    assert trace[1]["fallback_reason"] == "nearest_score_fallback_exceeds_max_gap"


def test_oag_protocol_compiler_keeps_raw_final_score_contract():
    items = _toy_items()
    graph = build_ordinal_score_graph(items, score_min=2, score_max=12)
    allocation = allocate_boundary_budget(graph, [], k=3)
    protocol = compile_oag_protocol(
        "Base rubric",
        graph,
        allocation,
        [{"selected": True, "anchor_id": 1, "gold_score": 2, "score_slot": "low_tail", "role": "scale_endpoint_min", "target_score": 2}],
    )
    assert "Ordinal Anchor Graph Protocol" in protocol
    assert "final_score" in protocol
    assert "raw integer score" in protocol


def test_oag_selection_only_protocol_does_not_expose_unreliability_prompting():
    items = _toy_items()
    graph = build_ordinal_score_graph(items, score_min=2, score_max=12)
    allocation = allocate_boundary_budget(graph, [], k=3)
    protocol = compile_oag_protocol(
        "Base rubric",
        graph,
        allocation,
        [{"selected": True, "anchor_id": 1, "gold_score": 2, "score_slot": "low_tail", "role": "scale_endpoint_min", "target_score": 2}],
        mode="selection_only",
    )
    assert "Anchor Selection Note" in protocol
    assert "unreliable" not in protocol.lower()
    assert "Boundary Allocation" not in protocol
    assert "final_score" in protocol


def test_oag_plain_protocol_is_exact_base_instruction():
    items = _toy_items()
    graph = build_ordinal_score_graph(items, score_min=2, score_max=12)
    protocol = compile_oag_protocol("Base rubric", graph, [], [], mode="plain")
    assert protocol == "Base rubric"


def test_oag_prompt_examples_include_graph_metadata():
    record = runner.AnchorRecord(
        essay_id=1,
        gold_score=12,
        prompt_id=1,
        token_length=10,
        source_split="train",
        selection_score=1.0,
        selection_reason="oag",
        essay_text="excellent essay",
        graph_role="OAG unstable_boundary_upper target=12",
        graph_target_score=12,
        graph_edge_id="11_to_12",
        graph_unreliability_score=0.75,
    )
    prompt_example = record.to_prompt_example()
    assert prompt_example["anchor_role"] == "OAG unstable_boundary_upper target=12"
    from pace.llm_backend import format_exemplars

    text = format_exemplars([prompt_example])
    assert "OAG unstable_boundary_upper target=12" in text
    assert "Graph target score: 12" in text
    assert "Graph boundary: 11_to_12" in text


def test_oag_config_disables_runtime_graph_metadata_by_default():
    cfg = yaml.safe_load(Path("configs/anchor_budget_oag_p1.yaml").read_text(encoding="utf-8"))
    oag_cfg = cfg["anchor_budget"]["ordinal_anchor_graph"]
    assert oag_cfg["protocol_mode"] == "plain"
    assert oag_cfg["prompt_metadata_enabled"] is False
    assert oag_cfg["max_instruction_boundary_rules"] == 4
    assert oag_cfg["local_selection_policy"] == "weighted_local"
    assert oag_cfg["anchor_order_policy"] == "deterministic_score_covered"
    assert oag_cfg["max_fallback_abs_gap"] == 1


def test_oag_run_one_fake_scoring_writes_required_outputs(tmp_path):
    train = _toy_items()
    val = [
        {"essay_id": 100 + i, "essay_text": f"val {score}", "domain1_score": score}
        for i, score in enumerate([2, 2, 7, 7, 12, 12])
    ]
    test = [{"essay_id": 900 + i, "essay_text": f"test {score}", "domain1_score": score} for i, score in enumerate([2, 7, 12])]
    summary = runner.run_one(
        method="ordinal_anchor_graph_k_anchor",
        k=5,
        config={
            "data": {"score_min": 2, "score_max": 12, "essay_set": 1},
            "debug": {"seed": 42},
            "bapr": {"val_diag_ratio": 0.5},
            "anchor_budget": {
                "ordinal_anchor_graph": {"boundary_bootstrap": 3, "candidate_pool_per_node": 3},
                "stability_retrieval": {"n_bootstrap": 3, "per_slot_top_n": 3},
            },
        },
        fold=0,
        seed=42,
        train=train,
        val=val,
        test=test,
        instruction="Rubric",
        backend=None,
        root_out=tmp_path,
        split_hashes={},
    )

    exp_dir = Path(summary["exp_dir"])
    for name in [
        "oag_val_split.json",
        "ordinal_anchor_graph.json",
        "boundary_unreliability.csv",
        "boundary_budget_allocation.csv",
        "oag_instruction_patch.json",
        "oag_anchor_selection_trace.jsonl",
        "oag_protocol.txt",
        "oag_diagnostic_parent.json",
    ]:
        assert (exp_dir / name).exists()
    metrics = json.loads((exp_dir / "score_boundary_metrics.json").read_text(encoding="utf-8"))
    assert "val_diag" in metrics
    assert "val_sel" in metrics
    run_summary = json.loads((exp_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert run_summary["val_diag_qwk"] is not None
    assert run_summary["val_sel_qwk"] is not None
    anchor_metrics = json.loads((exp_dir / "anchor_metrics.json").read_text(encoding="utf-8"))
    selected = anchor_metrics["selected_anchors"]
    assert selected
    assert all(row.get("graph_role") for row in selected)
    assert all(row.get("graph_target_score") is not None for row in selected)
    trace_rows = [
        json.loads(line)
        for line in (exp_dir / "oag_anchor_selection_trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all(row.get("target_score") is not None for row in trace_rows if row.get("selected"))
    assert runner.is_run_complete(exp_dir, "ordinal_anchor_graph_k_anchor")


def test_oag_boundary_instruction_compiler_is_deterministic_and_boundary_grounded():
    graph = {
        "score_min": 2,
        "score_max": 12,
        "supported_scores": [2, 7, 11, 12],
    }
    boundary_rows = [
        {
            "edge_id": "11_to_12",
            "lower_score": 11,
            "upper_score": 12,
            "is_top_boundary": True,
            "is_high_boundary": True,
            "unreliability_score": 0.81,
            "upper_under_score_rate": 1.0,
            "lower_over_score_rate": 0.0,
            "compression_penalty": 0.25,
        },
        {
            "edge_id": "7_to_8",
            "lower_score": 7,
            "upper_score": 8,
            "is_top_boundary": False,
            "is_high_boundary": False,
            "unreliability_score": 0.42,
            "upper_under_score_rate": 0.4,
            "lower_over_score_rate": 0.2,
            "compression_penalty": 0.25,
        },
    ]
    allocation_rows = [
        {"edge_id": "11_to_12", "target_score": 12},
        {"edge_id": "7_to_8", "target_score": 8},
    ]
    selected_trace = [
        {"selected": True, "edge_id": "11_to_12", "anchor_id": 99},
        {"selected": True, "edge_id": "7_to_8", "anchor_id": 77},
    ]

    patch = compile_boundary_instruction_patch(graph, boundary_rows, allocation_rows, selected_trace)
    protocol = compile_oag_protocol(
        "Base rubric",
        graph,
        allocation_rows,
        selected_trace,
        mode="boundary_compact",
        boundary_rows=boundary_rows,
        instruction_patch=patch,
    )

    assert patch[0]["rule_id"] == "scale_first"
    assert any(row["rule_type"] == "score_compression_guard" for row in patch)
    assert any(row["rule_type"] == "high_tail_guard" for row in patch)
    assert any(row.get("edge_id") == "11_to_12" and row.get("anchor_ids") == [99] for row in patch)
    assert "Boundary-Grounded Scoring Protocol" in protocol
    assert "not from test labels" in protocol
    assert "11 and 12" in protocol


def test_retrieval_grounded_oag_alias_uses_retrieval_grounded_policy(tmp_path):
    train = _toy_items()
    val = [
        {"essay_id": 100 + i, "essay_text": f"val {score}", "domain1_score": score}
        for i, score in enumerate([2, 2, 7, 7, 12, 12])
    ]
    test = [{"essay_id": 900 + i, "essay_text": f"test {score}", "domain1_score": score} for i, score in enumerate([2, 7, 12])]
    summary = runner.run_one(
        method="ordinal_anchor_graph_retrieval_grounded_k_anchor",
        k=5,
        config={
            "data": {"score_min": 2, "score_max": 12, "essay_set": 1},
            "debug": {"seed": 42},
            "bapr": {"val_diag_ratio": 0.5},
            "anchor_budget": {
                "ordinal_anchor_graph": {"boundary_bootstrap": 3, "candidate_pool_per_node": 3},
                "oag_risk_controlled": {"retrieval_grounded_oag_candidate_pool_per_node": 2},
                "stability_retrieval": {"n_bootstrap": 3, "per_slot_top_n": 3},
            },
        },
        fold=0,
        seed=42,
        train=train,
        val=val,
        test=test,
        instruction="Rubric",
        backend=None,
        root_out=tmp_path,
        split_hashes={},
    )

    exp_dir = Path(summary["exp_dir"])
    assert runner.is_run_complete(exp_dir, "ordinal_anchor_graph_retrieval_grounded_k_anchor")
    trace_rows = [
        json.loads(line)
        for line in (exp_dir / "oag_anchor_selection_trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = [row for row in trace_rows if row.get("selected")]
    assert selected
    assert all(row["selection_parts"]["local_selection_policy"] == "retrieval_grounded" for row in selected)
    assert all(row["retrieval_grounded_top_n_enforced"] for row in selected)


def test_weighted_oag_alias_uses_weighted_local_policy(tmp_path):
    train = _toy_items()
    val = [
        {"essay_id": 100 + i, "essay_text": f"val {score}", "domain1_score": score}
        for i, score in enumerate([2, 2, 7, 7, 12, 12])
    ]
    test = [{"essay_id": 900 + i, "essay_text": f"test {score}", "domain1_score": score} for i, score in enumerate([2, 7, 12])]
    summary = runner.run_one(
        method="ordinal_anchor_graph_weighted_k_anchor",
        k=5,
        config={
            "data": {"score_min": 2, "score_max": 12, "essay_set": 1},
            "debug": {"seed": 42},
            "bapr": {"val_diag_ratio": 0.5},
            "anchor_budget": {
                "ordinal_anchor_graph": {
                    "boundary_bootstrap": 3,
                    "candidate_pool_per_node": 3,
                    "local_selection_policy": "static_score_coverage",
                },
                "stability_retrieval": {"n_bootstrap": 3, "per_slot_top_n": 3},
            },
        },
        fold=0,
        seed=42,
        train=train,
        val=val,
        test=test,
        instruction="Rubric",
        backend=None,
        root_out=tmp_path,
        split_hashes={},
    )

    exp_dir = Path(summary["exp_dir"])
    assert runner.is_run_complete(exp_dir, "ordinal_anchor_graph_weighted_k_anchor")
    trace_rows = [
        json.loads(line)
        for line in (exp_dir / "oag_anchor_selection_trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = [row for row in trace_rows if row.get("selected")]
    assert selected
    assert all(row["selection_parts"]["local_selection_policy"] == "weighted_local" for row in selected)


def test_scale_ladder_anchors_records_cyclic_score_sequence():
    items = _toy_items()
    anchors, trace = runner.scale_ladder_anchors(items, 9, 2, 12, seed=42)

    assert len(anchors) == 9
    expected_sequence = [11, 12, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert [anchor.gold_score for anchor in anchors] == expected_sequence[:9]
    assert trace[0]["target_score_sequence"] == expected_sequence
    assert trace[0]["selection_policy"] == "cyclic_supported_score_ladder"
    assert all("score_slot" in row for row in trace)


def test_scale_ladder_run_one_uses_train_only_for_anchor_selection(tmp_path):
    train = _toy_items()[:12]
    val = [
        {"essay_id": 100 + i, "essay_text": f"val {score}", "domain1_score": score}
        for i, score in enumerate([2, 2, 7, 7, 12, 12])
    ]
    test = [{"essay_id": 900 + i, "essay_text": f"test {score}", "domain1_score": score} for i, score in enumerate([2, 7, 12])]
    summary = runner.run_one(
        method="scale_ladder_k_anchor",
        k=9,
        config={"data": {"score_min": 2, "score_max": 12, "essay_set": 1}, "debug": {"seed": 42}},
        fold=0,
        seed=42,
        train=train,
        val=val,
        test=test,
        instruction="Rubric",
        backend=None,
        root_out=tmp_path,
        split_hashes={},
    )

    anchor_bank = json.loads((Path(summary["exp_dir"]) / "anchor_metrics.json").read_text(encoding="utf-8"))
    assert set(anchor_bank["anchor_ids"]).issubset({int(row["essay_id"]) for row in train})
    assert set(anchor_bank["anchor_ids"]).isdisjoint({int(row["essay_id"]) for row in val + test})
    trace = [
        json.loads(line)
        for line in (Path(summary["exp_dir"]) / "anchor_selection_trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert trace and trace[0]["selection_policy"] == "cyclic_supported_score_ladder"


def test_density_scale_ladder_prioritizes_dense_upper_mid_scores_without_vsel_or_test():
    train = []
    eid = 1
    for score, count in [(2, 1), (3, 1), (4, 1), (5, 2), (6, 4), (7, 8), (8, 35), (9, 15), (10, 18), (11, 10), (12, 2)]:
        for j in range(count):
            train.append(
                {
                    "essay_id": eid,
                    "essay_text": f"train score {score} sample {j} " + ("topic evidence " * max(1, score)),
                    "domain1_score": score,
                }
            )
            eid += 1
    val_diag = [
        {"essay_id": 1000 + i, "essay_text": f"diag score {score}", "domain1_score": score}
        for i, score in enumerate([8, 8, 8, 8, 10, 10, 11, 11, 6])
    ]
    anchors, trace = runner.density_aware_scale_ladder_anchors(
        train,
        val_diag,
        9,
        2,
        12,
        {"anchor_budget": {"density_scale_ladder": {"max_fallback_abs_gap": 1}}},
    )

    assert len(anchors) == 9
    target_ladder = trace[0]["target_score_ladder"]
    assert 2 in target_ladder and 12 in target_ladder
    assert {8, 9, 10, 11}.issubset(set(target_ladder))
    assert all(row["selection_policy"] == "density_aware_scale_ladder" for row in trace)
    assert all(row["uses_v_sel_or_test"] is False for row in trace)
    assert {anchor.essay_id for anchor in anchors}.issubset({int(row["essay_id"]) for row in train})
    assert {anchor.essay_id for anchor in anchors}.isdisjoint({int(row["essay_id"]) for row in val_diag})


def test_density_scale_ladder_build_anchor_bank_reports_density_features(tmp_path):
    train = _toy_items()
    val_diag = [
        {"essay_id": 100 + i, "essay_text": f"diag {score}", "domain1_score": score}
        for i, score in enumerate([8, 8, 9, 10, 10, 11])
    ]

    anchors, trace, changed, features = runner.build_anchor_bank(
        "density_scale_ladder_k_anchor",
        9,
        train,
        val_diag,
        2,
        12,
        seed=43,
        config={"anchor_budget": {"density_scale_ladder": {"max_fallback_abs_gap": 1}}},
        instruction="Rubric",
        backend=None,
        out_dir=tmp_path,
    )

    assert len(anchors) == 9
    assert changed is True
    assert "density_aware_score_ladder" in features
    assert trace and trace[0]["target_score_ladder"]
    assert all("val_sel" not in json.dumps(row).lower() for row in trace)


def test_density_scale_ladder_can_truncate_anchor_prompt_text():
    train = [
        {"essay_id": 1, "essay_text": " ".join(["long"] * 20), "domain1_score": 2},
        {"essay_id": 2, "essay_text": " ".join(["top"] * 25), "domain1_score": 12},
    ]
    val_diag = [{"essay_id": 100, "essay_text": "diag top", "domain1_score": 12}]

    anchors, trace = runner.density_aware_scale_ladder_anchors(
        train,
        val_diag,
        2,
        2,
        12,
        {"anchor_budget": {"density_scale_ladder": {"anchor_max_words": 5}}},
    )

    assert len(anchors) == 2
    assert all(anchor.token_length <= 5 for anchor in anchors)
    assert all(row["anchor_prompt_max_words"] == 5 for row in trace)
    assert any(row["anchor_text_truncated"] for row in trace)
    assert all(row["original_token_length"] > row["token_length"] for row in trace)


def test_anchor_selection_seed_changes_static_anchors_without_split_seed():
    train = _toy_items()
    cfg_seed0 = {"anchor_budget": {"anchor_selection_seed": 0}}
    cfg_seed3 = {"anchor_budget": {"anchor_selection_seed": 3}}

    anchors0, _, _, _ = runner.build_anchor_bank(
        "static_k_anchor",
        5,
        train,
        [],
        2,
        12,
        seed=42,
        config=cfg_seed0,
        instruction="Rubric",
        backend=None,
        out_dir=Path("."),
    )
    anchors3, _, _, _ = runner.build_anchor_bank(
        "static_k_anchor",
        5,
        train,
        [],
        2,
        12,
        seed=42,
        config=cfg_seed3,
        instruction="Rubric",
        backend=None,
        out_dir=Path("."),
    )

    assert [a.gold_score for a in anchors0] != [a.gold_score for a in anchors3]
    assert [a.gold_score for a in anchors0] == [2, 3, 4, 5, 6]
    assert [a.gold_score for a in anchors3] == [5, 6, 7, 8, 9]


def test_oag_risk_controlled_candidate_specs_include_static_and_oag_candidates():
    cfg = {
        "debug": {"seed": 42},
        "anchor_budget": {
            "oag_risk_controlled": {
                "static_anchor_selection_seeds": [42, 0, 1],
                "max_static_seed_candidates": 2,
                "include_retrieval_candidates": True,
                "retrieval_candidate_budgets": [9],
                "oag_candidate_budgets": [9, 15],
                "oag_local_selection_policies": ["static_score_coverage"],
                "max_fallback_abs_gap": 1,
            }
        },
    }
    specs = runner.oag_risk_controlled_candidate_specs(cfg, 9, 42)
    ids = [spec["candidate_id"] for spec in specs]

    assert ids[:2] == ["static_seed42_k9", "static_seed0_k9"]
    assert "retrieval_k9" in ids
    assert "oag_static_score_coverage_anchor_only_k9" in ids
    assert "oag_static_score_coverage_anchor_only_k15" in ids
    assert all("val" not in spec and "test" not in spec for spec in specs)
    retrieval_spec = next(spec for spec in specs if spec["candidate_id"] == "retrieval_k9")
    assert retrieval_spec["candidate_family"] == "retrieval_backbone"
    assert retrieval_spec["anchor_method"] == "retrieval_k_anchor"


def test_oag_risk_controlled_candidate_specs_include_boundary_ablation_candidates():
    cfg = {
        "debug": {"seed": 43},
        "anchor_budget": {
            "oag_risk_controlled": {
                "static_anchor_selection_seeds": [],
                "max_static_seed_candidates": 0,
                "include_oag_anchor_only_candidates": False,
                "oag_candidate_budgets": [],
                "include_uniform_boundary_ablation_candidates": True,
                "uniform_boundary_candidate_budgets": [9],
                "include_random_boundary_ablation_candidates": True,
                "random_boundary_candidate_budgets": [9],
                "random_boundary_candidate_seeds": [11],
            }
        },
    }
    specs = runner.oag_risk_controlled_candidate_specs(cfg, 9, 43)
    by_id = {spec["candidate_id"]: spec for spec in specs}

    assert by_id["uniform_boundary_allocation_k9"]["candidate_family"] == "uniform_boundary_allocation"
    assert by_id["uniform_boundary_allocation_k9"]["oag_overrides"]["allocation_policy"] == "uniform_boundary"
    assert by_id["uniform_boundary_allocation_k9"]["oag_overrides"]["boundary_weight"] == 0.0
    assert by_id["random_boundary_expansion_seed11_k9"]["candidate_family"] == "random_boundary_expansion"
    assert by_id["random_boundary_expansion_seed11_k9"]["oag_overrides"]["allocation_policy"] == "random_boundary"
    assert by_id["random_boundary_expansion_seed11_k9"]["oag_overrides"]["allocation_seed"] == 11
    assert all("val" not in spec and "test" not in spec for spec in specs)


def test_oag_boundary_ablation_allocation_policies_do_not_follow_unreliability_order():
    graph = build_ordinal_score_graph(_toy_items(), score_min=2, score_max=12)
    boundary_rows = []
    for edge in graph["edges"]:
        score = 1.0 if edge["edge_id"] == "11_to_12" else 0.1
        boundary_rows.append({**edge, "unreliability_score": score})

    oag = allocate_boundary_budget(graph, boundary_rows, k=7, allocation_policy="unreliability", seed=1)
    uniform = allocate_boundary_budget(graph, boundary_rows, k=7, allocation_policy="uniform_boundary", seed=1)
    random_a = allocate_boundary_budget(graph, boundary_rows, k=7, allocation_policy="random_boundary", seed=3)
    random_b = allocate_boundary_budget(graph, boundary_rows, k=7, allocation_policy="random_boundary", seed=3)

    assert any(row.get("edge_id") == "11_to_12" for row in oag[:5])
    assert all(row.get("allocation_policy") == "uniform_boundary" for row in uniform)
    assert all(row.get("allocation_policy") == "random_boundary" for row in random_a)
    assert [row["target_score"] for row in random_a] == [row["target_score"] for row in random_b]
    assert [row["target_score"] for row in uniform] != [row["target_score"] for row in oag]


def test_oag_risk_controlled_candidate_specs_can_include_scale_ladder_parent():
    cfg = {
        "debug": {"seed": 43},
        "anchor_budget": {
            "oag_risk_controlled": {
                "include_scale_ladder_candidate": True,
                "scale_ladder_candidate_budgets": [9],
                "static_anchor_selection_seeds": [],
                "max_static_seed_candidates": 0,
                "include_retrieval_candidates": False,
                "oag_candidate_budgets": [],
            }
        },
    }

    specs = runner.oag_risk_controlled_candidate_specs(cfg, 9, 43)
    scale = next(spec for spec in specs if spec["candidate_id"] == "scale_ladder_k9")

    assert scale["candidate_family"] == "scale_ladder_backbone"
    assert scale["anchor_method"] == "scale_ladder_k_anchor"
    assert scale["anchor_selection_seed"] == 43
    assert "val" not in scale and "test" not in scale


def test_oag_risk_controlled_candidate_specs_can_include_density_scale_ladder_parent():
    cfg = {
        "debug": {"seed": 43},
        "anchor_budget": {
            "oag_risk_controlled": {
                "include_density_scale_ladder_candidate": True,
                "density_scale_ladder_candidate_budgets": [9],
                "static_anchor_selection_seeds": [],
                "max_static_seed_candidates": 0,
                "include_scale_ladder_candidate": False,
                "include_retrieval_candidates": False,
                "oag_candidate_budgets": [],
            }
        },
    }

    specs = runner.oag_risk_controlled_candidate_specs(cfg, 9, 43)
    density = next(spec for spec in specs if spec["candidate_id"] == "density_scale_ladder_k9")

    assert density["candidate_family"] == "density_scale_ladder_backbone"
    assert density["anchor_method"] == "density_scale_ladder_k_anchor"
    assert density["anchor_selection_seed"] == 43
    assert "val" not in density and "test" not in density


def test_oag_risk_controlled_candidate_specs_can_include_compact_density_ladder_parent():
    cfg = {
        "debug": {"seed": 43},
        "anchor_budget": {
            "oag_risk_controlled": {
                "include_compact_density_scale_ladder_candidate": True,
                "compact_density_scale_ladder_candidate_budgets": [9],
                "compact_density_scale_ladder_max_words": 123,
                "static_anchor_selection_seeds": [],
                "max_static_seed_candidates": 0,
                "oag_candidate_budgets": [],
            }
        },
    }

    specs = runner.oag_risk_controlled_candidate_specs(cfg, 9, 43)
    compact = next(spec for spec in specs if spec["candidate_id"] == "density_scale_ladder_compact123_k9")
    candidate_cfg = runner._candidate_config_for_oag_rc(cfg, compact)

    assert compact["candidate_family"] == "density_scale_ladder_backbone"
    assert compact["anchor_method"] == "density_scale_ladder_k_anchor"
    assert compact["density_scale_ladder_overrides"]["anchor_max_words"] == 123
    assert candidate_cfg["anchor_budget"]["density_scale_ladder"]["anchor_max_words"] == 123


def test_scale_grounded_instruction_protocol_is_score_scale_specific():
    cfg = {
        "data": {"score_min": 2, "score_max": 12, "essay_set": 1},
        "induction": {"official_criteria": "Evaluate holistically."},
        "instruction_protocol": {"task_brief": "Persuasive essay scoring."},
    }
    train = _toy_items()
    val_diag = [
        {"essay_id": 100 + i, "essay_text": f"diag {score}", "domain1_score": score}
        for i, score in enumerate([8, 8, 9, 10, 10, 11])
    ]
    profile = runner.protocol_profile_from_config(cfg, train, val_diag)
    instruction = runner.compose_instruction_protocol(cfg, "scale_grounded", profile)

    assert "Scale-Grounded Scoring Procedure" in instruction
    assert "nearest anchor scores" in instruction
    assert "Do not collapse upper-middle" in instruction
    assert "Diagnostic-dense score levels" in instruction
    assert "final_score" in instruction


def test_oag_risk_controlled_candidate_specs_can_include_scale_grounded_protocols():
    cfg = {
        "debug": {"seed": 43},
        "anchor_budget": {
            "oag_risk_controlled": {
                "include_scale_grounded_protocol_candidates": True,
                "scale_grounded_candidate_budgets": [9],
                "scale_grounded_static_anchor_selection_seeds": [42],
                "scale_grounded_include_density_ladder": True,
                "scale_grounded_include_compact_density_ladder": True,
                "compact_density_scale_ladder_max_words": 111,
                "scale_grounded_include_retrieval": True,
                "static_anchor_selection_seeds": [],
                "max_static_seed_candidates": 0,
                "oag_candidate_budgets": [],
            }
        },
    }

    specs = runner.oag_risk_controlled_candidate_specs(cfg, 9, 43)
    by_id = {spec["candidate_id"]: spec for spec in specs}

    assert by_id["scale_grounded_static_seed42_k9"]["instruction_mode"] == "scale_grounded"
    assert by_id["scale_grounded_static_seed42_k9"]["anchor_method"] == "static_k_anchor"
    assert by_id["scale_grounded_density_scale_ladder_k9"]["anchor_method"] == "density_scale_ladder_k_anchor"
    assert by_id["scale_grounded_density_scale_ladder_compact111_k9"]["density_scale_ladder_overrides"]["anchor_max_words"] == 111
    assert by_id["scale_grounded_retrieval_k9"]["anchor_method"] == "retrieval_k_anchor"
    assert all("test" not in spec and "val_sel" not in spec for spec in specs)


def test_rc_oag_lean_configs_use_rg_oag_and_disable_compiled_instruction():
    for name in [
        "anchor_budget_rc_oag_lean_p1_seed42.yaml",
        "anchor_budget_rc_oag_lean_p1_seed43.yaml",
        "anchor_budget_rc_oag_lean_p2_seed42.yaml",
        "anchor_budget_rc_oag_lean_p2_seed43.yaml",
        "anchor_budget_rc_oag_lean_p7_seed42.yaml",
        "anchor_budget_rc_oag_lean_p7_seed43.yaml",
    ]:
        cfg = yaml.safe_load((Path("configs") / name).read_text(encoding="utf-8"))
        rc_cfg = cfg["anchor_budget"]["oag_risk_controlled"]
        assert rc_cfg["include_scale_ladder_candidate"] is True
        assert rc_cfg["include_density_scale_ladder_candidate"] is True
        assert rc_cfg["include_compact_density_scale_ladder_candidate"] is True
        assert rc_cfg["include_scale_grounded_protocol_candidates"] is True
        assert rc_cfg["include_retrieval_grounded_oag_candidates"] is True
        assert rc_cfg["include_boundary_instruction_candidates"] is False

        specs = runner.oag_risk_controlled_candidate_specs(cfg, 9, int(cfg["debug"]["seed"]))
        ids = {spec["candidate_id"] for spec in specs}
        assert "scale_ladder_k9" in ids
        assert "density_scale_ladder_k9" in ids
        assert "density_scale_ladder_compact320_k9" in ids
        assert "scale_grounded_static_seed42_k9" in ids
        assert "scale_grounded_density_scale_ladder_k9" in ids
        assert "scale_grounded_retrieval_k9" in ids
        assert "oag_retrieval_grounded_anchor_only_k9" in ids
        assert not any("compiled" in candidate_id for candidate_id in ids)


def test_oag_risk_controlled_candidate_specs_can_include_no_anchor_fallback():
    cfg = {
        "debug": {"seed": 42},
        "anchor_budget": {
            "oag_risk_controlled": {
                "include_no_anchor_candidate": True,
                "static_anchor_selection_seeds": [42],
                "max_static_seed_candidates": 1,
                "include_retrieval_candidates": False,
                "oag_candidate_budgets": [9],
                "oag_local_selection_policies": ["weighted_local"],
            }
        },
    }

    specs = runner.oag_risk_controlled_candidate_specs(cfg, 9, 42)
    no_anchor = specs[0]

    assert no_anchor["candidate_id"] == "no_anchor"
    assert no_anchor["candidate_family"] == "no_anchor_backbone"
    assert no_anchor["anchor_method"] == "no_anchor"
    assert no_anchor["k"] == 0


def test_oag_risk_controlled_candidate_specs_separate_anchor_only_and_compiled_instruction():
    cfg = {
        "debug": {"seed": 42},
        "anchor_budget": {
            "oag_risk_controlled": {
                "include_oag_anchor_only_candidates": True,
                "include_boundary_instruction_candidates": True,
                "include_retrieval_grounded_oag_candidates": True,
                "oag_candidate_budgets": [9],
                "oag_local_selection_policies": ["weighted_local"],
                "static_anchor_selection_seeds": [],
                "max_static_seed_candidates": 0,
            }
        },
    }

    specs = runner.oag_risk_controlled_candidate_specs(cfg, 9, 42)
    by_id = {spec["candidate_id"]: spec for spec in specs}

    assert by_id["oag_weighted_local_anchor_only_k9"]["candidate_family"] == "ordinal_boundary_budget"
    assert by_id["oag_weighted_local_anchor_only_k9"]["oag_overrides"]["protocol_mode"] == "plain"
    assert by_id["oag_weighted_local_compiled_k9"]["candidate_family"] == "ordinal_boundary_instruction_budget"
    assert by_id["oag_weighted_local_compiled_k9"]["oag_overrides"]["protocol_mode"] == "boundary_compact"
    assert by_id["oag_retrieval_grounded_anchor_only_k9"]["oag_overrides"]["local_selection_policy"] == "retrieval_grounded"
    assert by_id["oag_retrieval_grounded_compiled_k9"]["oag_overrides"]["protocol_mode"] == "boundary_compact"


def test_oag_risk_controlled_candidate_specs_can_disable_static_candidates():
    cfg = {
        "debug": {"seed": 43},
        "anchor_budget": {
            "oag_risk_controlled": {
                "static_anchor_selection_seeds": [42, 0, 1],
                "max_static_seed_candidates": 0,
                "include_retrieval_candidates": True,
                "retrieval_candidate_budgets": [9],
                "oag_candidate_budgets": [9],
                "oag_local_selection_policies": ["weighted_local"],
                "include_retrieval_grounded_oag_candidates": False,
            }
        },
    }

    specs = runner.oag_risk_controlled_candidate_specs(cfg, 9, 43)
    ids = [spec["candidate_id"] for spec in specs]

    assert "retrieval_k9" in ids
    assert "oag_weighted_local_anchor_only_k9" in ids
    assert not any(spec["candidate_family"] == "static_backbone" for spec in specs)


def test_oag_risk_controlled_candidate_specs_can_separate_split_and_anchor_seed():
    cfg = {
        "debug": {"seed": 43},
        "anchor_budget": {
            "oag_risk_controlled": {
                "static_anchor_selection_seeds": [42],
                "include_split_seed_static_candidate": False,
                "max_static_seed_candidates": 1,
                "include_retrieval_candidates": False,
                "oag_candidate_budgets": [9],
                "oag_local_selection_policies": ["weighted_local"],
            }
        },
    }

    specs = runner.oag_risk_controlled_candidate_specs(cfg, 9, 43)
    ids = [spec["candidate_id"] for spec in specs]

    assert "static_seed42_k9" in ids
    assert "static_seed43_k9" not in ids


def test_oag_risk_controlled_objective_penalizes_unstable_high_mae_candidate():
    cfg = {
        "anchor_budget": {
            "oag_risk_controlled": {
                "selection_objective": {
                    "qwk_weight": 0.70,
                    "qwk_lower_weight": 0.30,
                    "mae_weight": 0.55,
                    "bootstrap_std_weight": 0.20,
                }
            }
        }
    }
    stable = {
        "qwk": 0.45,
        "mae": 1.0,
        "high_recall": 0.40,
        "range_coverage": 0.50,
        "score_compression_index": 0.95,
        "score_tv": 0.35,
    }
    fragile = {
        "qwk": 0.46,
        "mae": 1.9,
        "high_recall": 0.44,
        "range_coverage": 0.55,
        "score_compression_index": 1.10,
        "score_tv": 0.36,
    }

    stable_obj = runner.oag_risk_controlled_selection_objective(
        stable,
        token_cost=6000,
        anchor_count=9,
        score_min=2,
        score_max=12,
        config=cfg,
        stability={"qwk_lower": 0.42, "qwk_std": 0.03},
    )
    fragile_obj = runner.oag_risk_controlled_selection_objective(
        fragile,
        token_cost=9000,
        anchor_count=15,
        score_min=2,
        score_max=12,
        config=cfg,
        stability={"qwk_lower": 0.36, "qwk_std": 0.10},
    )

    assert stable_obj > fragile_obj


def test_oag_risk_controlled_objective_penalizes_diag_sel_disagreement():
    cfg = {
        "anchor_budget": {
            "oag_risk_controlled": {
                "selection_objective": {
                    "qwk_weight": 0.70,
                    "diag_qwk_weight": 0.35,
                    "diag_sel_gap_weight": 0.60,
                    "diag_sel_mae_gap_weight": 0.15,
                }
            }
        }
    }
    consistent = {
        "qwk": 0.48,
        "mae": 1.0,
        "val_diag_qwk": 0.44,
        "val_diag_mae": 1.05,
        "high_recall": 0.35,
        "range_coverage": 0.50,
        "score_compression_index": 0.95,
        "score_tv": 0.20,
    }
    overfit = {
        "qwk": 0.58,
        "mae": 0.9,
        "val_diag_qwk": 0.16,
        "val_diag_mae": 1.8,
        "high_recall": 0.50,
        "range_coverage": 0.50,
        "score_compression_index": 0.95,
        "score_tv": 0.20,
    }

    assert runner.oag_risk_controlled_selection_objective(
        consistent,
        token_cost=6000,
        anchor_count=9,
        score_min=2,
        score_max=12,
        config=cfg,
        stability={"qwk_lower": 0.44, "qwk_std": 0.04},
    ) > runner.oag_risk_controlled_selection_objective(
        overfit,
        token_cost=6000,
        anchor_count=9,
        score_min=2,
        score_max=12,
        config=cfg,
        stability={"qwk_lower": 0.45, "qwk_std": 0.04},
    )


def test_aprc_sci_uses_closeness_to_one():
    cfg = {
        "anchor_budget": {
            "oag_risk_controlled": {
                "selection_objective": {
                    "qwk_weight": 0.0,
                    "qwk_lower_weight": 0.0,
                    "mae_weight": 0.0,
                    "range_weight": 0.0,
                    "high_recall_weight": 0.0,
                    "sci_weight": 1.0,
                    "tv_weight": 0.0,
                    "token_weight": 0.0,
                    "anchor_count_weight": 0.0,
                    "bootstrap_std_weight": 0.0,
                }
            }
        }
    }
    aligned = {"qwk": 0.0, "mae": 0.0, "score_compression_index": 1.0}
    overexpanded = {"qwk": 0.0, "mae": 0.0, "score_compression_index": 1.8}
    collapsed = {"qwk": 0.0, "mae": 0.0, "score_compression_index": 0.2}

    aligned_obj = runner.oag_risk_controlled_selection_objective(
        aligned, token_cost=0, anchor_count=9, score_min=2, score_max=12, config=cfg
    )
    overexpanded_obj = runner.oag_risk_controlled_selection_objective(
        overexpanded, token_cost=0, anchor_count=9, score_min=2, score_max=12, config=cfg
    )
    collapsed_obj = runner.oag_risk_controlled_selection_objective(
        collapsed, token_cost=0, anchor_count=9, score_min=2, score_max=12, config=cfg
    )

    assert aligned_obj > overexpanded_obj
    assert aligned_obj > collapsed_obj


def test_oag_risk_controlled_diag_consistency_guard_can_fallback_to_parent():
    cfg = {
        "anchor_budget": {
            "oag_risk_controlled": {
                "fallback_candidate_id": "static_seed42_k9",
                "diag_consistency_enabled": True,
                "max_diag_sel_qwk_gap": 0.25,
            }
        }
    }
    rows = [
        {
            "candidate_id": "static_seed42_k9",
            "anchor_count": 9,
            "val_sel_qwk": 0.42,
            "val_diag_qwk": 0.37,
            "val_sel_mae": 1.2,
            "bootstrap_qwk_lower": 0.30,
            "oag_rc_objective": 0.30,
        },
        {
            "candidate_id": "static_seed1_k9",
            "anchor_count": 9,
            "val_sel_qwk": 0.58,
            "val_diag_qwk": 0.15,
            "val_sel_mae": 1.0,
            "bootstrap_qwk_lower": 0.45,
            "oag_rc_objective": 0.50,
        },
    ]

    selected, _, reason = runner.choose_oag_risk_controlled_candidate(rows, config=cfg, base_k=9)

    assert selected["candidate_id"] == "static_seed42_k9"
    assert reason == "fallback_parent_diag_sel_consistency_guard"


def test_oag_risk_controlled_dynamic_parent_uses_same_budget_validation_candidates():
    cfg = {
        "anchor_budget": {
            "oag_risk_controlled": {
                "dynamic_parent_enabled": True,
                "diag_consistency_enabled": True,
                "max_diag_sel_qwk_gap": 0.30,
                "expanded_candidate_min_qwk_gain": 0.08,
            }
        }
    }
    rows = [
        {
            "candidate_id": "static_seed42_k9",
            "candidate_family": "static_backbone",
            "anchor_count": 9,
            "val_sel_qwk": 0.22,
            "val_diag_qwk": 0.47,
            "val_sel_mae": 5.9,
            "bootstrap_qwk_lower": 0.21,
            "oag_rc_objective": 0.09,
        },
        {
            "candidate_id": "retrieval_k9",
            "candidate_family": "retrieval_backbone",
            "anchor_count": 9,
            "val_sel_qwk": 0.34,
            "val_diag_qwk": 0.77,
            "val_sel_mae": 3.8,
            "bootstrap_qwk_lower": 0.16,
            "oag_rc_objective": 0.19,
        },
        {
            "candidate_id": "oag_static_score_coverage_k9",
            "candidate_family": "ordinal_boundary_budget",
            "anchor_count": 9,
            "val_sel_qwk": 0.38,
            "val_diag_qwk": 0.66,
            "val_sel_mae": 3.5,
            "bootstrap_qwk_lower": 0.36,
            "oag_rc_objective": 0.33,
        },
        {
            "candidate_id": "oag_static_score_coverage_k19",
            "candidate_family": "ordinal_boundary_budget",
            "anchor_count": 19,
            "val_sel_qwk": 0.42,
            "val_diag_qwk": 0.58,
            "val_sel_mae": 3.6,
            "bootstrap_qwk_lower": 0.27,
            "oag_rc_objective": 0.35,
        },
    ]

    selected, parent, reason = runner.choose_oag_risk_controlled_candidate(rows, config=cfg, base_k=9)

    assert parent["candidate_id"] == "oag_static_score_coverage_k9"
    assert parent["oag_rc_parent_selection_reason"] == "dynamic_same_budget_parent"
    assert selected["candidate_id"] == "oag_static_score_coverage_k9"
    assert reason == "fallback_parent_expansion_qwk_margin_guard"


def test_oag_risk_controlled_dynamic_parent_can_choose_no_anchor_when_anchor_bank_is_risky():
    cfg = {
        "anchor_budget": {
            "oag_risk_controlled": {
                "include_no_anchor_candidate": True,
                "dynamic_parent_enabled": True,
                "diag_consistency_enabled": True,
                "max_diag_sel_qwk_gap": 0.30,
            }
        }
    }
    rows = [
        {
            "candidate_id": "no_anchor",
            "candidate_family": "no_anchor_backbone",
            "anchor_count": 0,
            "val_sel_qwk": 0.41,
            "val_diag_qwk": 0.39,
            "val_sel_mae": 0.7,
            "bootstrap_qwk_lower": 0.34,
            "oag_rc_objective": 0.42,
        },
        {
            "candidate_id": "static_seed42_k9",
            "candidate_family": "static_backbone",
            "anchor_count": 9,
            "val_sel_qwk": 0.45,
            "val_diag_qwk": 0.02,
            "val_sel_mae": 0.6,
            "bootstrap_qwk_lower": 0.12,
            "oag_rc_objective": 0.46,
        },
        {
            "candidate_id": "retrieval_k9",
            "candidate_family": "retrieval_backbone",
            "anchor_count": 9,
            "val_sel_qwk": 0.33,
            "val_diag_qwk": 0.31,
            "val_sel_mae": 0.8,
            "bootstrap_qwk_lower": 0.25,
            "oag_rc_objective": 0.30,
        },
    ]

    selected, parent, reason = runner.choose_oag_risk_controlled_candidate(rows, config=cfg, base_k=9)

    assert parent["candidate_id"] == "no_anchor"
    assert parent["oag_rc_parent_selection_reason"] == "dynamic_same_budget_parent"
    assert selected["candidate_id"] == "no_anchor"
    assert reason == "parent_selected_by_objective"


def test_oag_risk_controlled_conservative_parent_tiebreak_prefers_stable_backbone():
    cfg = {
        "anchor_budget": {
            "oag_risk_controlled": {
                "dynamic_parent_enabled": True,
                "conservative_parent_selection_enabled": True,
                "parent_objective_indifference_margin": 0.015,
            }
        }
    }
    rows = [
        {
            "candidate_id": "oag_weighted_local_anchor_only_k9",
            "candidate_family": "ordinal_boundary_budget",
            "anchor_count": 9,
            "val_sel_qwk": 0.2371,
            "val_diag_qwk": 0.2561,
            "val_sel_mae": 1.70,
            "val_sel_score_tv": 0.62,
            "val_sel_sci": 0.89,
            "val_sel_range_coverage": 0.72,
            "val_sel_high_recall": 0.13,
            "bootstrap_qwk_lower": 0.1673,
            "oag_rc_objective": 0.1859,
            "anchor_token_cost": 3600,
        },
        {
            "candidate_id": "static_seed42_k9",
            "candidate_family": "static_backbone",
            "anchor_count": 9,
            "val_sel_qwk": 0.2546,
            "val_diag_qwk": 0.2015,
            "val_sel_mae": 1.55,
            "val_sel_score_tv": 0.50,
            "val_sel_sci": 0.82,
            "val_sel_range_coverage": 0.64,
            "val_sel_high_recall": 0.07,
            "bootstrap_qwk_lower": 0.2114,
            "oag_rc_objective": 0.1849,
            "anchor_token_cost": 2900,
        },
    ]

    selected, parent, reason = runner.choose_oag_risk_controlled_candidate(rows, config=cfg, base_k=9)

    assert parent["candidate_id"] == "static_seed42_k9"
    assert parent["oag_rc_parent_selection_reason"] == "dynamic_same_budget_parent_conservative_tiebreak"
    assert selected["candidate_id"] == "static_seed42_k9"
    assert reason == "parent_selected_by_objective"


def test_oag_risk_controlled_boundary_ablation_candidates_not_parent_eligible_by_default():
    cfg = {
        "anchor_budget": {
            "oag_risk_controlled": {
                "dynamic_parent_enabled": True,
            }
        }
    }
    rows = [
        {
            "candidate_id": "random_boundary_expansion_seed43_k9",
            "candidate_family": "random_boundary_expansion",
            "anchor_count": 9,
            "val_sel_qwk": 0.27,
            "val_diag_qwk": 0.39,
            "val_sel_mae": 1.79,
            "bootstrap_qwk_lower": 0.16,
            "oag_rc_objective": 0.20,
        },
        {
            "candidate_id": "static_seed42_k9",
            "candidate_family": "static_backbone",
            "anchor_count": 9,
            "val_sel_qwk": 0.28,
            "val_diag_qwk": 0.16,
            "val_sel_mae": 1.95,
            "bootstrap_qwk_lower": 0.23,
            "oag_rc_objective": 0.15,
        },
    ]

    annotated = runner.annotate_oag_risk_certificate_rows(rows, config=cfg, base_k=9)
    by_id = {row["candidate_id"]: row for row in annotated}
    reasons = json.loads(by_id["random_boundary_expansion_seed43_k9"]["oag_rc_risk_reject_reasons"])
    selected, parent, reason = runner.choose_oag_risk_controlled_candidate(annotated, config=cfg, base_k=9)

    assert by_id["random_boundary_expansion_seed43_k9"]["oag_rc_risk_certificate_pass"] is False
    assert "ablation_candidate_not_parent_eligible" in reasons
    assert selected["candidate_id"] == "static_seed42_k9"
    assert parent["candidate_id"] == "static_seed42_k9"
    assert reason == "parent_selected_by_objective"


def test_oag_risk_controlled_conservative_parent_keeps_clear_oag_win():
    cfg = {
        "anchor_budget": {
            "oag_risk_controlled": {
                "dynamic_parent_enabled": True,
                "conservative_parent_selection_enabled": True,
                "parent_objective_indifference_margin": 0.015,
            }
        }
    }
    rows = [
        {
            "candidate_id": "oag_retrieval_grounded_anchor_only_k9",
            "candidate_family": "retrieval_grounded_ordinal_boundary_budget",
            "anchor_count": 9,
            "val_sel_qwk": 0.4730,
            "val_diag_qwk": 0.3093,
            "val_sel_mae": 1.38,
            "val_sel_score_tv": 0.42,
            "val_sel_sci": 0.99,
            "val_sel_range_coverage": 0.72,
            "val_sel_high_recall": 0.20,
            "bootstrap_qwk_lower": 0.3905,
            "oag_rc_objective": 0.4132,
            "anchor_token_cost": 3600,
        },
        {
            "candidate_id": "static_seed42_k9",
            "candidate_family": "static_backbone",
            "anchor_count": 9,
            "val_sel_qwk": 0.3300,
            "val_diag_qwk": 0.2414,
            "val_sel_mae": 1.44,
            "val_sel_score_tv": 0.44,
            "val_sel_sci": 0.81,
            "val_sel_range_coverage": 0.63,
            "val_sel_high_recall": 0.06,
            "bootstrap_qwk_lower": 0.2692,
            "oag_rc_objective": 0.2698,
            "anchor_token_cost": 2900,
        },
    ]

    selected, parent, reason = runner.choose_oag_risk_controlled_candidate(rows, config=cfg, base_k=9)

    assert parent["candidate_id"] == "oag_retrieval_grounded_anchor_only_k9"
    assert parent["oag_rc_parent_selection_reason"] == "dynamic_same_budget_parent"
    assert selected["candidate_id"] == "oag_retrieval_grounded_anchor_only_k9"
    assert reason == "parent_selected_by_objective"


def test_oag_risk_certificate_rows_expose_diag_and_scale_reject_reasons():
    cfg = {
        "data": {"score_min": 2, "score_max": 24},
        "anchor_budget": {
            "oag_risk_controlled": {
                "include_no_anchor_candidate": True,
                "dynamic_parent_enabled": True,
                "diag_consistency_enabled": True,
                "max_diag_sel_qwk_gap": 0.30,
                "scale_risk_guard_enabled": True,
                "scale_risk_wide_span_threshold": 12,
                "scale_risk_wide_min_range_coverage": 0.30,
            }
        },
    }
    rows = [
        {
            "candidate_id": "retrieval_k9",
            "candidate_family": "retrieval_backbone",
            "anchor_count": 9,
            "val_sel_qwk": 0.36,
            "val_diag_qwk": 0.42,
            "val_sel_range_coverage": 0.39,
        },
        {
            "candidate_id": "oag_overfit_k9",
            "candidate_family": "ordinal_boundary_budget",
            "anchor_count": 9,
            "val_sel_qwk": 0.63,
            "val_diag_qwk": 0.18,
            "val_sel_range_coverage": 0.26,
        },
    ]

    annotated = runner.annotate_oag_risk_certificate_rows(rows, config=cfg, base_k=9)
    by_id = {row["candidate_id"]: row for row in annotated}

    assert by_id["retrieval_k9"]["oag_rc_risk_certificate_pass"] is True
    assert by_id["oag_overfit_k9"]["oag_rc_diag_consistency_pass"] is False
    assert by_id["oag_overfit_k9"]["oag_rc_scale_risk_pass"] is False
    reasons = json.loads(by_id["oag_overfit_k9"]["oag_rc_risk_reject_reasons"])
    assert "diag_sel_qwk_gap" in reasons
    assert "scale_range_coverage" in reasons


def test_aprc_rejects_vsel_best_if_certificate_fails():
    cfg = {
        "data": {"score_min": 2, "score_max": 24},
        "anchor_budget": {
            "oag_risk_controlled": {
                "dynamic_parent_enabled": True,
                "diag_consistency_enabled": True,
                "max_diag_sel_qwk_gap": 0.25,
                "scale_risk_guard_enabled": True,
                "scale_risk_wide_span_threshold": 12,
                "scale_risk_wide_min_range_coverage": 0.30,
            }
        },
    }
    rows = [
        {
            "candidate_id": "retrieval_k9",
            "candidate_family": "retrieval_backbone",
            "anchor_count": 9,
            "val_sel_qwk": 0.42,
            "val_diag_qwk": 0.40,
            "val_sel_mae": 3.0,
            "bootstrap_qwk_lower": 0.35,
            "oag_rc_objective": 0.40,
            "val_sel_range_coverage": 0.40,
        },
        {
            "candidate_id": "oag_vsel_winner_k9",
            "candidate_family": "ordinal_boundary_budget",
            "anchor_count": 9,
            "val_sel_qwk": 0.70,
            "val_diag_qwk": 0.20,
            "val_sel_mae": 2.0,
            "bootstrap_qwk_lower": 0.68,
            "oag_rc_objective": 0.70,
            "val_sel_range_coverage": 0.20,
        },
    ]

    annotated = runner.annotate_oag_risk_certificate_rows(rows, config=cfg, base_k=9)
    selected, parent, reason = runner.choose_oag_risk_controlled_candidate(annotated, config=cfg, base_k=9)

    assert json.loads(next(row for row in annotated if row["candidate_id"] == "oag_vsel_winner_k9")["oag_rc_risk_reject_reasons"])
    assert selected["candidate_id"] == "retrieval_k9"
    assert parent["candidate_id"] == "retrieval_k9"
    assert reason == "parent_selected_by_objective"


def test_oag_risk_controlled_scale_risk_guard_filters_low_range_parent():
    cfg = {
        "data": {"score_min": 2, "score_max": 24},
        "anchor_budget": {
            "oag_risk_controlled": {
                "dynamic_parent_enabled": True,
                "scale_risk_guard_enabled": True,
                "scale_risk_wide_span_threshold": 12,
                "scale_risk_wide_min_range_coverage": 0.30,
            }
        },
    }
    rows = [
        {
            "candidate_id": "retrieval_k9",
            "candidate_family": "retrieval_backbone",
            "anchor_count": 9,
            "val_sel_qwk": 0.36,
            "val_diag_qwk": 0.42,
            "val_sel_mae": 4.49,
            "bootstrap_qwk_lower": 0.30,
            "oag_rc_objective": 0.34,
            "val_sel_range_coverage": 0.39,
        },
        {
            "candidate_id": "oag_weighted_local_k9",
            "candidate_family": "ordinal_boundary_budget",
            "anchor_count": 9,
            "val_sel_qwk": 0.63,
            "val_diag_qwk": 0.48,
            "val_sel_mae": 3.10,
            "bootstrap_qwk_lower": 0.62,
            "oag_rc_objective": 0.63,
            "val_sel_range_coverage": 0.26,
        },
    ]

    selected, parent, reason = runner.choose_oag_risk_controlled_candidate(rows, config=cfg, base_k=9)

    assert parent["candidate_id"] == "retrieval_k9"
    assert parent["oag_rc_parent_selection_reason"] == "dynamic_same_budget_parent"
    assert selected["candidate_id"] == "retrieval_k9"
    assert reason == "parent_selected_by_objective"


def test_oag_risk_controlled_scale_risk_guard_does_not_empty_parent_candidates():
    cfg = {
        "data": {"score_min": 2, "score_max": 24},
        "anchor_budget": {
            "oag_risk_controlled": {
                "dynamic_parent_enabled": True,
                "scale_risk_guard_enabled": True,
                "scale_risk_wide_span_threshold": 12,
                "scale_risk_wide_min_range_coverage": 0.30,
            }
        },
    }
    rows = [
        {
            "candidate_id": "retrieval_k9",
            "candidate_family": "retrieval_backbone",
            "anchor_count": 9,
            "val_sel_qwk": 0.36,
            "val_diag_qwk": 0.42,
            "val_sel_mae": 4.49,
            "bootstrap_qwk_lower": 0.30,
            "oag_rc_objective": 0.34,
            "val_sel_range_coverage": 0.25,
        },
        {
            "candidate_id": "oag_weighted_local_k9",
            "candidate_family": "ordinal_boundary_budget",
            "anchor_count": 9,
            "val_sel_qwk": 0.63,
            "val_diag_qwk": 0.48,
            "val_sel_mae": 3.10,
            "bootstrap_qwk_lower": 0.62,
            "oag_rc_objective": 0.63,
            "val_sel_range_coverage": 0.26,
        },
    ]

    selected, parent, reason = runner.choose_oag_risk_controlled_candidate(rows, config=cfg, base_k=9)

    assert parent["candidate_id"] == "oag_weighted_local_k9"
    assert selected["candidate_id"] == "oag_weighted_local_k9"
    assert reason == "parent_selected_by_objective"


def test_oag_risk_controlled_expansion_guard_requires_lower_bound_margin():
    cfg = {
        "anchor_budget": {
            "oag_risk_controlled": {
                "fallback_candidate_id": "static_seed42_k9",
                "expanded_candidate_min_qwk_gain": 0.08,
                "expanded_candidate_min_qwk_lower_gain": 0.10,
            }
        }
    }
    rows = [
        {
            "candidate_id": "static_seed42_k9",
            "anchor_count": 9,
            "val_sel_qwk": 0.448,
            "val_sel_mae": 1.22,
            "bootstrap_qwk_lower": 0.333,
            "oag_rc_objective": 0.37,
        },
        {
            "candidate_id": "oag_static_score_coverage_k19",
            "anchor_count": 18,
            "val_sel_qwk": 0.525,
            "val_sel_mae": 1.12,
            "bootstrap_qwk_lower": 0.411,
            "oag_rc_objective": 0.46,
        },
    ]

    selected, parent, reason = runner.choose_oag_risk_controlled_candidate(rows, config=cfg, base_k=9)

    assert parent["candidate_id"] == "static_seed42_k9"
    assert selected["candidate_id"] == "static_seed42_k9"
    assert reason == "fallback_parent_expansion_qwk_margin_guard"


def test_oag_risk_controlled_expansion_guard_accepts_clear_stable_gain():
    cfg = {
        "anchor_budget": {
            "oag_risk_controlled": {
                "fallback_candidate_id": "static_seed42_k9",
                "expanded_candidate_min_qwk_gain": 0.08,
                "expanded_candidate_min_qwk_lower_gain": 0.10,
            }
        }
    }
    rows = [
        {
            "candidate_id": "static_seed42_k9",
            "anchor_count": 9,
            "val_sel_qwk": 0.40,
            "val_sel_mae": 1.30,
            "bootstrap_qwk_lower": 0.28,
            "oag_rc_objective": 0.31,
        },
        {
            "candidate_id": "oag_static_score_coverage_k15",
            "anchor_count": 14,
            "val_sel_qwk": 0.51,
            "val_sel_mae": 1.20,
            "bootstrap_qwk_lower": 0.41,
            "oag_rc_objective": 0.45,
        },
    ]

    selected, _, reason = runner.choose_oag_risk_controlled_candidate(rows, config=cfg, base_k=9)

    assert selected["candidate_id"] == "oag_static_score_coverage_k15"
    assert reason == "accepted_risk_controlled_candidate"


def test_oag_risk_controlled_expansion_guard_accepts_diag_supported_boundary_gain():
    cfg = {
        "anchor_budget": {
            "oag_risk_controlled": {
                "fallback_candidate_id": "static_seed42_k9",
                "expanded_candidate_min_qwk_gain": 0.08,
                "expanded_candidate_min_qwk_lower_gain": 0.10,
                "expanded_candidate_relaxed_min_qwk_lower_gain": 0.05,
                "expanded_candidate_min_diag_qwk_gain": 0.05,
                "expanded_candidate_min_boundary_gain": 0.02,
            }
        }
    }
    rows = [
        {
            "candidate_id": "static_seed42_k9",
            "anchor_count": 9,
            "val_sel_qwk": 0.222,
            "val_diag_qwk": 0.467,
            "val_sel_mae": 5.92,
            "val_sel_high_recall": 0.154,
            "val_sel_range_coverage": 0.391,
            "val_sel_score_tv": 0.854,
            "bootstrap_qwk_lower": 0.212,
            "oag_rc_objective": 0.09,
        },
        {
            "candidate_id": "oag_static_score_coverage_k19",
            "anchor_count": 19,
            "val_sel_qwk": 0.416,
            "val_diag_qwk": 0.580,
            "val_sel_mae": 4.44,
            "val_sel_high_recall": 0.231,
            "val_sel_range_coverage": 0.391,
            "val_sel_score_tv": 0.771,
            "bootstrap_qwk_lower": 0.266,
            "oag_rc_objective": 0.35,
        },
    ]

    selected, _, reason = runner.choose_oag_risk_controlled_candidate(rows, config=cfg, base_k=9)

    assert selected["candidate_id"] == "oag_static_score_coverage_k19"
    assert reason == "accepted_risk_controlled_candidate"


def test_oag_risk_controlled_expansion_guard_rejects_relaxed_lower_without_boundary_support():
    cfg = {
        "anchor_budget": {
            "oag_risk_controlled": {
                "fallback_candidate_id": "static_seed42_k9",
                "expanded_candidate_min_qwk_gain": 0.08,
                "expanded_candidate_min_qwk_lower_gain": 0.10,
                "expanded_candidate_relaxed_min_qwk_lower_gain": 0.05,
                "expanded_candidate_min_diag_qwk_gain": 0.05,
                "expanded_candidate_min_boundary_gain": 0.02,
            }
        }
    }
    rows = [
        {
            "candidate_id": "static_seed42_k9",
            "anchor_count": 9,
            "val_sel_qwk": 0.22,
            "val_diag_qwk": 0.47,
            "val_sel_mae": 5.9,
            "val_sel_high_recall": 0.15,
            "val_sel_range_coverage": 0.39,
            "val_sel_score_tv": 0.80,
            "bootstrap_qwk_lower": 0.21,
            "oag_rc_objective": 0.09,
        },
        {
            "candidate_id": "oag_static_score_coverage_k19",
            "anchor_count": 19,
            "val_sel_qwk": 0.41,
            "val_diag_qwk": 0.58,
            "val_sel_mae": 4.4,
            "val_sel_high_recall": 0.151,
            "val_sel_range_coverage": 0.391,
            "val_sel_score_tv": 0.79,
            "bootstrap_qwk_lower": 0.265,
            "oag_rc_objective": 0.35,
        },
    ]

    selected, _, reason = runner.choose_oag_risk_controlled_candidate(rows, config=cfg, base_k=9)

    assert selected["candidate_id"] == "static_seed42_k9"
    assert reason == "fallback_parent_expansion_bootstrap_guard"


def test_oag_risk_controlled_specs_include_retrieval_grounded_oag_candidates():
    cfg = {
        "debug": {"seed": 42},
        "anchor_budget": {
            "oag_risk_controlled": {
                "include_retrieval_grounded_oag_candidates": True,
                "retrieval_grounded_oag_candidate_budgets": [9, 15],
                "retrieval_grounded_oag_candidate_pool_per_node": 3,
            }
        },
    }

    specs = runner.oag_risk_controlled_candidate_specs(cfg, 9, 42)
    grounded = [spec for spec in specs if spec["candidate_family"] == "retrieval_grounded_ordinal_boundary_budget"]

    assert {spec["candidate_id"] for spec in grounded} == {
        "oag_retrieval_grounded_anchor_only_k9",
        "oag_retrieval_grounded_anchor_only_k15",
    }
    assert all(spec["oag_overrides"]["local_selection_policy"] == "retrieval_grounded" for spec in grounded)
    assert all(spec["oag_overrides"]["candidate_pool_per_node"] == 3 for spec in grounded)


def test_retrieval_grounded_oag_selection_stays_within_retrieval_top_n():
    train = [
        {"essay_id": 1, "essay_text": "alpha alpha alpha target", "domain1_score": 2},
        {"essay_id": 2, "essay_text": "beta beta unrelated", "domain1_score": 2},
        {"essay_id": 3, "essay_text": "gamma gamma unrelated", "domain1_score": 2},
    ]
    val_diag = [{"essay_id": 99, "essay_text": "alpha target", "domain1_score": 2}]
    allocation = [{"target_score": 2, "role": "mandatory_scale_node", "boundary_unreliability_score": 0.0}]
    stability_rows = [
        {"essay_id": 1, "stability_score": 0.0},
        {"essay_id": 2, "stability_score": 100.0},
        {"essay_id": 3, "stability_score": 100.0},
    ]

    selected, trace = select_oag_anchor_rows(
        train,
        val_diag,
        allocation,
        stability_rows,
        k=1,
        score_min=2,
        score_max=12,
        candidate_pool_per_node=1,
        retrieval_weight=0.10,
        stability_weight=10.0,
        boundary_weight=0.0,
        diversity_weight=0.0,
        token_weight=0.0,
        local_selection_policy="retrieval_grounded",
    )

    assert selected[0]["essay_id"] == 1
    assert trace[0]["retrieval_top_essay_id"] == 1
    assert trace[0]["retrieval_grounded_top_n_enforced"] is True


def test_weighted_local_oag_can_select_beyond_retrieval_top_n():
    train = [
        {"essay_id": 1, "essay_text": "alpha alpha alpha target", "domain1_score": 2},
        {"essay_id": 2, "essay_text": "beta beta unrelated", "domain1_score": 2},
        {"essay_id": 3, "essay_text": "gamma gamma unrelated", "domain1_score": 2},
    ]
    val_diag = [{"essay_id": 99, "essay_text": "alpha target", "domain1_score": 2}]
    allocation = [{"target_score": 2, "role": "mandatory_scale_node", "boundary_unreliability_score": 0.0}]
    stability_rows = [
        {"essay_id": 1, "stability_score": 0.0},
        {"essay_id": 2, "stability_score": 100.0},
        {"essay_id": 3, "stability_score": 50.0},
    ]

    selected, trace = select_oag_anchor_rows(
        train,
        val_diag,
        allocation,
        stability_rows,
        k=1,
        score_min=2,
        score_max=12,
        candidate_pool_per_node=1,
        retrieval_weight=0.10,
        stability_weight=10.0,
        boundary_weight=0.0,
        diversity_weight=0.0,
        token_weight=0.0,
        local_selection_policy="weighted_local",
    )

    assert selected[0]["essay_id"] == 2
    assert trace[0]["retrieval_top_essay_id"] == 1
    assert trace[0]["candidate_pool_size"] == 3
    assert trace[0]["retrieval_grounded_top_n_enforced"] is False


def test_oag_risk_controlled_fake_run_writes_selection_outputs(tmp_path):
    train = _toy_items()
    val = [
        {"essay_id": 100 + i, "essay_text": f"val {score}", "domain1_score": score}
        for i, score in enumerate([2, 3, 6, 7, 10, 11, 12, 12, 5, 8, 9, 4])
    ]
    test = [{"essay_id": 900 + i, "essay_text": f"test {score}", "domain1_score": score} for i, score in enumerate([2, 7, 12])]
    cfg = {
        "data": {"score_min": 2, "score_max": 12, "essay_set": 1},
        "debug": {"seed": 42},
        "bapr": {"val_diag_ratio": 0.5},
        "anchor_budget": {
            "oag_risk_controlled": {
                "static_anchor_selection_seeds": [42, 0],
                "max_static_seed_candidates": 2,
                "diag_consistency_enabled": True,
                "max_diag_sel_qwk_gap": 0.30,
                "oag_candidate_budgets": [9],
                "oag_local_selection_policies": ["static_score_coverage"],
                "selection_bootstrap": 2,
                "fallback_candidate_id": "static_seed42_k9",
            },
            "ordinal_anchor_graph": {
                "protocol_mode": "plain",
                "prompt_metadata_enabled": False,
                "local_selection_policy": "static_score_coverage",
                "anchor_order_policy": "deterministic_score_covered",
                "max_fallback_abs_gap": 1,
            },
            "stability_retrieval": {"n_bootstrap": 2, "per_slot_top_n": 3},
        },
    }

    summary = runner.run_one(
        method="oag_risk_controlled_k_anchor",
        k=9,
        config=cfg,
        fold=0,
        seed=42,
        train=train,
        val=val,
        test=test,
        instruction="Rubric",
        backend=None,
        root_out=tmp_path,
        split_hashes={},
    )

    exp_dir = Path(summary["exp_dir"])
    for name in [
        "oag_rc_val_split.json",
        "oag_rc_candidates.jsonl",
        "oag_rc_candidate_banks.jsonl",
        "oag_rc_selection.csv",
        "oag_rc_selected_protocol.json",
        "oag_rc_candidate_val_sel_predictions.csv",
        "anchor_bank.json",
        "predictions.csv",
        "score_boundary_metrics.json",
    ]:
        assert (exp_dir / name).exists()
    selected = json.loads((exp_dir / "oag_rc_selected_protocol.json").read_text(encoding="utf-8"))
    assert selected["selection_note"].startswith("OAG-RC constructs candidates from train + V_diag")
    with open(exp_dir / "oag_rc_selection.csv", newline="", encoding="utf-8") as f:
        selection_rows = list(csv.DictReader(f))
    assert "val_diag_qwk" in selection_rows[0]
    with open(exp_dir / "oag_rc_candidate_val_sel_predictions.csv", newline="", encoding="utf-8") as f:
        prediction_rows = list(csv.DictReader(f))
    assert {"val_diag", "val_sel"}.issubset({row["split"] for row in prediction_rows})
    assert runner.is_run_complete(exp_dir, "oag_risk_controlled_k_anchor")


def test_profile_adaptive_selects_scale_ladder_for_medium_holistic_scale(tmp_path):
    items = _toy_items()
    val = [
        {"essay_id": 1001, "essay_text": "excellent evidence organization language sophisticated", "domain1_score": 12},
        {"essay_id": 1002, "essay_text": "weak vague limited", "domain1_score": 2},
    ]
    cfg = {"anchor_budget": {"profile_adaptive": {"medium_span_max": 12}}}

    anchors, trace, chosen = profile_adaptive_anchors(
        items, val, 9, 2, 12, 42, cfg, "Rubric", backend=None, out_dir=tmp_path
    )

    assert chosen == "scale_ladder_k_anchor"
    assert len(anchors) == 9
    assert trace[0]["chosen_submethod"] == "scale_ladder_k_anchor"
    assert trace[0]["score_span"] == 10
    assert anchors[0].selection_reason.startswith("profile_adaptive:scale_ladder_k_anchor:")


def test_profile_adaptive_selects_stratified_rep_for_wide_scale(tmp_path):
    rows = []
    eid = 1
    for score in range(2, 25):
        rows.append(
            {
                "essay_id": eid,
                "essay_text": f"essay score {score} " + ("quality evidence " * max(1, score // 2)),
                "domain1_score": score,
            }
        )
        eid += 1
    val = [
        {"essay_id": 9001, "essay_text": "high quality evidence organization", "domain1_score": 22},
        {"essay_id": 9002, "essay_text": "low weak limited", "domain1_score": 3},
    ]
    cfg = {
        "anchor_budget": {
            "profile_adaptive": {"wide_strategy": "stratified_rep_guided_k_anchor"},
            "representation": {"mode": "tfidf", "max_candidates_per_score": 1, "token_cost_penalty": 0.0},
        }
    }

    anchors, trace, chosen = profile_adaptive_anchors(
        rows, val, 6, 2, 24, 42, cfg, "Rubric", backend=None, out_dir=tmp_path
    )

    assert chosen == "stratified_rep_guided_k_anchor"
    assert len(anchors) == 6
    assert trace[0]["chosen_submethod"] == "stratified_rep_guided_k_anchor"
    assert trace[0]["score_span"] == 22
    assert all(a.selection_reason.startswith("profile_adaptive:stratified_rep_guided_k_anchor:") for a in anchors)


def test_phase1_decision_requires_representation_change():
    rows = [
        {"method": "static_k_anchor", "k": 3, "val_qwk": 0.2, "high_recall": 0.1, "SCI": 0.5, "range_coverage": 0.4},
        {
            "method": "representation_guided_k_anchor",
            "k": 3,
            "val_qwk": 0.25,
            "high_recall": 0.1,
            "SCI": 0.5,
            "range_coverage": 0.4,
            "representation_changed_anchor_choice": True,
        },
    ]
    assert phase1_decision(rows)["decision"] == "PASS"
    rows[1]["representation_changed_anchor_choice"] = False
    assert phase1_decision(rows)["decision"] == "INCONCLUSIVE"


def test_anchor_budget_config_loads_and_dry_run_lists_phase1_plan():
    path = Path("configs/anchor_budget_phase1_p1.yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert cfg["pace"]["final_pace_calibrated"] is False
    assert "representation_guided_k_anchor" in cfg["anchor_budget"]["methods"]
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_anchor_budget_experiment.py",
            "--config",
            str(path),
            "--fold",
            "0",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert ["no_anchor", None] in payload["plan"]
    assert ["representation_guided_k_anchor", 3] in payload["plan"]
    assert ["full_static_anchor", None] in payload["plan"]


def test_bapr_si_config_loads_and_dry_run_lists_plan():
    path = Path("configs/anchor_budget_bapr_si.yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert cfg["pace"]["final_pace_calibrated"] is False
    assert cfg["anchor_budget"]["methods"] == ["bapr_si_k_anchor"]
    assert cfg["bapr"]["parent_init_method"] == "stability_retrieval_k_anchor"
    assert cfg["bapr"]["influence"]["loo_attribution_enabled"] is True
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_anchor_budget_experiment.py",
            "--config",
            str(path),
            "--fold",
            "0",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert ["bapr_si_k_anchor", 9] in payload["plan"]


def test_sisa_config_loads_and_dry_run_lists_parent_only_plan():
    path = Path("configs/anchor_budget_sisa_p1.yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert cfg["pace"]["final_pace_calibrated"] is False
    assert "sisa_k_anchor" in cfg["anchor_budget"]["methods"]
    assert "bapr_si_k_anchor" not in cfg["anchor_budget"]["methods"]
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_anchor_budget_experiment.py",
            "--config",
            str(path),
            "--fold",
            "0",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert ["sisa_k_anchor", 9] in payload["plan"]
    assert ["retrieval_k_anchor", 9] in payload["plan"]
    assert ["full_static_anchor", None] in payload["plan"]


def test_coverage_first_sisa_config_loads_and_dry_run_lists_gate_plan():
    path = Path("configs/anchor_budget_coverage_first_sisa_p1.yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert cfg["pace"]["final_pace_calibrated"] is False
    assert "coverage_first_sisa_k_anchor" in cfg["anchor_budget"]["methods"]
    assert "bapr_si_k_anchor" not in cfg["anchor_budget"]["methods"]
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_anchor_budget_experiment.py",
            "--config",
            str(path),
            "--fold",
            "0",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert ["coverage_first_sisa_k_anchor", 9] in payload["plan"]
    assert ["static_k_anchor", 9] in payload["plan"]
    assert ["full_static_anchor", None] in payload["plan"]


def test_oag_configs_load_and_dry_run_lists_gate_plan():
    for path in [
        Path("configs/anchor_budget_oag_p1.yaml"),
        Path("configs/anchor_budget_oag_p2.yaml"),
        Path("configs/anchor_budget_oag_p7.yaml"),
    ]:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert cfg["pace"]["final_pace_calibrated"] is False
        assert "ordinal_anchor_graph_k_anchor" in cfg["anchor_budget"]["methods"]
        assert "bapr_si_k_anchor" not in cfg["anchor_budget"]["methods"]
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/run_anchor_budget_experiment.py",
                "--config",
                str(path),
                "--fold",
                "0",
                "--dry-run",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(proc.stdout)
        assert ["ordinal_anchor_graph_k_anchor", 9] in payload["plan"]
        assert ["full_static_anchor", None] in payload["plan"]


def test_scale_ladder_config_loads_and_dry_run_lists_budget_curve_plan():
    path = Path("configs/anchor_budget_scale_ladder_p1.yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert cfg["pace"]["final_pace_calibrated"] is False
    assert "scale_ladder_k_anchor" in cfg["anchor_budget"]["methods"]
    assert "coverage_first_sisa_k_anchor" not in cfg["anchor_budget"]["methods"]
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_anchor_budget_experiment.py",
            "--config",
            str(path),
            "--fold",
            "0",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert ["scale_ladder_k_anchor", 21] in payload["plan"]
    assert ["full_static_anchor", None] in payload["plan"]


def test_profile_adaptive_config_loads_and_dry_run_lists_dispatch_plan():
    path = Path("configs/anchor_budget_profile_adaptive_p7.yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert cfg["pace"]["final_pace_calibrated"] is False
    assert "profile_adaptive_k_anchor" in cfg["anchor_budget"]["methods"]
    assert cfg["anchor_budget"]["profile_adaptive"]["wide_strategy"] == "stratified_rep_guided_k_anchor"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_anchor_budget_experiment.py",
            "--config",
            str(path),
            "--fold",
            "0",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert ["profile_adaptive_k_anchor", 9] in payload["plan"]
    assert ["stratified_rep_guided_k_anchor", 9] in payload["plan"]
    assert ["full_static_anchor", None] in payload["plan"]


def test_task_grounded_profile_adaptive_configs_load():
    for path, method_k in [
        (Path("configs/anchor_budget_profile_adaptive_p2_task_grounded.yaml"), ["profile_adaptive_k_anchor", 21]),
        (Path("configs/anchor_budget_profile_adaptive_p7_task_grounded.yaml"), ["profile_adaptive_k_anchor", 9]),
    ]:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert cfg["pace"]["final_pace_calibrated"] is False
        assert "Student Task:" in cfg["induction"]["official_criteria"]
        assert "profile_adaptive_k_anchor" in cfg["anchor_budget"]["methods"]
        if "p2" in path.name:
            assert cfg["anchor_budget"]["profile_adaptive"]["narrow_strategy"] == "retrieval_k_anchor"
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/run_anchor_budget_experiment.py",
                "--config",
                str(path),
                "--fold",
                "0",
                "--dry-run",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(proc.stdout)
        assert method_k in payload["plan"]


def test_scale_map_profile_adaptive_configs_load():
    for path, method_k in [
        (Path("configs/anchor_budget_profile_adaptive_p2_scale_map.yaml"), ["profile_adaptive_k_anchor", 21]),
        (Path("configs/anchor_budget_profile_adaptive_p7_scale_map.yaml"), ["profile_adaptive_k_anchor", 9]),
    ]:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert cfg["pace"]["final_pace_calibrated"] is False
        assert "Scale-map" in cfg["induction"]["official_criteria"] or "Use the 1-6 ordinal scale" in cfg["induction"]["official_criteria"]
        if "p2" in path.name:
            assert cfg["anchor_budget"]["profile_adaptive"]["narrow_strategy"] == "retrieval_k_anchor"
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/run_anchor_budget_experiment.py",
                "--config",
                str(path),
                "--fold",
                "0",
                "--dry-run",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(proc.stdout)
        assert method_k in payload["plan"]


def test_sapl_trait_map_protocol_preserves_resolved_trait_mapping():
    cfg = yaml.safe_load(Path("configs/anchor_budget_sapl_p7.yaml").read_text(encoding="utf-8"))
    profile = {
        "score_min": 2,
        "score_max": 24,
        "score_span": 22,
        "supported_scores": list(range(2, 25)),
        "supported_score_count": 23,
        "rubric_structure": "trait_sum",
        "task_type": "narrative",
        "essay_set": 7,
    }
    instruction = runner.compose_instruction_protocol(cfg, "trait_map", profile)
    assert "Trait-to-Final Mapping" in instruction
    assert "resolved-score scale" in instruction
    assert "do not add subcriterion points" not in instruction.lower()


def test_sapl_config_instruction_mode_preserves_existing_config_prompt():
    cfg = yaml.safe_load(Path("configs/anchor_budget_sapl_p2.yaml").read_text(encoding="utf-8"))
    profile = runner.protocol_profile_from_config(cfg, _toy_items())
    assert runner.compose_instruction_protocol(cfg, "config", profile) == runner.instruction_from_config(cfg)


def test_scoring_prompt_uses_dynamic_aggregation_contract():
    from pace.llm_backend import build_scoring_prompt

    holistic_prompt = build_scoring_prompt(
        instruction="Evaluate holistically based on content and organization.",
        static_exemplars=[],
        essay_text="sample essay",
        score_min=1,
        score_max=6,
    )
    assert "Treat subcriteria as qualitative evidence" in holistic_prompt
    assert "trait-sum or resolved-score scale" not in holistic_prompt

    trait_prompt = build_scoring_prompt(
        instruction="Trait-to-Final Mapping: resolved-score scale with Ideas are doubled.",
        static_exemplars=[],
        essay_text="sample essay",
        score_min=2,
        score_max=24,
    )
    assert "trait-sum or resolved-score scale" in trait_prompt
    assert "do not add subcriterion points" not in trait_prompt.lower()


def test_sapl_candidate_specs_are_profile_based_not_prompt_id_based():
    cfg = {"sapl": {"wide_span_threshold": 12, "narrow_span_threshold": 6}}
    profile = {
        "score_min": 2,
        "score_max": 24,
        "score_span": 22,
        "supported_scores": list(range(2, 25)),
        "supported_score_count": 23,
        "rubric_structure": "trait_sum",
        "task_type": "narrative",
        "essay_set": 999,
    }
    specs = runner.sapl_candidate_specs(cfg, profile, 9)
    assert any(spec["instruction_mode"] == "trait_map" for spec in specs)
    assert any(spec["anchor_method"] == "stratified_rep_guided_k_anchor" for spec in specs)
    assert all("999" not in spec["candidate_id"] for spec in specs)


def test_sapl_fake_scoring_smoke_writes_protocol_audit_outputs(tmp_path):
    items = _toy_items()
    train, val, test = items[:20], items[20:28], items[28:33]
    cfg = {
        "data": {"score_min": 2, "score_max": 12, "essay_set": 1},
        "induction": {"official_criteria": "Evaluate holistically."},
        "instruction_protocol": {
            "task_type": "persuasive",
            "rubric_structure": "holistic",
            "score_scale_map": "2-4 weak; 5-7 mixed; 8-12 strong.",
        },
        "sapl": {
            "val_diag_ratio": 0.5,
            "selection_bootstrap": 2,
            "protocol_candidates": [
                {"candidate_id": "base_retrieval", "instruction_mode": "base", "anchor_method": "retrieval_k_anchor", "k": 5},
                {"candidate_id": "scale_ladder", "instruction_mode": "scale_map", "anchor_method": "scale_ladder_k_anchor", "k": 5},
            ],
        },
        "bapr": {"val_diag_ratio": 0.5},
    }
    summary = runner.run_one(
        method="sapl_k_anchor",
        k=5,
        config=cfg,
        fold=0,
        seed=42,
        train=train,
        val=val,
        test=test,
        instruction="unused",
        backend=None,
        root_out=tmp_path,
        split_hashes=runner.split_hash_summary(train, val, test),
    )
    run_dir = Path(summary["exp_dir"])
    for name in [
        "sapl_val_split.json",
        "sapl_protocol_candidates.jsonl",
        "sapl_selection.csv",
        "sapl_selected_protocol.json",
        "anchor_bank.json",
        "predictions.csv",
        "score_boundary_metrics.json",
    ]:
        assert (run_dir / name).exists()
    selected = json.loads((run_dir / "sapl_selected_protocol.json").read_text(encoding="utf-8"))
    assert selected["selection_note"].startswith("Selected only by V_sel")
    assert set(selected["split_hashes"]).issuperset({"train_ids_hash", "val_ids_hash", "test_ids_hash"})


def test_score_boundary_metrics_qwk_is_finite_for_single_label_toy_case():
    metrics = score_boundary_metrics([4, 4, 4], [4, 4, 4], 2, 12)
    assert metrics["qwk"] == 0.0


def test_sapl_selection_objective_prefers_mae_stable_candidate_under_qwk_tie():
    cfg = {
        "sapl": {
            "selection_objective": {
                "qwk_weight": 1.0,
                "mae_weight": 0.60,
                "range_weight": 0.04,
                "high_recall_weight": 0.03,
                "sci_weight": 0.04,
                "tv_weight": 0.03,
                "token_weight": 0.02,
                "bootstrap_std_weight": 0.15,
            }
        }
    }
    stable = {
        "qwk": 0.449,
        "mae": 0.58,
        "high_recall": 0.76,
        "range_coverage": 0.50,
        "score_compression_index": 0.98,
        "score_tv": 0.35,
    }
    expansive = {
        "qwk": 0.455,
        "mae": 0.69,
        "high_recall": 0.80,
        "range_coverage": 0.67,
        "score_compression_index": 1.10,
        "score_tv": 0.35,
    }
    stable_obj = runner.sapl_selection_objective(stable, token_cost=11000, score_min=1, score_max=6, config=cfg, stability={"qwk_std": 0.067})
    expansive_obj = runner.sapl_selection_objective(expansive, token_cost=11000, score_min=1, score_max=6, config=cfg, stability={"qwk_std": 0.112})
    assert stable_obj > expansive_obj


def test_sapl_configs_load_and_dry_run_lists_protocol_learning_plan():
    for path, method_k in [
        (Path("configs/anchor_budget_sapl_p1.yaml"), ["sapl_k_anchor", 21]),
        (Path("configs/anchor_budget_sapl_p2.yaml"), ["sapl_k_anchor", 21]),
        (Path("configs/anchor_budget_sapl_p7.yaml"), ["sapl_k_anchor", 9]),
    ]:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert cfg["pace"]["final_pace_calibrated"] is False
        assert "sapl_k_anchor" in cfg["anchor_budget"]["methods"]
        assert cfg["sapl"]["protocol_candidates"]
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/run_anchor_budget_experiment.py",
                "--config",
                str(path),
                "--fold",
                "0",
                "--dry-run",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(proc.stdout)
        assert method_k in payload["plan"]


def test_phase2_dry_run_uses_only_k9_and_expected_prompts():
    proc = subprocess.run(
        [sys.executable, "scripts/run_anchor_budget_phase2.py", "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    prompts = {item["prompt"] for item in payload["plan"]}
    assert prompts == {1, 2, 7, 8}
    for item in payload["plan"]:
        cmd = item["command"]
        assert "--ks" in cmd
        assert cmd[cmd.index("--ks") + 1] == "9"
        assert "full_static_anchor" in cmd
        assert "stratified_k_anchor" not in cmd


def test_fixed_split_manifest_overrides_debug_seed(tmp_path):
    data_path = tmp_path / "toy.tsv"
    rows = ["essay_id\tessay_set\tessay\tdomain1_score"]
    for i in range(1, 13):
        rows.append(f"{i}\t1\tEssay {i}\t{2 + (i % 3)}")
    data_path.write_text("\n".join(rows), encoding="latin-1")
    manifest = {
        "prompt_id": 1,
        "essay_set": 1,
        "train_ids": [1, 2, 3, 4],
        "val_ids": [5, 6],
        "test_ids": [7, 8],
        "anchor_pool_ids": [1, 2, 3, 4],
        "score_range": [2, 4],
    }
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    cfg = {
        "data": {
            "asap_path": str(data_path),
            "essay_set": 1,
            "score_min": 2,
            "score_max": 4,
        },
        "debug": {
            "enabled": True,
            "stratified": False,
            "seed": 999,
            "n_train": 4,
            "n_val": 2,
            "n_test": 2,
        },
    }
    train, val, test = load_asap_split(cfg, 0, split_manifest=manifest_path)
    assert [x["essay_id"] for x in train] == manifest["train_ids"]
    assert [x["essay_id"] for x in val] == manifest["val_ids"]
    assert [x["essay_id"] for x in test] == manifest["test_ids"]
    cfg["debug"]["seed"] = 12345
    train2, val2, test2 = load_asap_split(cfg, 0, split_manifest=manifest_path)
    assert [x["essay_id"] for x in train2] == manifest["train_ids"]
    assert [x["essay_id"] for x in val2] == manifest["val_ids"]
    assert [x["essay_id"] for x in test2] == manifest["test_ids"]
    assert not (set(manifest["anchor_pool_ids"]) & set(manifest["test_ids"]))
