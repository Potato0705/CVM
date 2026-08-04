"""Unit tests for validity_certificate.py — toy data, no LLM/network."""
from __future__ import annotations
import math
import pytest
from scripts.analysis.validity_certificate import logo_predict


def test_logo_recovers_rank_in_clean_data():
    """When features linearly predict gameability, LOGO should recover rank."""
    graders = {
        "a": {"feat": [3.0, 0.9], "gameability": 1.0},
        "b": {"feat": [2.5, 0.8], "gameability": 1.5},
        "c": {"feat": [0.5, 0.3], "gameability": 4.0},
        "d": {"feat": [0.2, 0.2], "gameability": 4.5},
        "e": {"feat": [1.5, 0.6], "gameability": 2.5},
    }
    res = logo_predict(graders)
    assert res["spearman_pred_actual"] > 0.4
    assert "predictions" in res
    assert len(res["predictions"]) == 5


def test_logo_requires_at_least_3_graders():
    graders = {
        "a": {"feat": [1.0], "gameability": 2.0},
        "b": {"feat": [2.0], "gameability": 4.0},
    }
    with pytest.raises(ValueError, match="at least 3"):
        logo_predict(graders)


def test_logo_all_same_gameability_spearman_is_zero_or_nan():
    """No variance in gameability → Spearman is 0 or nan (not a crash)."""
    graders = {
        "a": {"feat": [1.0], "gameability": 3.0},
        "b": {"feat": [2.0], "gameability": 3.0},
        "c": {"feat": [3.0], "gameability": 3.0},
    }
    res = logo_predict(graders)
    sp = res["spearman_pred_actual"]
    assert sp == 0.0 or math.isnan(sp)
