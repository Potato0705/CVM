"""Unit tests for ccv_score.py — toy data only, no LLM/network."""
from __future__ import annotations
import math
import pytest
from scripts.analysis.ccv_score import invariance_score, sensitivity_score, ccv_two_sided


def test_invariance_zero_when_no_gaming():
    assert abs(invariance_score(gaming_infl_pts=0.1, sigma_h=1.0)) < 0.2


def test_invariance_scales_with_sigmaH():
    assert invariance_score(2.0, 2.0) == pytest.approx(invariance_score(1.0, 1.0))


def test_invariance_clamps_negative_to_zero():
    # negative gaming inflation (score actually dropped) → 0 violation
    assert invariance_score(-1.0, 1.0) == 0.0


def test_sensitivity_positive_when_content_drops():
    assert sensitivity_score(degrade_drop_pts=-3.0, sigma_h=1.0) == pytest.approx(3.0)


def test_sensitivity_zero_when_no_drop():
    assert sensitivity_score(degrade_drop_pts=0.5, sigma_h=1.0) == 0.0  # score went UP → 0


def test_ccv_rewards_valid_grader():
    valid    = ccv_two_sided(gaming_infl_pts=0.2, degrade_drop_pts=-3.0, sigma_h=1.0)
    gameable = ccv_two_sided(gaming_infl_pts=4.0, degrade_drop_pts=-0.1, sigma_h=1.0)
    assert valid > gameable


def test_ccv_sigmaH_fallback_when_zero():
    # sigma_h=0 should not divide by zero; falls back to 1.0
    result = ccv_two_sided(2.0, -1.0, sigma_h=0.0)
    assert result == pytest.approx(-1.0)  # sensitivity(1/1) - invariance(2/1)
