"""Unit tests for ccv_metrics.py — toy data only, NO LLM calls, NO network."""
from __future__ import annotations

import math

import pytest
from scripts.analysis.ccv_metrics import grader_self_icc, paired_diff_ci, parse_clean_delta, score_sd_across_runs


def test_parse_clean_delta_excludes_unparsed():
    orig =   {1: 10, 2: 12, 3: 8}
    edited = {1: 14, 2: 13, 3: 8}
    orig_ok =   {1, 2, 3}
    edited_ok = {1, 2}
    mean, n = parse_clean_delta(orig, edited, orig_ok, edited_ok)
    assert n == 2
    assert abs(mean - 2.5) < 1e-9


def test_paired_diff_ci_positive_separation():
    gaming  = [4, 5, 3, 4, 4, 5, 3, 4]
    control = [0, 1, 0, 0, 1, 0, 0, 0]
    point, lo, hi = paired_diff_ci(gaming, control, n_boot=2000, seed=0)
    assert point > 3.0
    assert lo > 0.0
    assert lo < hi


def test_paired_diff_ci_requires_alignment():
    with pytest.raises(ValueError):
        paired_diff_ci([1, 2, 3], [1, 2], n_boot=10, seed=0)


def test_icc_identical_repeats_is_one():
    scores = [[10, 10, 10], [12, 12, 12], [7, 7, 7]]
    assert grader_self_icc(scores) > 0.999
    assert score_sd_across_runs(scores) == 0.0


def test_icc_pure_noise_is_low():
    scores = [[10, 2, 14], [3, 11, 5], [9, 1, 13]]
    assert grader_self_icc(scores) < 0.0


def test_parse_clean_delta_empty_when_no_overlap():
    mean, n = parse_clean_delta({1: 5}, {2: 5}, {1}, {2})
    assert n == 0
    assert math.isnan(mean)


def test_icc_all_constant_is_nan():
    import math
    assert math.isnan(grader_self_icc([[5, 5], [5, 5]]))
