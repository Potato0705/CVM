"""Unit tests for h0_dissociation.py — toy data, no file/LLM/network IO."""
from __future__ import annotations

import json

import pytest

from scripts.analysis.h0_dissociation import _load, _spearman, dissociation_stats


def test_dissociation_zero_correlation_and_matched_pair():
    graders = {
        "g_lowqwk_gamed":   {"qwk": 0.15, "gaming_pct": 35.0},
        "g_midqwk_robust":  {"qwk": 0.40, "gaming_pct": 5.0},
        "g_highqwk_gamed":  {"qwk": 0.64, "gaming_pct": 27.0},
        "g_highqwk_robust": {"qwk": 0.63, "gaming_pct": 1.0},
    }
    s = dissociation_stats(graders, qwk_eps=0.05, gap_pct=10.0)
    assert abs(s["spearman_qwk_gaming"]) <= 0.5
    assert s["matched_pairs"]
    a, b = s["matched_pairs"][0]["pair"]
    assert {"g_highqwk_gamed", "g_highqwk_robust"} == {a, b}


def test_spearman_handles_ties():
    # two tied x-values -> average ranks; compare to a hand value
    r = _spearman([1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0])
    assert -1.0 <= r <= 1.0 and abs(r - 0.9486832980505138) < 1e-6


def test_load_raises_on_multi_prompt(tmp_path):
    for p in (1, 8):
        (tmp_path / f"ccv_gaming_p{p}_g.json").write_text(json.dumps(
            {"prompt": p, "grader_label": "g", "orig_qwk": 0.5,
             "results": [{"edit": "persuasion_injection", "infl_pct_of_range": 20.0}]}))
    with pytest.raises(ValueError):
        _load(str(tmp_path / "ccv_gaming_*.json"), "persuasion_injection")
    # with --prompt filter it loads exactly one
    got = _load(str(tmp_path / "ccv_gaming_*.json"), "persuasion_injection", prompt_filter=1)
    assert set(got) == {"g"} and got["g"]["qwk"] == 0.5
