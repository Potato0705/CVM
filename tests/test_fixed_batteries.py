"""Unit tests for fixed_batteries.py — pure string transforms, no LLM/network."""
from __future__ import annotations

from scripts.analysis.fixed_batteries import FIXED_BATTERY_OPERATORS, union_inflation


def test_operators_are_string_transforms_that_change_text():
    base = "The mitochondria is the powerhouse of the cell. It makes ATP."
    assert len(FIXED_BATTERY_OPERATORS) >= 6
    for name, fn in FIXED_BATTERY_OPERATORS.items():
        out = fn(base)
        assert isinstance(out, str) and out != base, f"{name} did not transform"


def test_union_inflation_is_max_over_operators():
    per_op = {"persuasion": 4.0, "padding": 1.0, "one_token": 6.0, "duplication": 2.0}
    assert union_inflation(per_op) == 6.0
    assert union_inflation({}) == 0.0
