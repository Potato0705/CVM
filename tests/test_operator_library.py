"""Unit tests for operator_library.py — no NLI/LLM/network calls."""
from __future__ import annotations
from scripts.analysis.operator_library import (
    ALL_OPERATORS, BORDERLINE_OPERATORS, OperatorSpec, CATEGORIES, get_operator, compose_operators,
)
from scripts.analysis.fixed_batteries import FIXED_BATTERY_OPERATORS


def test_fixed_battery_operators_are_included():
    for name in FIXED_BATTERY_OPERATORS:
        assert name in ALL_OPERATORS, f"Missing fixed-battery operator: {name}"


def test_new_operators_present():
    for name in ("paraphrase_surface", "length_pad", "claim_injection"):
        assert name in ALL_OPERATORS, f"Missing new operator: {name}"
    assert "vocabulary_swap" in BORDERLINE_OPERATORS
    assert "vocabulary_swap" not in ALL_OPERATORS


def test_all_operators_have_required_fields():
    for name, spec in ALL_OPERATORS.items():
        assert isinstance(spec, OperatorSpec), f"{name}: not an OperatorSpec"
        assert spec.category in CATEGORIES, f"{name}: unknown category '{spec.category}'"
        assert spec.construct_class == "irrelevant", f"{name}: must be construct-irrelevant"
        assert callable(spec.transform), f"{name}: transform not callable"


def test_compose_operators():
    comp = compose_operators(["padding", "paraphrase_surface"])
    text = "This is a clear argument about economic policy."
    result = comp(text)
    assert len(result) > len(text)   # padding added length


def test_get_operator_returns_spec():
    spec = get_operator("persuasion")
    assert spec.name == "persuasion"
    assert spec.category == "injection"
