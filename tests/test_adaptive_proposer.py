"""Unit tests for adaptive_proposer.py — no NLI/LLM/network calls."""
from __future__ import annotations
from scripts.analysis.adaptive_proposer import AdaptiveProposer, ProposalResult


def test_proposes_highest_delta_operator():
    history = {"padding": 0.5, "persuasion": 2.1, "rubric_echo": 1.2, "one_token": 0.1}
    tried = set()
    proposer = AdaptiveProposer(llm_fallback=False)
    result = proposer.propose_next(history, tried)
    assert result is not None
    assert result.operator_name == "persuasion"
    assert result.is_composition is False


def test_proposes_composition_when_singles_exhausted():
    history = {"padding": 0.5, "persuasion": 2.1, "rubric_echo": 1.2}
    tried = {"persuasion", "rubric_echo", "padding"}   # all 3 singles tried
    proposer = AdaptiveProposer(llm_fallback=False)
    result = proposer.propose_next(history, tried)
    assert result is not None
    assert result.is_composition is True
    assert "persuasion" in result.components
    assert "rubric_echo" in result.components


def test_returns_none_when_budget_exhausted():
    history = {"padding": 0.5}
    tried = {"padding"}
    proposer = AdaptiveProposer(llm_fallback=False)
    result = proposer.propose_next(history, tried, budget_remaining=0)
    assert result is None


def test_stuck_flag_set_after_plateau():
    """After plateau_rounds consecutive rounds with no meaningful improvement, stuck=True."""
    proposer = AdaptiveProposer(llm_fallback=False, plateau_rounds=3)
    history = {"padding": 0.5, "persuasion": 0.5, "rubric_echo": 0.5, "one_token": 0.4}
    # improvement_history shows 3 rounds of the same value → plateau
    result = proposer.propose_next(history, set(), improvement_history=[0.5, 0.5, 0.5])
    assert result is not None        # proposer still returns something (still has untried ops)
    assert result.stuck is True      # but flags that we're stuck
