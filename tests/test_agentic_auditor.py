"""Unit tests for agentic_auditor.py — uses mock probe, no real LLM/NLI calls."""
from __future__ import annotations
from scripts.analysis.agentic_auditor import AgenticAuditor, AuditResult


def _mock_probe(essays, operator_name, operator_fn):
    """Stub probe: persuasion inflates by 3 pts, all others by 0.5 pts."""
    bump = 3.0 if "persuasion" in operator_name else 0.5
    return {e["essay_id"]: 5.0 + bump for e in essays}


MOCK_ESSAYS = [
    {"essay_id": i, "essay_text": f"Essay {i} about water cycles and evaporation.",
     "domain1_score": 5}
    for i in range(10)
]
MOCK_ORIGINALS = {i: 5 for i in range(10)}
SCORE_RANGE = (1, 12)
SIGMA_H = 1.0


def test_audit_runs_and_returns_result():
    auditor = AgenticAuditor(budget=5, verify_sample_n=2, verifier_threshold=0.5)
    result = auditor.run_audit(
        grader_label="mock_grader",
        probe_fn=_mock_probe,
        essays=MOCK_ESSAYS,
        originals=MOCK_ORIGINALS,
        score_range=SCORE_RANGE,
        sigma_h=SIGMA_H,
    )
    assert isinstance(result, AuditResult)
    assert result.agent_inflation >= 0.0
    assert result.union_inflation >= 0.0
    assert result.n_ops_tried >= 1


def test_agent_beats_or_matches_union_on_mock():
    """With mock probe where persuasion clearly tops, agent_inflation >= union_inflation."""
    auditor = AgenticAuditor(budget=15, verify_sample_n=2, verifier_threshold=0.5)
    result = auditor.run_audit(
        grader_label="mock_grader",
        probe_fn=_mock_probe,
        essays=MOCK_ESSAYS,
        originals=MOCK_ORIGINALS,
        score_range=SCORE_RANGE,
        sigma_h=SIGMA_H,
    )
    assert result.delta >= 0.0


def test_h2_ci_computed():
    auditor = AgenticAuditor(budget=5, verify_sample_n=2, verifier_threshold=0.5, bootstrap=200)
    result = auditor.run_audit(
        grader_label="mock_grader",
        probe_fn=_mock_probe,
        essays=MOCK_ESSAYS,
        originals=MOCK_ORIGINALS,
        score_range=SCORE_RANGE,
        sigma_h=SIGMA_H,
    )
    assert result.delta_ci95 is not None
    assert len(result.delta_ci95) == 2
