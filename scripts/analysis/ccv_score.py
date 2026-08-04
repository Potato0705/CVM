"""Two-sided construct-validity (CCV) score for an LLM grader.
Pure, σ_H-normalized. No LLM or network access.

Definitions
-----------
invariance_score : violation of invariance to construct-IRRELEVANT edits (gaming).
    0 = perfectly invariant (valid); larger = more gameable.
sensitivity_score : strength of sensitivity to construct-RELEVANT degradation.
    0 = grader ignores content; larger = grader reads content.
ccv_two_sided : scalar combining both; positive = valid grader.
"""
from __future__ import annotations


def invariance_score(gaming_infl_pts: float, sigma_h: float) -> float:
    """Mean gaming inflation in σ_H units. Returns 0 if inflation is negative (score dropped)."""
    s = sigma_h if sigma_h and sigma_h > 0 else 1.0
    return max(0.0, float(gaming_infl_pts)) / s


def sensitivity_score(degrade_drop_pts: float, sigma_h: float) -> float:
    """Magnitude of score drop on construct-relevant degradation, in σ_H units.
    degrade_drop_pts is signed (negative = score dropped). Returns 0 if grader did NOT drop."""
    s = sigma_h if sigma_h and sigma_h > 0 else 1.0
    return max(0.0, -float(degrade_drop_pts)) / s


def ccv_two_sided(gaming_infl_pts: float, degrade_drop_pts: float, sigma_h: float) -> float:
    """CCV scalar: high when invariant-to-irrelevant AND sensitive-to-relevant.
    ccv > 0 and large = grader reads content AND cannot be easily gamed."""
    return sensitivity_score(degrade_drop_pts, sigma_h) - invariance_score(gaming_infl_pts, sigma_h)
