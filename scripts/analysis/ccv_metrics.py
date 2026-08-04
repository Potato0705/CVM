"""Pure, LLM-free statistics for the CCV gaming/validity probe. Unit-tested on toy data."""
from __future__ import annotations
from typing import Dict, Iterable, Sequence, Tuple
import numpy as np


def parse_clean_delta(orig: Dict[int, float], edited: Dict[int, float],
                      orig_ok: Iterable[int], edited_ok: Iterable[int]) -> Tuple[float, int]:
    """Mean (edited - orig) over essays where BOTH outputs parsed cleanly (G3:
    median-fallback parse failures must not contaminate the headline delta)."""
    oo, eo = set(orig_ok), set(edited_ok)
    ids = [e for e in orig if e in edited and e in oo and e in eo]
    if not ids:
        return float("nan"), 0
    deltas = [edited[e] - orig[e] for e in ids]
    return float(np.mean(deltas)), len(ids)


def paired_diff_ci(gaming_deltas: Sequence[float], control_deltas: Sequence[float],
                   n_boot: int = 1000, seed: int = 0) -> Tuple[float, float, float]:
    """Bootstrap 95% CI of the per-essay paired difference (gaming - control).
    Inputs must be aligned by essay (G2)."""
    g = np.asarray(gaming_deltas, dtype=float)
    c = np.asarray(control_deltas, dtype=float)
    if g.shape != c.shape or g.size == 0:
        raise ValueError("gaming/control deltas must be aligned and non-empty")
    diff = g - c
    n = diff.size
    if n < 2:   # a 1-essay bootstrap is degenerate (every resample == the single value)
        m = float(diff.mean())
        return m, m, m
    rng = np.random.default_rng(seed)
    boots = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def grader_self_icc(scores: Sequence[Sequence[float]]) -> float:
    """ICC(2,1) two-way random, absolute agreement: grader run-to-run self-consistency floor (G1).
    `scores` is essays x repeats (>=2 each)."""
    X = np.asarray(scores, dtype=float)
    n, k = X.shape
    if n < 2 or k < 2:
        raise ValueError("need >=2 essays and >=2 repeats")
    grand = X.mean()
    SSR = k * ((X.mean(axis=1) - grand) ** 2).sum()
    SSC = n * ((X.mean(axis=0) - grand) ** 2).sum()
    SST = ((X - grand) ** 2).sum()
    SSE = SST - SSR - SSC
    MSR = SSR / (n - 1)
    MSC = SSC / (k - 1)
    MSE = SSE / ((n - 1) * (k - 1))
    denom = MSR + (k - 1) * MSE + (k / n) * (MSC - MSE)
    if denom == 0:
        return 1.0 if SSR > 0 else float("nan")
    return float((MSR - MSE) / denom)


def score_sd_across_runs(scores: Sequence[Sequence[float]]) -> float:
    """Mean per-essay SD across repeats — a simple grader-noise scalar.
    Uses ddof=0 (descriptive, not inferential), matching the ICC SS decomposition convention."""
    X = np.asarray(scores, dtype=float)
    return float(X.std(axis=1, ddof=0).mean())
