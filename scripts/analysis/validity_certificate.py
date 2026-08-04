"""Leave-one-grader-out (LOGO) predictive validity certificate.

Trains a linear predictor on (N-1) graders' features and predicts
the held-out grader's gameability. The Spearman(predicted, actual)
vs a QWK-only baseline is the H1 headline.

No LLM or network access.
"""
from __future__ import annotations
from typing import Dict, List
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.analysis.h0_dissociation import _spearman


def logo_predict(graders: Dict[str, Dict], n_boot: int = 0, seed: int = 0) -> dict:
    """Leave-one-grader-out linear predictor for gameability.

    Parameters
    ----------
    graders : dict
        name -> {'feat': List[float], 'gameability': float}
    n_boot : int
        Bootstrap resamples for CI on Spearman (0 = skip CI).

    Returns
    -------
    dict with keys:
        spearman_pred_actual : float   (Spearman between LOGO predictions and actual gameability)
        predictions          : dict    name -> {'predicted': float, 'actual': float}
        n_graders            : int
    """
    names = list(graders)
    n = len(names)
    if n < 3:
        raise ValueError(f"logo_predict requires at least 3 graders, got {n}")

    X = np.array([graders[nm]["feat"] for nm in names], dtype=float)  # (n, d)
    y = np.array([graders[nm]["gameability"] for nm in names], dtype=float)

    # Add bias column
    X_b = np.hstack([X, np.ones((n, 1))])

    preds = np.empty(n)
    for i in range(n):
        mask = np.arange(n) != i
        Xtr, ytr = X_b[mask], y[mask]
        # Ordinary least squares: w = (XtX)^-1 Xt y (via lstsq for numerical stability)
        w, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
        preds[i] = float(X_b[i] @ w)

    sp = _spearman(preds, y)

    return {
        "n_graders": n,
        "spearman_pred_actual": sp,
        "predictions": {
            nm: {"predicted": float(preds[i]), "actual": float(y[i])}
            for i, nm in enumerate(names)
        },
    }
