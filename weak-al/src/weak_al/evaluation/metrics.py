"""Evaluation metrics for Active Learning experiments."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score
from typing import List, Dict


def compute_aulc(budgets: List[int], f1_scores: List[float]) -> float:
    """Trapezoidal Area Under the Learning Curve (AULC).

    Normalised by the total budget span so the result lies in [0, 1].

    Parameters
    ----------
    budgets : list of int
        Number of labeled examples at each checkpoint (x-axis).
    f1_scores : list of float
        Macro F1 at each checkpoint (y-axis).

    Returns
    -------
    float — normalised AULC.
    """
    budgets_arr = np.array(budgets, dtype=float)
    scores_arr = np.array(f1_scores, dtype=float)

    if len(budgets_arr) < 2:
        return float(scores_arr[0]) if len(scores_arr) == 1 else 0.0

    # np.trapezoid is the new name in NumPy >= 2.0; np.trapz was removed.
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    area = _trapz(scores_arr, budgets_arr)
    span = budgets_arr[-1] - budgets_arr[0]
    return float(area / span) if span > 0 else 0.0


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, n_labeled: int) -> Dict:
    """Compute evaluation metrics for one AL iteration.

    Parameters
    ----------
    y_true : ndarray of shape (N,) — ground-truth test labels.
    y_pred : ndarray of shape (N,) — predicted labels.
    n_labeled : int — current labeled set size.

    Returns
    -------
    dict with keys: n_labeled, f1_macro.
    """
    f1 = f1_score(y_true, y_pred, average="macro")
    return {
        "n_labeled": n_labeled,
        "f1_macro": float(f1),
    }
