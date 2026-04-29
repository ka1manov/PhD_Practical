"""Uncertainty-based AL strategies: Least Confidence, Margin Sampling, Entropy Sampling, and Random."""

from __future__ import annotations

import numpy as np
from .base import BaseStrategy
from ..models.mlp import predict_proba


class RandomSampling(BaseStrategy):
    """Uniform random sampling baseline."""

    def query(self, X_pool: np.ndarray, labeled_mask: np.ndarray, model, **kwargs) -> np.ndarray:
        unlabeled = self._unlabeled_indices(labeled_mask)
        rng = np.random.default_rng(self.seed + int(labeled_mask.sum()))
        chosen = rng.choice(unlabeled, size=min(self.batch_size, len(unlabeled)), replace=False)
        return chosen


class LeastConfidence(BaseStrategy):
    """Least Confidence: query examples where max predicted probability is lowest.

    Score_i = 1 - max_c p(c | x_i).
    """

    def query(self, X_pool: np.ndarray, labeled_mask: np.ndarray, model, **kwargs) -> np.ndarray:
        unlabeled = self._unlabeled_indices(labeled_mask)
        probs = predict_proba(model, X_pool[unlabeled])  # (M, C)
        scores = 1.0 - probs.max(axis=1)  # (M,)
        top_k = np.argsort(scores)[::-1][: self.batch_size]
        return unlabeled[top_k]


class MarginSampling(BaseStrategy):
    """Margin Sampling: query examples where the margin between top-2 classes is smallest.

    Score_i = 1 - (p_1 - p_2)  where p_1 >= p_2 are the top two probabilities.
    """

    def query(self, X_pool: np.ndarray, labeled_mask: np.ndarray, model, **kwargs) -> np.ndarray:
        unlabeled = self._unlabeled_indices(labeled_mask)
        probs = predict_proba(model, X_pool[unlabeled])  # (M, C)
        sorted_probs = np.sort(probs, axis=1)[:, ::-1]  # descending
        margin = sorted_probs[:, 0] - sorted_probs[:, 1]
        scores = 1.0 - margin  # higher = smaller margin = more uncertain
        top_k = np.argsort(scores)[::-1][: self.batch_size]
        return unlabeled[top_k]


class EntropySampling(BaseStrategy):
    """Entropy Sampling: query examples with highest predictive entropy.

    Score_i = -sum_c p(c|x_i) * log(p(c|x_i) + eps).
    """

    def query(self, X_pool: np.ndarray, labeled_mask: np.ndarray, model, **kwargs) -> np.ndarray:
        unlabeled = self._unlabeled_indices(labeled_mask)
        probs = predict_proba(model, X_pool[unlabeled])  # (M, C)
        eps = 1e-12
        entropy = -np.sum(probs * np.log(probs + eps), axis=1)  # (M,)
        top_k = np.argsort(entropy)[::-1][: self.batch_size]
        return unlabeled[top_k]
