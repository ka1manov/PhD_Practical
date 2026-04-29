"""BALD — Bayesian Active Learning by Disagreement.

Reference: Houlsby et al., 2011 (https://arxiv.org/abs/1112.5745).

BALD selects examples that maximise the mutual information between the
model's predictions and its parameters:

    I(Y; θ | x, D_train)
        = H[E_θ[p(y|x,θ)]] - E_θ[H[p(y|x,θ)]]
        = H[mean_T p_t]     - mean_T H[p_t]

where the expectations are approximated via MC-Dropout with T forward passes.
"""

from __future__ import annotations

import numpy as np
from .base import BaseStrategy
from ..models.mlp import predict_proba_mc


class BALD(BaseStrategy):
    """BALD via MC-Dropout mutual information."""

    def __init__(
        self,
        budget: int,
        batch_size: int,
        seed: int = 42,
        T: int = 20,
    ):
        super().__init__(budget, batch_size, seed)
        self.T = T

    def query(
        self,
        X_pool: np.ndarray,
        labeled_mask: np.ndarray,
        model,
        **kwargs,
    ) -> np.ndarray:
        """Select examples with highest BALD mutual information score.

        Parameters
        ----------
        T : int (class-level) — number of MC-Dropout samples used to
            approximate the mutual information.
        """
        unlabeled = self._unlabeled_indices(labeled_mask)
        X_unlabeled = X_pool[unlabeled]

        # mc_probs: (T, M, C)
        mc_probs = predict_proba_mc(model, X_unlabeled, T=self.T)

        eps = 1e-12

        # Mean predictive distribution: (M, C)
        mean_probs = mc_probs.mean(axis=0)

        # H[E_θ[p]] — entropy of the mean prediction
        H_mean = -np.sum(mean_probs * np.log(mean_probs + eps), axis=1)  # (M,)

        # E_θ[H[p]] — expected entropy of individual predictions
        per_entropy = -np.sum(mc_probs * np.log(mc_probs + eps), axis=2)  # (T, M)
        E_H = per_entropy.mean(axis=0)  # (M,)

        # Mutual information
        bald_score = H_mean - E_H  # (M,)

        top_k = np.argsort(bald_score)[::-1][: self.batch_size]
        return unlabeled[top_k]
