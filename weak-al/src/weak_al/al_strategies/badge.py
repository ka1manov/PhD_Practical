"""BADGE — Batch Active learning by Diverse Gradient Embeddings.

Reference: Ash et al., 2020 (https://arxiv.org/abs/1906.03671).

For each unlabeled example the "hallucinated" gradient of the cross-entropy loss
w.r.t. the last linear layer weights is computed using the argmax pseudo-label:

    g(x) = (p_hat - e_{y_hat}) ⊗ h

where h is the 128-dim penultimate activation, p_hat = softmax(W h + b),
y_hat = argmax p_hat, and ⊗ denotes the outer product flattened to a vector.

The resulting gradient embeddings have dimension C * 128.
A batch is selected by k-means++ seeding over these embeddings (implemented
from scratch — sklearn KMeans is NOT used for selection).
"""

from __future__ import annotations

import numpy as np
from .base import BaseStrategy
from ..models.mlp import predict_proba, get_penultimate_features


def _kmeans_pp_seed(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding: returns indices of k initial cluster centers.

    Parameters
    ----------
    X : ndarray (N, D)
    k : int
    rng : numpy Generator

    Returns
    -------
    center_indices : ndarray (k,) int
    """
    n = len(X)
    chosen = []

    # Pick first center uniformly at random
    first = int(rng.integers(0, n))
    chosen.append(first)

    # Squared distances to nearest chosen center
    dist2 = np.full(n, np.inf)

    for _ in range(1, k):
        # Update min distances
        new_center = X[chosen[-1]]
        d = np.sum((X - new_center) ** 2, axis=1)
        dist2 = np.minimum(dist2, d)

        # Sample next center proportional to dist2
        total = dist2.sum()
        if total == 0:
            # All remaining points coincide — pick randomly
            probs = np.ones(n) / n
        else:
            probs = dist2 / total

        next_idx = int(rng.choice(n, p=probs))
        chosen.append(next_idx)

    return np.array(chosen, dtype=int)


class BADGE(BaseStrategy):
    """BADGE active learning strategy."""

    def __init__(
        self,
        budget: int,
        batch_size: int,
        seed: int = 42,
        max_pool_size: int = 20_000,
    ):
        super().__init__(budget, batch_size, seed)
        self.max_pool_size = max_pool_size

    def query(
        self,
        X_pool: np.ndarray,
        labeled_mask: np.ndarray,
        model,
        num_classes: int | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Select a batch via gradient-embedding diversity.

        Parameters
        ----------
        num_classes : int — number of output classes.
        """
        if num_classes is None:
            raise ValueError("BADGE requires num_classes kwarg.")

        unlabeled = self._unlabeled_indices(labeled_mask)

        # Subsample large pools to keep k-means++ tractable
        rng = np.random.default_rng(self.seed + int(labeled_mask.sum()))
        if len(unlabeled) > self.max_pool_size:
            sub = rng.choice(len(unlabeled), size=self.max_pool_size, replace=False)
            unlabeled = unlabeled[sub]

        X_unlabeled = X_pool[unlabeled]

        # --- Penultimate activations h : (M, 128) ---
        h = get_penultimate_features(model, X_unlabeled)  # (M, 128)

        # --- Softmax probabilities p_hat : (M, C) ---
        p_hat = predict_proba(model, X_unlabeled)  # (M, C)
        y_hat = np.argmax(p_hat, axis=1)  # (M,)

        # --- Pseudo-label one-hot e_{y_hat} ---
        e_yhat = np.zeros_like(p_hat)  # (M, C)
        e_yhat[np.arange(len(y_hat)), y_hat] = 1.0

        # --- Gradient embedding: (p_hat - e_{y_hat}) outer h ---
        # delta: (M, C) — gradient direction w.r.t. last-layer biases
        delta = p_hat - e_yhat  # (M, C)

        # Outer product flattened: gradient w.r.t. last weight matrix W (C x 128)
        # For each sample: g_i = delta_i ⊗ h_i  →  shape (C * 128,)
        # Efficient: (M, C, 1) * (M, 1, 128) → (M, C, 128) → (M, C*128)
        grad_emb = (delta[:, :, np.newaxis] * h[:, np.newaxis, :]).reshape(len(unlabeled), -1)

        # --- k-means++ seeding for diverse batch selection ---
        k = min(self.batch_size, len(unlabeled))
        center_local_idx = _kmeans_pp_seed(grad_emb, k, rng)

        return unlabeled[center_local_idx]
