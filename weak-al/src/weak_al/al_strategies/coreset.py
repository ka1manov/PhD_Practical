"""CoreSet k-Center Greedy active learning strategy.

Reference: Sener & Savarese, 2018 (https://arxiv.org/abs/1708.00489).

Greedy k-center: iteratively pick the unlabeled point farthest from its
nearest labeled (or already-selected) point.  For large pools the unlabeled
set is randomly subsampled before running the greedy algorithm — a standard
approximation used throughout the AL literature.
"""

from __future__ import annotations

import numpy as np
from .base import BaseStrategy


def _pairwise_l2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute pairwise L2 distances between rows of A (M,D) and B (N,D).

    Uses the identity ||a-b||^2 = ||a||^2 + ||b||^2 - 2*a·b to avoid
    materialising the (M,N,D) tensor.  Returns (M,N) float32 array.
    """
    A = A.astype(np.float32)
    B = B.astype(np.float32)
    sq_A = (A ** 2).sum(axis=1, keepdims=True)  # (M, 1)
    sq_B = (B ** 2).sum(axis=1, keepdims=True)  # (N, 1)
    dot = A @ B.T                                # (M, N)
    dist2 = sq_A + sq_B.T - 2 * dot
    np.clip(dist2, 0, None, out=dist2)           # numerical safety
    return np.sqrt(dist2)


class CoreSet(BaseStrategy):
    """k-Center Greedy CoreSet selection with optional pool subsampling."""

    def __init__(
        self,
        budget: int,
        batch_size: int,
        seed: int = 42,
        max_pool_size: int = 10_000,
    ):
        super().__init__(budget, batch_size, seed)
        self.max_pool_size = max_pool_size

    def query(
        self,
        X_pool: np.ndarray,
        labeled_mask: np.ndarray,
        model,
        **kwargs,
    ) -> np.ndarray:
        labeled_idx   = np.where(labeled_mask)[0]
        unlabeled_idx = self._unlabeled_indices(labeled_mask)

        if len(unlabeled_idx) == 0:
            return np.array([], dtype=int)

        # --- Optional subsampling of the unlabeled pool ---
        rng = np.random.default_rng(self.seed + int(labeled_mask.sum()))
        if len(unlabeled_idx) > self.max_pool_size:
            sub = rng.choice(len(unlabeled_idx), size=self.max_pool_size, replace=False)
            sub_idx = unlabeled_idx[sub]
        else:
            sub_idx = unlabeled_idx

        X_labeled   = X_pool[labeled_idx]  # (L, D)
        X_sub       = X_pool[sub_idx]      # (S, D)

        # --- Initial min-distances: each sub-pool pt → nearest labeled pt ---
        # (S, L) pairwise distances, then min over labeled axis
        min_dist = _pairwise_l2(X_sub, X_labeled).min(axis=1)  # (S,)

        selected_local: list[int] = []
        k = min(self.batch_size, len(sub_idx))

        for _ in range(k):
            pick = int(np.argmax(min_dist))
            selected_local.append(pick)

            new_center = X_sub[pick]  # (D,)
            new_dists  = np.sqrt(((X_sub - new_center) ** 2).sum(axis=1))
            min_dist   = np.minimum(min_dist, new_dists)
            min_dist[pick] = -np.inf  # mark selected

        return sub_idx[np.array(selected_local, dtype=int)]
