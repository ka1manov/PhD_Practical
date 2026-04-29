"""Query By Committee (QBC) active learning strategy."""

from __future__ import annotations

import numpy as np
from .base import BaseStrategy
from ..models.mlp import train_mlp, predict_proba


class QueryByCommittee(BaseStrategy):
    """Query By Committee with vote-entropy disagreement.

    Trains an ensemble of `n_committee` MLPs on bootstrap samples of the
    labeled data.  For each unlabeled example the vote-entropy across
    committee predictions is computed; the highest-disagreement examples
    are queried.

    Vote entropy:  H_vote(x) = -sum_c (V_c / n_committee) * log(V_c / n_committee + eps)
    where V_c is the number of committee members that predict class c.
    """

    def __init__(
        self,
        budget: int,
        batch_size: int,
        seed: int = 42,
        n_committee: int = 5,
        epochs: int = 15,
    ):
        super().__init__(budget, batch_size, seed)
        self.n_committee = n_committee
        self.epochs = epochs

    def query(
        self,
        X_pool: np.ndarray,
        labeled_mask: np.ndarray,
        model,
        y_pool: np.ndarray | None = None,
        num_classes: int | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Query highest-disagreement examples.

        Parameters
        ----------
        y_pool : ndarray, shape (N,) — full label array (labeled positions used for training).
        num_classes : int — number of classes.
        """
        if y_pool is None or num_classes is None:
            raise ValueError("QBC requires y_pool and num_classes kwargs.")

        labeled_idx = np.where(labeled_mask)[0]
        X_labeled = X_pool[labeled_idx]
        y_labeled = y_pool[labeled_idx]
        unlabeled = self._unlabeled_indices(labeled_mask)

        rng = np.random.default_rng(self.seed + int(labeled_mask.sum()))

        # --- Train committee ---
        committee_preds = np.zeros((self.n_committee, len(unlabeled)), dtype=int)
        for m in range(self.n_committee):
            boot_idx = rng.choice(len(X_labeled), size=len(X_labeled), replace=True)
            X_b, y_b = X_labeled[boot_idx], y_labeled[boot_idx]
            member_model = train_mlp(
                X_b,
                y_b,
                num_classes=num_classes,
                epochs=self.epochs,
                seed=int(rng.integers(0, 2**31)),
            )
            probs_m = predict_proba(member_model, X_pool[unlabeled])
            committee_preds[m] = np.argmax(probs_m, axis=1)

        # --- Vote entropy ---
        eps = 1e-12
        n = len(unlabeled)
        vote_counts = np.zeros((n, num_classes))
        for c in range(num_classes):
            vote_counts[:, c] = (committee_preds == c).sum(axis=0)

        vote_fracs = vote_counts / self.n_committee
        entropy = -np.sum(vote_fracs * np.log(vote_fracs + eps), axis=1)

        top_k = np.argsort(entropy)[::-1][: self.batch_size]
        return unlabeled[top_k]
