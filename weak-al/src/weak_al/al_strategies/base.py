"""Abstract base class for all Active Learning strategies."""

from abc import ABC, abstractmethod
import numpy as np


class BaseStrategy(ABC):
    """Common interface for Active Learning query strategies.

    Parameters
    ----------
    budget : int
        Total number of labels to acquire over the full AL run.
    batch_size : int
        Number of examples to query per AL iteration.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(self, budget: int, batch_size: int, seed: int = 42):
        self.budget = budget
        self.batch_size = batch_size
        self.seed = seed

    @abstractmethod
    def query(
        self,
        X_pool: np.ndarray,
        labeled_mask: np.ndarray,
        model,
        **kwargs,
    ) -> np.ndarray:
        """Select the next batch of examples to label.

        Parameters
        ----------
        X_pool : ndarray of shape (N, D)
            Full training embedding matrix.
        labeled_mask : ndarray of shape (N,) bool
            True for already-labeled examples.
        model : MLP
            Current classifier trained on labeled data.
        **kwargs :
            Strategy-specific extras (e.g., y_labeled for QBC).

        Returns
        -------
        indices : ndarray of int, shape (batch_size,)
            Indices into X_pool to query next.
        """
        ...

    def _unlabeled_indices(self, labeled_mask: np.ndarray) -> np.ndarray:
        """Return indices of unlabeled examples."""
        return np.where(~labeled_mask)[0]
