"""Automatic oracle that returns ground-truth labels for queried indices."""

import numpy as np


class AutoOracle:
    """Oracle backed by a pre-loaded array of true labels.

    In a real active learning setting this would be a human annotator.
    Here it simply looks up the gold label from the dataset.

    Parameters
    ----------
    true_labels : array-like of shape (N,)
        The ground-truth class labels for all training examples.
    """

    def __init__(self, true_labels):
        self.true_labels = np.array(true_labels)

    def query(self, indices: np.ndarray) -> np.ndarray:
        """Return labels for the requested indices.

        Parameters
        ----------
        indices : ndarray of int

        Returns
        -------
        labels : ndarray of int, shape (len(indices),)
        """
        return self.true_labels[np.asarray(indices)]
