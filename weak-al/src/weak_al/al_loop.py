"""ALRunner: orchestrates the full Active Learning cycle."""

from __future__ import annotations

import numpy as np
from tqdm import tqdm
from sklearn.model_selection import StratifiedShuffleSplit
from typing import Dict, Any

from .al_strategies.base import BaseStrategy
from .oracle.auto import AutoOracle
from .models.mlp import train_mlp, predict_proba
from .evaluation.metrics import evaluate, compute_aulc


class ALRunner:
    """Runs a complete AL experiment and returns learning-curve data.

    Parameters
    ----------
    strategy : BaseStrategy
        The active learning query strategy to use.
    oracle : AutoOracle
        Label provider for queried examples.
    X_train : ndarray (N, D)
        Training embeddings (full pool).
    y_train : ndarray (N,)
        Training labels (ground-truth, used only by oracle).
    X_test : ndarray (M, D)
        Test embeddings.
    y_test : ndarray (M,)
        Test labels.
    num_classes : int
        Number of output classes.
    budget : int
        Total number of labels to acquire.
    batch_size : int
        Labels per AL iteration.
    initial_seed : int
        Stratified initial labeled set size.
    epochs : int
        Training epochs per AL iteration.
    seed : int
        Global random seed.
    """

    def __init__(
        self,
        strategy: BaseStrategy,
        oracle: AutoOracle,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        num_classes: int,
        budget: int = 500,
        batch_size: int = 20,
        initial_seed: int = 20,
        epochs: int = 50,
        seed: int = 0,
    ):
        self.strategy = strategy
        self.oracle = oracle
        self.X_train = X_train
        self.y_train = np.array(y_train)
        self.X_test = X_test
        self.y_test = np.array(y_test)
        self.num_classes = num_classes
        self.budget = budget
        self.batch_size = batch_size
        self.initial_seed = initial_seed
        self.epochs = epochs
        self.seed = seed

    def _stratified_initial_mask(self) -> np.ndarray:
        """Create a balanced initial labeled mask via stratified sampling."""
        N = len(self.y_train)
        mask = np.zeros(N, dtype=bool)

        n = min(self.initial_seed, N)
        # Ensure we don't ask for more per-class than available
        sss = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=self.seed)
        idx_all = np.arange(N)
        try:
            seed_idx, _ = next(sss.split(idx_all, self.y_train))
        except ValueError:
            # Fallback: random selection if stratification fails
            rng = np.random.default_rng(self.seed)
            seed_idx = rng.choice(N, size=n, replace=False)

        mask[seed_idx] = True
        return mask

    def run(self) -> Dict[str, Any]:
        """Execute the AL loop.

        Returns
        -------
        dict with keys:
            "budgets"    — list[int] of labeled-set sizes at each checkpoint
            "f1_scores"  — list[float] of macro F1 scores
            "aulc"       — float, area under the learning curve
        """
        labeled_mask = self._stratified_initial_mask()
        budgets: list[int] = []
        f1_scores: list[float] = []

        n_iterations = max(1, (self.budget - self.initial_seed) // self.batch_size)
        pbar = tqdm(total=n_iterations + 1, desc=f"AL [{type(self.strategy).__name__}]", leave=False)

        # ---- First evaluation with initial seed ----
        model = self._train(labeled_mask)
        result = self._evaluate(model, labeled_mask)
        budgets.append(int(labeled_mask.sum()))
        f1_scores.append(result["f1_macro"])
        pbar.update(1)

        acquired = 0
        while acquired < (self.budget - self.initial_seed):
            remaining_budget = min(self.batch_size, self.budget - self.initial_seed - acquired)
            if remaining_budget <= 0 or self._unlabeled_count(labeled_mask) == 0:
                break

            # Temporarily override batch_size for last iteration
            original_bs = self.strategy.batch_size
            self.strategy.batch_size = remaining_budget

            query_kwargs: dict = {
                "y_pool": self.y_train,
                "num_classes": self.num_classes,
            }
            query_idx = self.strategy.query(
                self.X_train, labeled_mask, model, **query_kwargs
            )

            self.strategy.batch_size = original_bs  # restore

            # Oracle reveals labels (AutoOracle just looks up ground truth)
            _ = self.oracle.query(query_idx)
            labeled_mask[query_idx] = True
            acquired += len(query_idx)

            # Retrain and evaluate
            model = self._train(labeled_mask)
            result = self._evaluate(model, labeled_mask)
            budgets.append(int(labeled_mask.sum()))
            f1_scores.append(result["f1_macro"])
            pbar.update(1)

        pbar.close()

        aulc = compute_aulc(budgets, f1_scores)
        return {
            "budgets": budgets,
            "f1_scores": f1_scores,
            "aulc": aulc,
        }

    def _train(self, labeled_mask: np.ndarray):
        idx = np.where(labeled_mask)[0]
        return train_mlp(
            self.X_train[idx],
            self.y_train[idx],
            num_classes=self.num_classes,
            epochs=self.epochs,
            seed=self.seed,
        )

    def _evaluate(self, model, labeled_mask: np.ndarray) -> Dict[str, Any]:
        probs = predict_proba(model, self.X_test)
        y_pred = np.argmax(probs, axis=1)
        return evaluate(self.y_test, y_pred, n_labeled=int(labeled_mask.sum()))

    def _unlabeled_count(self, labeled_mask: np.ndarray) -> int:
        return int((~labeled_mask).sum())
