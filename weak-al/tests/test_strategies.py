"""Unit tests for AL strategies using synthetic data."""

from __future__ import annotations

import numpy as np
import pytest
import sys
import os

# Allow imports when running tests directly from the tests/ directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from weak_al.al_strategies import (
    LeastConfidence,
    MarginSampling,
    EntropySampling,
    RandomSampling,
    QueryByCommittee,
    BADGE,
    CoreSet,
    BALD,
)
from weak_al.models.mlp import train_mlp, MLP
from weak_al.oracle.auto import AutoOracle
from weak_al.evaluation.metrics import compute_aulc, evaluate
from weak_al.al_loop import ALRunner


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

N_TRAIN = 200
N_TEST = 40
D = 32
C = 3
SEED = 42


@pytest.fixture(scope="module")
def synthetic_data():
    rng = np.random.default_rng(SEED)
    X_train = rng.standard_normal((N_TRAIN, D)).astype(np.float32)
    y_train = rng.integers(0, C, size=N_TRAIN)
    X_test = rng.standard_normal((N_TEST, D)).astype(np.float32)
    y_test = rng.integers(0, C, size=N_TEST)
    return X_train, y_train, X_test, y_test


@pytest.fixture(scope="module")
def trained_model(synthetic_data):
    X_train, y_train, _, _ = synthetic_data
    labeled_mask = np.zeros(N_TRAIN, dtype=bool)
    labeled_mask[:50] = True
    model = train_mlp(
        X_train[labeled_mask],
        y_train[labeled_mask],
        num_classes=C,
        epochs=5,
        seed=SEED,
        device="cpu",
    )
    return model


@pytest.fixture(scope="module")
def labeled_mask():
    mask = np.zeros(N_TRAIN, dtype=bool)
    mask[:50] = True
    return mask.copy()


# ---------------------------------------------------------------------------
# Tests — individual strategies
# ---------------------------------------------------------------------------


class TestRandomSampling:
    def test_returns_correct_count(self, synthetic_data, trained_model, labeled_mask):
        X_train, y_train, _, _ = synthetic_data
        strategy = RandomSampling(budget=100, batch_size=10, seed=SEED)
        idx = strategy.query(X_train, labeled_mask, trained_model)
        assert len(idx) == 10

    def test_no_labeled_overlap(self, synthetic_data, trained_model, labeled_mask):
        X_train, y_train, _, _ = synthetic_data
        strategy = RandomSampling(budget=100, batch_size=10, seed=SEED)
        idx = strategy.query(X_train, labeled_mask, trained_model)
        assert not labeled_mask[idx].any()


class TestLeastConfidence:
    def test_returns_correct_count(self, synthetic_data, trained_model, labeled_mask):
        X_train, _, _, _ = synthetic_data
        strategy = LeastConfidence(budget=100, batch_size=10, seed=SEED)
        idx = strategy.query(X_train, labeled_mask, trained_model)
        assert len(idx) == 10

    def test_no_labeled_overlap(self, synthetic_data, trained_model, labeled_mask):
        X_train, _, _, _ = synthetic_data
        strategy = LeastConfidence(budget=100, batch_size=10, seed=SEED)
        idx = strategy.query(X_train, labeled_mask, trained_model)
        assert not labeled_mask[idx].any()

    def test_unique_indices(self, synthetic_data, trained_model, labeled_mask):
        X_train, _, _, _ = synthetic_data
        strategy = LeastConfidence(budget=100, batch_size=10, seed=SEED)
        idx = strategy.query(X_train, labeled_mask, trained_model)
        assert len(idx) == len(set(idx))


class TestMarginSampling:
    def test_basic(self, synthetic_data, trained_model, labeled_mask):
        X_train, _, _, _ = synthetic_data
        strategy = MarginSampling(budget=100, batch_size=10, seed=SEED)
        idx = strategy.query(X_train, labeled_mask, trained_model)
        assert len(idx) == 10
        assert not labeled_mask[idx].any()


class TestEntropySampling:
    def test_basic(self, synthetic_data, trained_model, labeled_mask):
        X_train, _, _, _ = synthetic_data
        strategy = EntropySampling(budget=100, batch_size=10, seed=SEED)
        idx = strategy.query(X_train, labeled_mask, trained_model)
        assert len(idx) == 10
        assert not labeled_mask[idx].any()


class TestQBC:
    def test_basic(self, synthetic_data, trained_model, labeled_mask):
        X_train, y_train, _, _ = synthetic_data
        strategy = QueryByCommittee(
            budget=100, batch_size=10, seed=SEED, n_committee=3, epochs=5
        )
        idx = strategy.query(
            X_train,
            labeled_mask,
            trained_model,
            y_pool=y_train,
            num_classes=C,
        )
        assert len(idx) == 10
        assert not labeled_mask[idx].any()

    def test_raises_without_y_pool(self, synthetic_data, trained_model, labeled_mask):
        X_train, _, _, _ = synthetic_data
        strategy = QueryByCommittee(budget=100, batch_size=5, seed=SEED)
        with pytest.raises(ValueError):
            strategy.query(X_train, labeled_mask, trained_model)


class TestBADGE:
    def test_basic(self, synthetic_data, trained_model, labeled_mask):
        X_train, _, _, _ = synthetic_data
        strategy = BADGE(budget=100, batch_size=10, seed=SEED)
        idx = strategy.query(X_train, labeled_mask, trained_model, num_classes=C)
        assert len(idx) == 10
        assert not labeled_mask[idx].any()

    def test_unique_indices(self, synthetic_data, trained_model, labeled_mask):
        X_train, _, _, _ = synthetic_data
        strategy = BADGE(budget=100, batch_size=10, seed=SEED)
        idx = strategy.query(X_train, labeled_mask, trained_model, num_classes=C)
        assert len(idx) == len(set(idx))


class TestCoreSet:
    def test_basic(self, synthetic_data, trained_model, labeled_mask):
        X_train, _, _, _ = synthetic_data
        strategy = CoreSet(budget=100, batch_size=10, seed=SEED)
        idx = strategy.query(X_train, labeled_mask, trained_model)
        assert len(idx) == 10
        assert not labeled_mask[idx].any()

    def test_unique_indices(self, synthetic_data, trained_model, labeled_mask):
        X_train, _, _, _ = synthetic_data
        strategy = CoreSet(budget=100, batch_size=10, seed=SEED)
        idx = strategy.query(X_train, labeled_mask, trained_model)
        assert len(idx) == len(set(idx))


class TestBALD:
    def test_basic(self, synthetic_data, trained_model, labeled_mask):
        X_train, _, _, _ = synthetic_data
        strategy = BALD(budget=100, batch_size=10, seed=SEED, T=5)
        idx = strategy.query(X_train, labeled_mask, trained_model)
        assert len(idx) == 10
        assert not labeled_mask[idx].any()


# ---------------------------------------------------------------------------
# Tests — evaluation utilities
# ---------------------------------------------------------------------------


class TestMetrics:
    def test_aulc_perfect_ramp(self):
        budgets = [0, 100, 200, 300]
        f1 = [0.0, 0.5, 0.75, 1.0]
        aulc = compute_aulc(budgets, f1)
        assert 0.0 <= aulc <= 1.0

    def test_aulc_flat(self):
        budgets = [0, 100, 200]
        f1 = [0.8, 0.8, 0.8]
        aulc = compute_aulc(budgets, f1)
        assert abs(aulc - 0.8) < 1e-9

    def test_aulc_single_point(self):
        assert compute_aulc([100], [0.5]) == 0.5

    def test_evaluate_returns_dict(self, synthetic_data):
        _, _, _, y_test = synthetic_data
        rng = np.random.default_rng(SEED)
        y_pred = rng.integers(0, C, size=len(y_test))
        result = evaluate(y_test, y_pred, n_labeled=50)
        assert "f1_macro" in result
        assert "n_labeled" in result
        assert 0.0 <= result["f1_macro"] <= 1.0


# ---------------------------------------------------------------------------
# Tests — AutoOracle
# ---------------------------------------------------------------------------


class TestAutoOracle:
    def test_returns_correct_labels(self):
        labels = np.array([0, 1, 2, 0, 1])
        oracle = AutoOracle(labels)
        queried = oracle.query(np.array([0, 2, 4]))
        np.testing.assert_array_equal(queried, [0, 2, 1])


# ---------------------------------------------------------------------------
# Integration test — ALRunner
# ---------------------------------------------------------------------------


class TestALRunner:
    def test_runner_runs_to_completion(self, synthetic_data):
        X_train, y_train, X_test, y_test = synthetic_data
        oracle = AutoOracle(y_train)
        strategy = RandomSampling(budget=60, batch_size=10, seed=SEED)

        runner = ALRunner(
            strategy=strategy,
            oracle=oracle,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            num_classes=C,
            budget=60,
            batch_size=10,
            initial_seed=20,
            epochs=5,
            seed=SEED,
        )
        results = runner.run()
        assert "budgets" in results
        assert "f1_scores" in results
        assert "aulc" in results
        assert len(results["budgets"]) == len(results["f1_scores"])
        assert results["budgets"][-1] <= 60 + 20  # initial seed + budget
        assert 0.0 <= results["aulc"] <= 1.0

    def test_runner_learning_curve_grows(self, synthetic_data):
        """Budgets list should be strictly increasing."""
        X_train, y_train, X_test, y_test = synthetic_data
        oracle = AutoOracle(y_train)
        strategy = LeastConfidence(budget=60, batch_size=10, seed=SEED)

        runner = ALRunner(
            strategy=strategy,
            oracle=oracle,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            num_classes=C,
            budget=60,
            batch_size=10,
            initial_seed=20,
            epochs=5,
            seed=SEED,
        )
        results = runner.run()
        budgets = results["budgets"]
        assert all(budgets[i] < budgets[i + 1] for i in range(len(budgets) - 1))
