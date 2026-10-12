"""Unit tests for multivariate Maximum Mean Discrepancy (MMD) drift metrics."""

from __future__ import annotations

import numpy as np
import pytest

from driftshield.core.models import SeverityLevel
from driftshield.metrics.multivariate import MMDEvaluator, estimate_rbf_gamma, rbf_kernel


@pytest.mark.unit
class TestMMDEvaluator:
    def test_identical_multivariate_distributions(self) -> None:
        rng = np.random.default_rng(42)
        mean = [0.0, 0.0]
        cov = [[1.0, 0.2], [0.2, 1.0]]

        ref = rng.multivariate_normal(mean, cov, size=200)
        curr = rng.multivariate_normal(mean, cov, size=200)

        evaluator = MMDEvaluator(threshold=0.08, n_permutations=50)
        res = evaluator.calculate(ref, curr, feature_name="bivariate_test")

        assert not res.drift_detected
        assert res.statistic_value < 0.08
        assert res.severity == SeverityLevel.NONE

    def test_shifted_multivariate_distributions(self) -> None:
        rng = np.random.default_rng(42)
        cov = [[1.0, 0.0], [0.0, 1.0]]

        ref = rng.multivariate_normal([0.0, 0.0], cov, size=200)
        curr = rng.multivariate_normal([1.5, 1.5], cov, size=200)

        evaluator = MMDEvaluator(threshold=0.08, n_permutations=50)
        res = evaluator.calculate(ref, curr)

        assert res.drift_detected
        assert res.statistic_value > 0.10
        assert res.p_value is not None and res.p_value <= 0.05

    def test_1d_input_compatibility(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 150)
        curr = rng.normal(0, 1, 150)

        evaluator = MMDEvaluator(n_permutations=20)
        res = evaluator.calculate(ref, curr)
        assert res.statistic_value >= 0.0

    def test_rbf_kernel_properties(self) -> None:
        x = np.array([[0.0, 0.0], [1.0, 1.0]])
        k = rbf_kernel(x, x, gamma=0.5)

        # Diagonal entries of self-kernel must equal 1.0
        assert np.allclose(np.diag(k), 1.0)
        # Kernel matrix is symmetric
        assert np.allclose(k, k.T)

    def test_gamma_estimation(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(0, 5, size=(100, 3))
        y = rng.normal(0, 5, size=(100, 3))

        gamma = estimate_rbf_gamma(x, y)
        assert gamma > 0.0

    def test_insufficient_samples(self) -> None:
        evaluator = MMDEvaluator()
        res = evaluator.calculate(np.array([[1.0]]), np.array([[2.0]]))
        assert not res.drift_detected
        assert res.statistic_value == 0.0
