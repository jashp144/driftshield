"""Unit tests for categorical drift metrics."""

from __future__ import annotations

import numpy as np
import pytest

from driftshield.core.models import SeverityLevel
from driftshield.metrics.categorical import (
    CategoricalPSIEvaluator,
    ChiSquareEvaluator,
    JensenShannonEvaluator,
)


@pytest.mark.unit
class TestChiSquareEvaluator:
    def test_identical_categorical_distribution(self) -> None:
        rng = np.random.default_rng(42)
        categories = ["A", "B", "C"]
        probs = [0.6, 0.3, 0.1]
        ref = rng.choice(categories, p=probs, size=1000)
        curr = rng.choice(categories, p=probs, size=1000)

        evaluator = ChiSquareEvaluator(alpha=0.05)
        res = evaluator.calculate(ref, curr, feature_name="cat_test")

        assert not res.drift_detected
        assert res.p_value is not None and res.p_value > 0.05
        assert res.severity == SeverityLevel.NONE

    def test_shifted_proportions(self) -> None:
        rng = np.random.default_rng(42)
        categories = ["A", "B", "C"]
        ref = rng.choice(categories, p=[0.7, 0.2, 0.1], size=1000)
        curr = rng.choice(categories, p=[0.1, 0.3, 0.6], size=1000)

        evaluator = ChiSquareEvaluator(alpha=0.05)
        res = evaluator.calculate(ref, curr)

        assert res.drift_detected
        assert res.p_value is not None and res.p_value < 1e-10
        assert res.severity in (SeverityLevel.HIGH, SeverityLevel.CRITICAL)

    def test_unseen_category_in_current(self) -> None:
        ref = np.array(["cat", "dog"] * 200)
        curr = np.array(["cat", "dog", "elephant"] * 200)

        evaluator = ChiSquareEvaluator()
        res = evaluator.calculate(ref, curr)
        assert res.drift_detected
        assert "elephant" in res.details["categories"]

    def test_empty_or_single_category(self) -> None:
        evaluator = ChiSquareEvaluator()
        res_single = evaluator.calculate(np.array(["A"] * 50), np.array(["A"] * 50))
        assert not res_single.drift_detected
        assert res_single.p_value == 1.0


@pytest.mark.unit
class TestJensenShannonEvaluator:
    def test_identical_distributions(self) -> None:
        ref = np.array(["low", "medium", "high"] * 100)
        curr = np.array(["low", "medium", "high"] * 100)

        evaluator = JensenShannonEvaluator(threshold=0.10)
        res = evaluator.calculate(ref, curr)

        assert not res.drift_detected
        assert np.isclose(res.statistic_value, 0.0, atol=1e-4)
        assert res.severity == SeverityLevel.NONE

    def test_completely_disjoint_distributions(self) -> None:
        ref = np.array(["A", "B"] * 100)
        curr = np.array(["X", "Y"] * 100)

        evaluator = JensenShannonEvaluator(threshold=0.10)
        res = evaluator.calculate(ref, curr)

        assert res.drift_detected
        assert res.statistic_value > 0.80
        assert res.severity in (SeverityLevel.HIGH, SeverityLevel.CRITICAL)

    def test_distance_bounded_between_zero_and_one(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.choice(["alpha", "beta", "gamma"], size=500)
        curr = rng.choice(["alpha", "beta", "delta"], size=500)

        evaluator = JensenShannonEvaluator()
        res = evaluator.calculate(ref, curr)

        assert 0.0 <= res.statistic_value <= 1.0


@pytest.mark.unit
class TestCategoricalPSIEvaluator:
    def test_stable_categorical_proportions(self) -> None:
        ref = np.array(["bronze"] * 600 + ["silver"] * 300 + ["gold"] * 100)
        curr = np.array(["bronze"] * 590 + ["silver"] * 310 + ["gold"] * 100)

        evaluator = CategoricalPSIEvaluator(threshold=0.10)
        res = evaluator.calculate(ref, curr)

        assert not res.drift_detected
        assert res.statistic_value < 0.05
        assert res.severity == SeverityLevel.NONE

    def test_heavily_drifted_categories(self) -> None:
        ref = np.array(["bronze"] * 800 + ["silver"] * 150 + ["gold"] * 50)
        curr = np.array(["bronze"] * 100 + ["silver"] * 400 + ["gold"] * 500)

        evaluator = CategoricalPSIEvaluator(threshold=0.10)
        res = evaluator.calculate(ref, curr)

        assert res.drift_detected
        assert res.statistic_value > 0.25
        assert res.severity in (SeverityLevel.HIGH, SeverityLevel.CRITICAL)
