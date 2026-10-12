"""Unit tests for numerical drift metrics."""

from __future__ import annotations

import numpy as np
import pytest

from driftshield.core.models import SeverityLevel
from driftshield.metrics.numerical import (
    KSTestEvaluator,
    MeanStdShiftEvaluator,
    PSIEvaluator,
    WassersteinEvaluator,
)


@pytest.mark.unit
class TestKSTestEvaluator:
    def test_identical_distributions(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 1000)
        curr = rng.normal(0, 1, 1000)

        evaluator = KSTestEvaluator(alpha=0.05)
        res = evaluator.calculate(ref, curr, feature_name="test_ks")

        assert not res.drift_detected
        assert res.p_value is not None and res.p_value > 0.05
        assert res.severity == SeverityLevel.NONE
        assert res.statistic_value < 0.10

    def test_shifted_distributions(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 1000)
        curr = rng.normal(2.0, 1, 1000)

        evaluator = KSTestEvaluator(alpha=0.05)
        res = evaluator.calculate(ref, curr, feature_name="test_ks_shift")

        assert res.drift_detected
        assert res.p_value is not None and res.p_value < 1e-10
        assert res.severity in (SeverityLevel.HIGH, SeverityLevel.CRITICAL)
        assert res.statistic_value > 0.50

    def test_constant_distribution_edge_case(self) -> None:
        evaluator = KSTestEvaluator()
        # Identical constant
        res_same = evaluator.calculate(np.ones(100), np.ones(100))
        assert not res_same.drift_detected
        assert res_same.statistic_value == 0.0
        assert res_same.p_value == 1.0

        # Different constant
        res_diff = evaluator.calculate(np.zeros(100), np.ones(100))
        assert res_diff.drift_detected
        assert res_diff.statistic_value == 1.0
        assert res_diff.p_value == 0.0

    def test_empty_and_nan_inputs(self) -> None:
        evaluator = KSTestEvaluator()
        res_empty = evaluator.calculate(np.array([]), np.array([1.0, 2.0]))
        assert not res_empty.drift_detected
        assert res_empty.statistic_value == 0.0

        res_nans = evaluator.calculate(np.array([np.nan, np.nan]), np.array([np.nan]))
        assert not res_nans.drift_detected


@pytest.mark.unit
class TestPSIEvaluator:
    def test_identical_distributions(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(50, 10, 2000)
        curr = rng.normal(50, 10, 2000)

        evaluator = PSIEvaluator(threshold=0.10)
        res = evaluator.calculate(ref, curr, feature_name="psi_test")

        assert not res.drift_detected
        assert res.statistic_value < 0.05
        assert res.severity == SeverityLevel.NONE

    def test_moderate_and_severe_shift(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 2000)
        curr_moderate = rng.normal(0.3, 1, 2000)
        curr_severe = rng.normal(2.0, 1, 2000)

        evaluator = PSIEvaluator(threshold=0.10, critical_threshold=0.25)

        res_mod = evaluator.calculate(ref, curr_moderate)
        assert res_mod.statistic_value > 0.05

        res_sev = evaluator.calculate(ref, curr_severe)
        assert res_sev.drift_detected
        assert res_sev.statistic_value > 0.25
        assert res_sev.severity in (SeverityLevel.HIGH, SeverityLevel.CRITICAL)

    def test_equal_width_strategy(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.uniform(0, 100, 1000)
        curr = rng.uniform(50, 150, 1000)

        evaluator = PSIEvaluator(binning_strategy="equal_width")
        res = evaluator.calculate(ref, curr)
        assert res.drift_detected
        assert res.statistic_value > 0.10

    def test_collapsed_bins_with_repeated_values(self) -> None:
        # Array with mostly zeros
        ref = np.array([0.0] * 900 + [1.0] * 50 + [2.0] * 50)
        curr = np.array([0.0] * 500 + [1.0] * 250 + [2.0] * 250)

        evaluator = PSIEvaluator()
        res = evaluator.calculate(ref, curr)
        assert res.statistic_value >= 0.0
        assert "bin_edges" in res.details


@pytest.mark.unit
class TestWassersteinEvaluator:
    def test_identical_distributions(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 1000)
        curr = rng.normal(0, 1, 1000)

        evaluator = WassersteinEvaluator(threshold=0.10)
        res = evaluator.calculate(ref, curr)

        assert not res.drift_detected
        assert res.statistic_value < 0.08
        assert res.severity == SeverityLevel.NONE

    def test_shifted_distributions(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 1000)
        curr = rng.normal(3.0, 1, 1000)

        evaluator = WassersteinEvaluator(threshold=0.10)
        res = evaluator.calculate(ref, curr)

        assert res.drift_detected
        assert res.statistic_value > 1.0
        assert res.severity in (SeverityLevel.HIGH, SeverityLevel.CRITICAL)

    def test_unnormalized_and_zero_iqr(self) -> None:
        ref = np.ones(100)
        curr = np.full(100, 2.0)

        evaluator = WassersteinEvaluator(normalize=False)
        res = evaluator.calculate(ref, curr)
        assert res.drift_detected
        assert np.isclose(res.statistic_value, 1.0)


@pytest.mark.unit
class TestMeanStdShiftEvaluator:
    def test_stable_mean_and_std(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(10, 2, 1000)
        curr = rng.normal(10.05, 2.02, 1000)

        evaluator = MeanStdShiftEvaluator(mean_threshold=0.20, std_threshold=0.30)
        res = evaluator.calculate(ref, curr)

        assert not res.drift_detected
        assert res.severity == SeverityLevel.NONE

    def test_mean_shift_trigger(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(10, 2, 1000)
        curr = rng.normal(12.0, 2, 1000)  # 1.0 std shift

        evaluator = MeanStdShiftEvaluator(mean_threshold=0.20)
        res = evaluator.calculate(ref, curr)

        assert res.drift_detected
        assert res.statistic_value > 0.80
