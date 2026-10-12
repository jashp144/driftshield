"""Integration tests for TabularDriftProfiler and DriftDetector."""

from __future__ import annotations

import pandas as pd
import pytest

from driftshield.core.exceptions import DataValidationError
from driftshield.core.models import DriftReport
from driftshield.profilers.tabular import DriftDetector, TabularDriftProfiler


@pytest.mark.integration
class TestTabularDriftProfiler:
    def test_identical_datasets_yield_no_drift(
        self,
        synthetic_baseline_data: pd.DataFrame,
        synthetic_identical_target: pd.DataFrame,
    ) -> None:
        profiler = TabularDriftProfiler()
        report: DriftReport = profiler.compute_drift(
            synthetic_baseline_data, synthetic_identical_target
        )

        assert isinstance(report, DriftReport)
        assert not report.has_drift
        assert not report.has_critical_drift
        assert len(report.drifted_features) == 0
        assert report.drift_share == 0.0
        assert report.reference_rows == 1000
        assert report.current_rows == 1000

    def test_drifted_dataset_detection(
        self,
        synthetic_baseline_data: pd.DataFrame,
        synthetic_drifted_target: pd.DataFrame,
    ) -> None:
        profiler = TabularDriftProfiler(drift_share_threshold=0.25)
        report = profiler.compute_drift(synthetic_baseline_data, synthetic_drifted_target)

        assert report.has_drift
        assert len(report.drifted_features) >= 2
        assert report.drift_share >= 0.25
        assert "num_normal" in report.drifted_features

    def test_project_interface_contract(
        self,
        synthetic_baseline_data: pd.DataFrame,
        synthetic_identical_target: pd.DataFrame,
    ) -> None:
        """Verify the exact interface contract specified in PROJECT.md."""
        detector = DriftDetector(features=["num_normal", "num_uniform"])
        report: DriftReport = detector.compute_drift(
            synthetic_baseline_data, synthetic_identical_target
        )

        assert report.has_drift in (True, False)
        assert not report.has_drift
        assert len(report.feature_metrics) == 2

    def test_multivariate_integration(
        self,
        synthetic_baseline_data: pd.DataFrame,
        synthetic_drifted_target: pd.DataFrame,
    ) -> None:
        profiler = TabularDriftProfiler(evaluate_multivariate=True)
        report = profiler.compute_drift(synthetic_baseline_data, synthetic_drifted_target)

        assert report.multivariate_metric is not None
        assert report.multivariate_metric.metric_name == "mmd"

    def test_missing_feature_raises_validation_error(
        self,
        synthetic_baseline_data: pd.DataFrame,
    ) -> None:
        detector = DriftDetector(features=["non_existent_column"])
        with pytest.raises(DataValidationError, match="missing from datasets"):
            detector.compute_drift(synthetic_baseline_data, synthetic_baseline_data)

    def test_feature_profile_inspection(
        self,
        synthetic_baseline_data: pd.DataFrame,
        synthetic_identical_target: pd.DataFrame,
    ) -> None:
        detector = DriftDetector()
        report = detector.compute_drift(synthetic_baseline_data, synthetic_identical_target)

        assert report.reference_profile is not None
        assert "num_normal" in report.reference_profile.features
        summary = report.reference_profile.features["num_normal"]
        assert summary.mean is not None
        assert summary.std is not None
        assert summary.count == 1000
