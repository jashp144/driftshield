"""Integration tests for ContinuousModelMonitor."""

from __future__ import annotations

import numpy as np
import pytest

from driftshield.core.models import SeverityLevel
from driftshield.monitors.continuous import ContinuousModelMonitor


@pytest.mark.integration
class TestContinuousModelMonitor:
    def test_window_accumulation_and_prediction_drift(self) -> None:
        rng = np.random.default_rng(42)
        baseline_preds = rng.normal(0.5, 0.1, 500)

        monitor = ContinuousModelMonitor(
            baseline_predictions=baseline_preds,
            window_size=100,
            min_eval_samples=30,
            prediction_drift_threshold=0.10,
        )

        # Feed identical predictions
        stable_batch = rng.normal(0.5, 0.1, 50)
        monitor.log_batch(stable_batch)
        alerts = monitor.evaluate()
        assert len(alerts) == 0

        # Feed heavily shifted predictions
        shifted_batch = rng.normal(0.9, 0.05, 60)
        monitor.log_batch(shifted_batch)
        alerts_shifted = monitor.evaluate()

        assert len(alerts_shifted) > 0
        drift_alert = alerts_shifted[0]
        assert drift_alert.alert_type == "prediction_drift"
        assert drift_alert.severity in (
            SeverityLevel.MEDIUM,
            SeverityLevel.HIGH,
            SeverityLevel.CRITICAL,
        )

    def test_classification_metric_decay(self) -> None:
        rng = np.random.default_rng(42)
        baseline_preds = rng.uniform(0.1, 0.9, 200)

        monitor = ContinuousModelMonitor(
            baseline_predictions=baseline_preds,
            baseline_metrics={"accuracy": 0.95, "f1": 0.92},
            task_type="classification",
            window_size=100,
            min_eval_samples=30,
            metric_decay_threshold=0.15,
        )

        # Feed degraded predictions (poor accuracy ~ 50%)
        preds = np.array([0.9 if i % 2 == 0 else 0.1 for i in range(50)])
        # Inverted labels
        ground_truths = np.array([0.0 if i % 2 == 0 else 1.0 for i in range(50)])

        monitor.log_batch(preds, ground_truths=ground_truths)
        alerts = monitor.evaluate()

        decay_alerts = [a for a in alerts if a.alert_type == "performance_decay"]
        assert len(decay_alerts) > 0
        acc_alert = [a for a in decay_alerts if a.metric_name == "accuracy"][0]
        assert acc_alert.current_value < 0.20
        assert acc_alert.baseline_value == 0.95

    def test_regression_metric_tracking(self) -> None:
        rng = np.random.default_rng(42)
        baseline_preds = rng.normal(100, 15, 200)

        monitor = ContinuousModelMonitor(
            baseline_predictions=baseline_preds,
            baseline_metrics={"mae": 2.0, "mse": 5.0},
            task_type="regression",
            window_size=100,
            min_eval_samples=20,
            metric_decay_threshold=0.20,
        )

        preds = rng.normal(100, 15, 40)
        # Large errors
        gts = preds + rng.normal(15, 5, 40)

        monitor.log_batch(preds, ground_truths=gts)
        alerts = monitor.evaluate()

        decay_alerts = [a for a in alerts if a.alert_type == "performance_decay"]
        assert len(decay_alerts) > 0
        mae_alert = [a for a in decay_alerts if a.metric_name == "mae"][0]
        assert mae_alert.current_value > 5.0

    def test_window_size_cap_and_history(self) -> None:
        monitor = ContinuousModelMonitor(
            baseline_predictions=np.ones(50),
            window_size=25,
            min_eval_samples=10,
        )

        for i in range(50):
            monitor.log_inference(prediction=float(i), ground_truth=float(i))

        assert monitor.current_window_size == 25
        history = monitor.get_metric_history()
        assert isinstance(history, dict)
