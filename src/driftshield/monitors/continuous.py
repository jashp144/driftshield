"""Continuous model monitoring, prediction drift tracking, and metric degradation alerting."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from driftshield.core.models import SeverityLevel
from driftshield.metrics.numerical import KSTestEvaluator, PSIEvaluator, WassersteinEvaluator


class AlertRecord(BaseModel):
    """Structured record of an active monitoring alert."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    alert_type: str  # "prediction_drift", "performance_decay", "feature_drift"
    severity: SeverityLevel
    message: str
    metric_name: str
    current_value: float
    baseline_value: float | None = None
    threshold: float


class MonitoringObservation(BaseModel):
    """Individual model inference observation stored in monitoring window buffer."""

    prediction: float
    ground_truth: float | None = None
    features: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ContinuousModelMonitor:
    """Monitors live model inference streams for prediction drift and performance decay.

    Maintains a rolling window buffer of inference events and computes statistical
    drift against a baseline distribution and metric degradation thresholds.
    """

    def __init__(
        self,
        baseline_predictions: np.ndarray | list[float],
        baseline_metrics: dict[str, float] | None = None,
        task_type: str = "classification",  # "classification" or "regression"
        window_size: int = 200,
        min_eval_samples: int = 30,
        prediction_drift_threshold: float = 0.10,
        metric_decay_threshold: float = 0.15,
    ) -> None:
        self.baseline_predictions = np.asarray(baseline_predictions, dtype=np.float64)
        self.baseline_metrics = baseline_metrics or {}
        self.task_type = task_type
        self.window_size = window_size
        self.min_eval_samples = min_eval_samples
        self.prediction_drift_threshold = prediction_drift_threshold
        self.metric_decay_threshold = metric_decay_threshold

        self._window: deque[MonitoringObservation] = deque(maxlen=window_size)
        self._alerts: list[AlertRecord] = []
        self._metric_history: dict[str, list[tuple[datetime, float]]] = {}

        self._psi_evaluator = PSIEvaluator(threshold=prediction_drift_threshold)
        self._ks_evaluator = KSTestEvaluator()
        self._wass_evaluator = WassersteinEvaluator()

    @property
    def current_window_size(self) -> int:
        """Return the number of observations currently in the rolling window."""
        return len(self._window)

    def log_inference(
        self,
        prediction: float,
        ground_truth: float | None = None,
        features: dict[str, Any] | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        """Record a single inference event into the rolling window."""
        obs = MonitoringObservation(
            prediction=float(prediction),
            ground_truth=float(ground_truth) if ground_truth is not None else None,
            features=features or {},
            timestamp=timestamp or datetime.now(timezone.utc),
        )
        self._window.append(obs)

    def log_batch(
        self,
        predictions: np.ndarray | list[float],
        ground_truths: np.ndarray | list[float] | None = None,
        features_list: list[dict[str, Any]] | None = None,
    ) -> None:
        """Record a batch of inference events into the rolling window."""
        preds = np.asarray(predictions, dtype=float)
        gts = np.asarray(ground_truths, dtype=float) if ground_truths is not None else None

        for i, pred in enumerate(preds):
            gt = (
                float(gts[i]) if gts is not None and i < len(gts) and not np.isnan(gts[i]) else None
            )
            feats = features_list[i] if features_list is not None and i < len(features_list) else {}
            self.log_inference(pred, ground_truth=gt, features=feats)

    def evaluate(self) -> list[AlertRecord]:
        """Evaluate the active window for prediction drift and metric degradation."""
        if len(self._window) < self.min_eval_samples:
            return []

        now = datetime.now(timezone.utc)
        new_alerts: list[AlertRecord] = []

        window_preds = np.array([obs.prediction for obs in self._window], dtype=np.float64)

        # 1. Prediction Distribution Drift Evaluation
        psi_res = self._psi_evaluator.calculate(
            self.baseline_predictions, window_preds, feature_name="predictions"
        )
        ks_res = self._ks_evaluator.calculate(
            self.baseline_predictions, window_preds, feature_name="predictions"
        )

        if psi_res.drift_detected:
            sev = psi_res.severity
            alert = AlertRecord(
                timestamp=now,
                alert_type="prediction_drift",
                severity=sev,
                message=(
                    f"Prediction distribution drift detected: PSI={psi_res.statistic_value:.4f} "
                    f"(threshold={self.prediction_drift_threshold:.2f}, KS p-value={ks_res.p_value:.4e})"
                ),
                metric_name="prediction_psi",
                current_value=psi_res.statistic_value,
                baseline_value=0.0,
                threshold=self.prediction_drift_threshold,
            )
            new_alerts.append(alert)
            self._alerts.append(alert)

        # 2. Performance Degradation Evaluation (if ground truths are present)
        labeled_obs = [obs for obs in self._window if obs.ground_truth is not None]
        if len(labeled_obs) >= max(10, self.min_eval_samples // 2):
            y_pred = np.array([obs.prediction for obs in labeled_obs])
            y_true = np.array([obs.ground_truth for obs in labeled_obs])

            computed_metrics = self._calculate_performance_metrics(y_true, y_pred)
            for m_name, m_val in computed_metrics.items():
                if m_name not in self._metric_history:
                    self._metric_history[m_name] = []
                self._metric_history[m_name].append((now, m_val))

                if m_name in self.baseline_metrics:
                    base_val = self.baseline_metrics[m_name]
                    decay_alert = self._check_metric_decay(m_name, m_val, base_val, now)
                    if decay_alert:
                        new_alerts.append(decay_alert)
                        self._alerts.append(decay_alert)

        return new_alerts

    def _calculate_performance_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> dict[str, float]:
        """Compute performance metrics based on task type."""
        metrics: dict[str, float] = {}

        if self.task_type == "classification":
            # For probability or binary thresholding at 0.5
            discrete_pred = np.where(y_pred >= 0.5, 1.0, 0.0)
            discrete_true = np.where(y_true >= 0.5, 1.0, 0.0)

            accuracy = float(np.mean(discrete_true == discrete_pred))
            metrics["accuracy"] = accuracy

            tp = float(np.sum((discrete_true == 1.0) & (discrete_pred == 1.0)))
            fp = float(np.sum((discrete_true == 0.0) & (discrete_pred == 1.0)))
            fn = float(np.sum((discrete_true == 1.0) & (discrete_pred == 0.0)))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            )

            metrics["precision"] = precision
            metrics["recall"] = recall
            metrics["f1"] = f1
            metrics["brier_score"] = float(np.mean((y_pred - discrete_true) ** 2))

        else:  # regression
            mae = float(np.mean(np.abs(y_true - y_pred)))
            mse = float(np.mean((y_true - y_pred) ** 2))
            rmse = float(np.sqrt(mse))
            metrics["mae"] = mae
            metrics["mse"] = mse
            metrics["rmse"] = rmse

            var_true = float(np.var(y_true))
            if var_true > 1e-8:
                r2 = 1.0 - (mse / var_true)
                metrics["r2"] = float(r2)

        return metrics

    def _check_metric_decay(
        self, metric_name: str, current_val: float, baseline_val: float, now: datetime
    ) -> AlertRecord | None:
        """Check if metric has degraded beyond relative decay threshold."""
        # For metrics where higher is better (accuracy, f1, precision, recall, r2)
        higher_is_better = metric_name in {"accuracy", "f1", "precision", "recall", "r2"}

        if higher_is_better:
            rel_drop = (baseline_val - current_val) / max(abs(baseline_val), 1e-6)
            if rel_drop >= self.metric_decay_threshold:
                sev = (
                    SeverityLevel.HIGH
                    if rel_drop >= self.metric_decay_threshold * 2.0
                    else SeverityLevel.MEDIUM
                )
                return AlertRecord(
                    timestamp=now,
                    alert_type="performance_decay",
                    severity=sev,
                    message=(
                        f"Metric {metric_name} dropped by {rel_drop * 100:.1f}% "
                        f"(current={current_val:.4f}, baseline={baseline_val:.4f})"
                    ),
                    metric_name=metric_name,
                    current_value=current_val,
                    baseline_value=baseline_val,
                    threshold=self.metric_decay_threshold,
                )
        else:
            # Metrics where lower is better (mae, mse, rmse, brier_score)
            rel_increase = (current_val - baseline_val) / max(abs(baseline_val), 1e-6)
            if rel_increase >= self.metric_decay_threshold:
                sev = (
                    SeverityLevel.HIGH
                    if rel_increase >= self.metric_decay_threshold * 2.0
                    else SeverityLevel.MEDIUM
                )
                return AlertRecord(
                    timestamp=now,
                    alert_type="performance_decay",
                    severity=sev,
                    message=(
                        f"Error metric {metric_name} increased by {rel_increase * 100:.1f}% "
                        f"(current={current_val:.4f}, baseline={baseline_val:.4f})"
                    ),
                    metric_name=metric_name,
                    current_value=current_val,
                    baseline_value=baseline_val,
                    threshold=self.metric_decay_threshold,
                )

        return None

    def get_alerts(self) -> list[AlertRecord]:
        """Return all generated alerts."""
        return list(self._alerts)

    def clear_alerts(self) -> None:
        """Clear recorded alerts."""
        self._alerts.clear()

    def get_metric_history(self) -> dict[str, list[tuple[datetime, float]]]:
        """Return chronological time series of evaluated window performance metrics."""
        return {k: list(v) for k, v in self._metric_history.items()}
