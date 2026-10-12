"""Numerical distribution drift evaluators."""

from __future__ import annotations

import numpy as np
from scipy import stats

from driftshield.core.binning import compute_binned_proportions
from driftshield.core.models import MetricResult, SeverityLevel
from driftshield.metrics.base import BaseDriftMetric
from driftshield.utils.validation import clean_numeric_array


class KSTestEvaluator(BaseDriftMetric):
    """Two-sample Kolmogorov-Smirnov test evaluator for continuous distributions.

    Tests the null hypothesis that reference and current samples are drawn from
    the same continuous distribution by evaluating the supremum of absolute
    differences between empirical CDFs.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        critical_alpha: float = 0.01,
        alternative: str = "two-sided",
    ) -> None:
        super().__init__(threshold=alpha, critical_threshold=critical_alpha)
        self.alternative = alternative

    @property
    def metric_name(self) -> str:
        return "ks_test"

    def calculate(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        feature_name: str = "",
    ) -> MetricResult:
        clean_ref = clean_numeric_array(reference)
        clean_curr = clean_numeric_array(current)

        if clean_ref.size == 0 or clean_curr.size == 0:
            return MetricResult(
                feature_name=feature_name,
                metric_name=self.metric_name,
                statistic_value=0.0,
                p_value=1.0,
                drift_detected=False,
                severity=SeverityLevel.NONE,
                threshold=self.threshold,
                details={"error": "Empty numeric sample"},
            )

        # Check degenerate single-value / zero variance edge case
        ref_is_const = np.isclose(np.min(clean_ref), np.max(clean_ref))
        curr_is_const = np.isclose(np.min(clean_curr), np.max(clean_curr))
        if ref_is_const and curr_is_const:
            if np.isclose(clean_ref[0], clean_curr[0]):
                stat, p_val = 0.0, 1.0
            else:
                stat, p_val = 1.0, 0.0
        else:
            res = stats.ks_2samp(clean_ref, clean_curr, alternative=self.alternative)
            stat = float(res.statistic)
            p_val = float(res.pvalue)

        drift_detected = p_val < self.threshold
        severity = self.determine_severity_from_pvalue(
            p_val, alpha_warning=self.threshold, alpha_critical=self.critical_threshold
        )

        return MetricResult(
            feature_name=feature_name,
            metric_name=self.metric_name,
            statistic_value=stat,
            p_value=p_val,
            drift_detected=drift_detected,
            severity=severity,
            threshold=self.threshold,
            details={
                "statistic": stat,
                "p_value": p_val,
                "n_reference": int(clean_ref.size),
                "n_current": int(clean_curr.size),
            },
        )


class PSIEvaluator(BaseDriftMetric):
    """Population Stability Index (PSI) evaluator.

    Measures population shift between reference and current samples using binned
    proportions and symmetric logarithmic divergence:
        PSI = sum((Actual_i - Expected_i) * ln((Actual_i + eps) / (Expected_i + eps)))
    """

    def __init__(
        self,
        threshold: float = 0.10,
        critical_threshold: float = 0.25,
        n_bins: int = 10,
        binning_strategy: str = "quantile",
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__(threshold=threshold, critical_threshold=critical_threshold)
        self.n_bins = n_bins
        self.binning_strategy = binning_strategy
        self.epsilon = epsilon

    @property
    def metric_name(self) -> str:
        return "psi"

    def calculate(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        feature_name: str = "",
    ) -> MetricResult:
        clean_ref = clean_numeric_array(reference)
        clean_curr = clean_numeric_array(current)

        if clean_ref.size == 0 or clean_curr.size == 0:
            return MetricResult(
                feature_name=feature_name,
                metric_name=self.metric_name,
                statistic_value=0.0,
                p_value=None,
                drift_detected=False,
                severity=SeverityLevel.NONE,
                threshold=self.threshold,
                details={"error": "Empty numeric sample"},
            )

        ref_prop, curr_prop, edges = compute_binned_proportions(
            clean_ref,
            clean_curr,
            n_bins=self.n_bins,
            binning_strategy=self.binning_strategy,
        )

        # Vectorized PSI computation with epsilon smoothing
        eps = self.epsilon
        psi_contributions = (curr_prop - ref_prop) * np.log((curr_prop + eps) / (ref_prop + eps))
        psi_value = float(np.sum(psi_contributions))

        # Handle potential small negative floating point artifacts
        psi_value = max(0.0, psi_value)

        drift_detected = psi_value >= self.threshold
        if psi_value < self.threshold:
            severity = SeverityLevel.NONE
        elif psi_value < self.threshold * 1.5:
            severity = SeverityLevel.LOW
        elif psi_value < self.critical_threshold:
            severity = SeverityLevel.MEDIUM
        elif psi_value < self.critical_threshold * 2.0:
            severity = SeverityLevel.HIGH
        else:
            severity = SeverityLevel.CRITICAL

        return MetricResult(
            feature_name=feature_name,
            metric_name=self.metric_name,
            statistic_value=psi_value,
            p_value=None,
            drift_detected=drift_detected,
            severity=severity,
            threshold=self.threshold,
            details={
                "psi": psi_value,
                "n_bins": len(edges) - 1,
                "bin_edges": edges.tolist(),
                "reference_proportions": ref_prop.tolist(),
                "current_proportions": curr_prop.tolist(),
            },
        )


class WassersteinEvaluator(BaseDriftMetric):
    """Wasserstein Distance (Earth Mover's Distance) evaluator.

    Calculates the 1st Wasserstein metric between 1D distributions, with optional
    scale normalization by the interquartile range (IQR) to provide unit-invariant
    drift estimation.
    """

    def __init__(
        self,
        threshold: float = 0.10,
        critical_threshold: float = 0.25,
        normalize: bool = True,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__(threshold=threshold, critical_threshold=critical_threshold)
        self.normalize = normalize
        self.epsilon = epsilon

    @property
    def metric_name(self) -> str:
        return "wasserstein"

    def calculate(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        feature_name: str = "",
    ) -> MetricResult:
        clean_ref = clean_numeric_array(reference)
        clean_curr = clean_numeric_array(current)

        if clean_ref.size == 0 or clean_curr.size == 0:
            return MetricResult(
                feature_name=feature_name,
                metric_name=self.metric_name,
                statistic_value=0.0,
                p_value=None,
                drift_detected=False,
                severity=SeverityLevel.NONE,
                threshold=self.threshold,
                details={"error": "Empty numeric sample"},
            )

        raw_distance = float(stats.wasserstein_distance(clean_ref, clean_curr))

        scale = 1.0
        if self.normalize:
            q75, q25 = np.percentile(clean_ref, [75, 25])
            iqr = float(q75 - q25)
            if iqr > self.epsilon:
                scale = iqr
            else:
                std = float(np.std(clean_ref))
                scale = std if std > self.epsilon else 1.0

        normalized_distance = raw_distance / scale
        drift_detected = normalized_distance >= self.threshold
        severity = self.determine_severity_from_statistic(
            normalized_distance, self.threshold, self.critical_threshold
        )

        return MetricResult(
            feature_name=feature_name,
            metric_name=self.metric_name,
            statistic_value=normalized_distance,
            p_value=None,
            drift_detected=drift_detected,
            severity=severity,
            threshold=self.threshold,
            details={
                "raw_distance": raw_distance,
                "normalized_distance": normalized_distance,
                "scale_factor": scale,
            },
        )


class MeanStdShiftEvaluator(BaseDriftMetric):
    """Evaluates relative mean shift and variance change between datasets."""

    def __init__(
        self,
        mean_threshold: float = 0.20,
        std_threshold: float = 0.30,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__(threshold=mean_threshold, critical_threshold=mean_threshold * 2.0)
        self.std_threshold = std_threshold
        self.epsilon = epsilon

    @property
    def metric_name(self) -> str:
        return "mean_std_shift"

    def calculate(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        feature_name: str = "",
    ) -> MetricResult:
        clean_ref = clean_numeric_array(reference)
        clean_curr = clean_numeric_array(current)

        if clean_ref.size == 0 or clean_curr.size == 0:
            return MetricResult(
                feature_name=feature_name,
                metric_name=self.metric_name,
                statistic_value=0.0,
                p_value=None,
                drift_detected=False,
                severity=SeverityLevel.NONE,
                threshold=self.threshold,
                details={"error": "Empty numeric sample"},
            )

        ref_mean, ref_std = float(np.mean(clean_ref)), float(np.std(clean_ref))
        curr_mean, curr_std = float(np.mean(clean_curr)), float(np.std(clean_curr))

        rel_mean_shift = abs(curr_mean - ref_mean) / (ref_std + self.epsilon)
        rel_std_shift = abs(curr_std - ref_std) / (ref_std + self.epsilon)

        drift_detected = (rel_mean_shift >= self.threshold) or (rel_std_shift >= self.std_threshold)
        severity = self.determine_severity_from_statistic(
            rel_mean_shift, self.threshold, self.critical_threshold
        )

        return MetricResult(
            feature_name=feature_name,
            metric_name=self.metric_name,
            statistic_value=rel_mean_shift,
            p_value=None,
            drift_detected=drift_detected,
            severity=severity,
            threshold=self.threshold,
            details={
                "reference_mean": ref_mean,
                "current_mean": curr_mean,
                "reference_std": ref_std,
                "current_std": curr_std,
                "relative_mean_shift": rel_mean_shift,
                "relative_std_shift": rel_std_shift,
            },
        )
