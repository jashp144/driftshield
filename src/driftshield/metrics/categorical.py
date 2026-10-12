"""Categorical distribution drift evaluators."""

from __future__ import annotations

import numpy as np
from scipy import stats

from driftshield.core.models import MetricResult, SeverityLevel
from driftshield.metrics.base import BaseDriftMetric
from driftshield.utils.validation import align_categorical_distributions


class ChiSquareEvaluator(BaseDriftMetric):
    """Chi-Square test of homogeneity for categorical distributions.

    Evaluates the null hypothesis that reference and current categorical samples
    originate from the identical underlying discrete distribution.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        critical_alpha: float = 0.01,
        min_expected_count: float = 5.0,
    ) -> None:
        super().__init__(threshold=alpha, critical_threshold=critical_alpha)
        self.min_expected_count = min_expected_count

    @property
    def metric_name(self) -> str:
        return "chi_square"

    def calculate(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        feature_name: str = "",
    ) -> MetricResult:
        p_ref, q_curr, categories = align_categorical_distributions(reference, current)

        n_ref = len(reference)
        n_curr = len(current)

        if n_ref == 0 or n_curr == 0 or len(categories) <= 1:
            return MetricResult(
                feature_name=feature_name,
                metric_name=self.metric_name,
                statistic_value=0.0,
                p_value=1.0,
                drift_detected=False,
                severity=SeverityLevel.NONE,
                threshold=self.threshold,
                details={"categories": categories},
            )

        # Build 2 x K contingency table of raw counts
        counts_ref = np.round(p_ref * n_ref).astype(int)
        counts_curr = np.round(q_curr * n_curr).astype(int)

        contingency_table = np.vstack([counts_ref, counts_curr])

        # Ensure all columns have non-zero total count
        col_sums = contingency_table.sum(axis=0)
        valid_cols = col_sums > 0
        if not np.any(valid_cols) or np.count_nonzero(valid_cols) < 2:
            return MetricResult(
                feature_name=feature_name,
                metric_name=self.metric_name,
                statistic_value=0.0,
                p_value=1.0,
                drift_detected=False,
                severity=SeverityLevel.NONE,
                threshold=self.threshold,
                details={"categories": categories},
            )

        filtered_table = contingency_table[:, valid_cols]
        chi2_res = stats.chi2_contingency(filtered_table)
        stat = float(chi2_res.statistic)
        p_val = float(chi2_res.pvalue)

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
                "dof": int(chi2_res.dof),
                "categories": categories,
            },
        )


class JensenShannonEvaluator(BaseDriftMetric):
    """Jensen-Shannon Divergence and Distance for categorical distributions.

    Computes the symmetrized, smoothed divergence between discrete distributions:
        M = 0.5 * (P + Q)
        JSD(P || Q) = 0.5 * D_KL(P || M) + 0.5 * D_KL(Q || M)
        JSD_distance = sqrt(JSD)
    """

    def __init__(
        self,
        threshold: float = 0.10,
        critical_threshold: float = 0.25,
        epsilon: float = 1e-12,
    ) -> None:
        super().__init__(threshold=threshold, critical_threshold=critical_threshold)
        self.epsilon = epsilon

    @property
    def metric_name(self) -> str:
        return "jensen_shannon"

    def calculate(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        feature_name: str = "",
    ) -> MetricResult:
        p_ref, q_curr, categories = align_categorical_distributions(reference, current)

        p = np.clip(p_ref, self.epsilon, 1.0)
        p /= np.sum(p)
        q = np.clip(q_curr, self.epsilon, 1.0)
        q /= np.sum(q)

        m = 0.5 * (p + q)

        kl_pm = np.sum(p * np.log(p / m))
        kl_qm = np.sum(q * np.log(q / m))

        jsd = max(0.0, 0.5 * float(kl_pm + kl_qm))
        js_distance = float(np.sqrt(jsd))

        drift_detected = js_distance >= self.threshold
        severity = self.determine_severity_from_statistic(
            js_distance, self.threshold, self.critical_threshold
        )

        return MetricResult(
            feature_name=feature_name,
            metric_name=self.metric_name,
            statistic_value=js_distance,
            p_value=None,
            drift_detected=drift_detected,
            severity=severity,
            threshold=self.threshold,
            details={
                "js_divergence": jsd,
                "js_distance": js_distance,
                "categories": categories,
            },
        )


class CategoricalPSIEvaluator(BaseDriftMetric):
    """Population Stability Index for categorical features."""

    def __init__(
        self,
        threshold: float = 0.10,
        critical_threshold: float = 0.25,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__(threshold=threshold, critical_threshold=critical_threshold)
        self.epsilon = epsilon

    @property
    def metric_name(self) -> str:
        return "categorical_psi"

    def calculate(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        feature_name: str = "",
    ) -> MetricResult:
        p_ref, q_curr, categories = align_categorical_distributions(reference, current)

        eps = self.epsilon
        psi_contributions = (q_curr - p_ref) * np.log((q_curr + eps) / (p_ref + eps))
        psi_value = float(np.sum(psi_contributions))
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
                "categories": categories,
                "reference_proportions": p_ref.tolist(),
                "current_proportions": q_curr.tolist(),
            },
        )
