"""Multivariate distribution drift evaluators."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from driftshield.core.models import MetricResult, SeverityLevel
from driftshield.metrics.base import BaseDriftMetric


def rbf_kernel(x: np.ndarray, y: np.ndarray, gamma: float) -> np.ndarray:
    """Compute Gaussian Radial Basis Function (RBF) kernel matrix: exp(-gamma * ||x - y||^2)."""
    dists_sq = cdist(x, y, metric="sqeuclidean")
    return np.exp(-gamma * dists_sq)


def estimate_rbf_gamma(x: np.ndarray, y: np.ndarray, max_samples: int = 500) -> float:
    """Estimate gamma parameter using median heuristic on pairwise Euclidean distances."""
    combined = np.vstack([x, y])
    if len(combined) > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(combined), size=max_samples, replace=False)
        sample = combined[idx]
    else:
        sample = combined

    pdist_sq = cdist(sample, sample, metric="sqeuclidean")
    # Take upper triangle non-zero values
    triu_indices = np.triu_indices(len(sample), k=1)
    distances_sq = pdist_sq[triu_indices]

    if distances_sq.size == 0:
        return 1.0

    med_sq = float(np.median(distances_sq))
    if med_sq > 1e-8:
        return 1.0 / (2.0 * med_sq)
    return 1.0


class MMDEvaluator(BaseDriftMetric):
    """Maximum Mean Discrepancy (MMD) evaluator with Gaussian RBF kernel.

    Performs a kernel two-sample test in a Reproducing Kernel Hilbert Space (RKHS)
    to detect complex multivariate distribution shifts (mean, covariance, higher moments).
    Computes an unbiased MMD^2 estimator and an exact non-parametric permutation p-value.
    """

    def __init__(
        self,
        threshold: float = 0.05,
        critical_threshold: float = 0.15,
        gamma: float | None = None,
        n_permutations: int = 100,
        random_state: int = 42,
    ) -> None:
        super().__init__(threshold=threshold, critical_threshold=critical_threshold)
        self.gamma = gamma
        self.n_permutations = n_permutations
        self.random_state = random_state

    @property
    def metric_name(self) -> str:
        return "mmd"

    def _prepare_arrays(
        self, reference: np.ndarray, current: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ensure inputs are 2D float64 arrays with finite values."""
        ref = np.asarray(reference, dtype=np.float64)
        curr = np.asarray(current, dtype=np.float64)

        if ref.ndim == 1:
            ref = ref.reshape(-1, 1)
        if curr.ndim == 1:
            curr = curr.reshape(-1, 1)

        ref_mask = np.all(np.isfinite(ref), axis=1)
        curr_mask = np.all(np.isfinite(curr), axis=1)

        clean_ref = ref[ref_mask]
        clean_curr = curr[curr_mask]
        return clean_ref, clean_curr

    def _compute_unbiased_mmd2(self, k_xx: np.ndarray, k_yy: np.ndarray, k_xy: np.ndarray) -> float:
        """Compute unbiased MMD^2 estimator."""
        m = k_xx.shape[0]
        n = k_yy.shape[0]

        if m < 2 or n < 2:
            return 0.0

        # Zero out diagonal self-similarity for unbiased terms
        np.fill_diagonal(k_xx, 0.0)
        np.fill_diagonal(k_yy, 0.0)

        sum_kxx = np.sum(k_xx)
        sum_kyy = np.sum(k_yy)
        sum_kxy = np.sum(k_xy)

        term_xx = sum_kxx / (m * (m - 1))
        term_yy = sum_kyy / (n * (n - 1))
        term_xy = 2.0 * sum_kxy / (m * n)

        mmd2 = term_xx + term_yy - term_xy
        return float(mmd2)

    def calculate(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        feature_name: str = "multivariate",
    ) -> MetricResult:
        clean_ref, clean_curr = self._prepare_arrays(reference, current)

        m = len(clean_ref)
        n = len(clean_curr)

        if m < 2 or n < 2:
            return MetricResult(
                feature_name=feature_name,
                metric_name=self.metric_name,
                statistic_value=0.0,
                p_value=1.0,
                drift_detected=False,
                severity=SeverityLevel.NONE,
                threshold=self.threshold,
                details={"error": "Insufficient samples for MMD calculation"},
            )

        gamma = self.gamma
        if gamma is None:
            gamma = estimate_rbf_gamma(clean_ref, clean_curr)

        k_xx = rbf_kernel(clean_ref, clean_ref, gamma)
        k_yy = rbf_kernel(clean_curr, clean_curr, gamma)
        k_xy = rbf_kernel(clean_ref, clean_curr, gamma)

        mmd2 = self._compute_unbiased_mmd2(k_xx.copy(), k_yy.copy(), k_xy.copy())
        mmd_distance = float(np.sqrt(max(0.0, mmd2)))

        p_val: float | None = None
        if self.n_permutations > 0:
            pooled = np.vstack([clean_ref, clean_curr])
            total_n = m + n
            k_pooled = rbf_kernel(pooled, pooled, gamma)
            rng = np.random.default_rng(self.random_state)

            exceed_count = 0
            for _ in range(self.n_permutations):
                perm = rng.permutation(total_n)
                idx_x = perm[:m]
                idx_y = perm[m:]

                perm_kxx = k_pooled[np.ix_(idx_x, idx_x)].copy()
                perm_kyy = k_pooled[np.ix_(idx_y, idx_y)].copy()
                perm_kxy = k_pooled[np.ix_(idx_x, idx_y)].copy()

                perm_mmd2 = self._compute_unbiased_mmd2(perm_kxx, perm_kyy, perm_kxy)
                if perm_mmd2 >= mmd2:
                    exceed_count += 1

            p_val = (exceed_count + 1) / (self.n_permutations + 1)

        # Drift decision: based on p-value if available, else statistic threshold
        if p_val is not None:
            drift_detected = (p_val < 0.05) or (mmd_distance >= self.threshold)
            severity = self.determine_severity_from_pvalue(p_val)
        else:
            drift_detected = mmd_distance >= self.threshold
            severity = self.determine_severity_from_statistic(
                mmd_distance, self.threshold, self.critical_threshold
            )

        return MetricResult(
            feature_name=feature_name,
            metric_name=self.metric_name,
            statistic_value=mmd_distance,
            p_value=p_val,
            drift_detected=drift_detected,
            severity=severity,
            threshold=self.threshold,
            details={
                "mmd_distance": mmd_distance,
                "mmd2": mmd2,
                "gamma": gamma,
                "n_reference": m,
                "n_current": n,
                "n_permutations": self.n_permutations,
            },
        )
