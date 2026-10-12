"""Tabular data drift profiler and detector."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from driftshield.core.exceptions import DataValidationError
from driftshield.core.models import (
    DataProfile,
    DriftReport,
    FeatureSummary,
    MetricResult,
    SeverityLevel,
)
from driftshield.metrics.base import BaseDriftMetric
from driftshield.metrics.categorical import (
    CategoricalPSIEvaluator,
    ChiSquareEvaluator,
    JensenShannonEvaluator,
)
from driftshield.metrics.multivariate import MMDEvaluator
from driftshield.metrics.numerical import (
    KSTestEvaluator,
    PSIEvaluator,
    WassersteinEvaluator,
)
from driftshield.utils.validation import clean_numeric_array, validate_dataframe


def profile_feature(series: pd.Series, is_categorical: bool) -> FeatureSummary:
    """Compute statistical profile and summary metrics for a single feature."""
    name = str(series.name)
    n_total = len(series)
    missing_count = int(series.isna().sum())
    missing_ratio = float(missing_count / max(n_total, 1))
    distinct_count = int(series.nunique(dropna=True))

    if is_categorical:
        clean = series.dropna().astype(str)
        if len(clean) > 0:
            val_counts = clean.value_counts(normalize=True).head(10).to_dict()
            cat_freqs = {str(k): float(v) for k, v in val_counts.items()}
        else:
            cat_freqs = {}

        return FeatureSummary(
            feature_name=name,
            dtype="categorical",
            count=n_total,
            missing_count=missing_count,
            missing_ratio=missing_ratio,
            distinct_count=distinct_count,
            category_frequencies=cat_freqs,
        )

    clean_num = clean_numeric_array(series)
    if clean_num.size > 0:
        mean_val = float(np.mean(clean_num))
        std_val = float(np.std(clean_num))
        min_val = float(np.min(clean_num))
        max_val = float(np.max(clean_num))
        q_keys = ["0.05", "0.25", "0.50", "0.75", "0.95"]
        q_vals = np.quantile(clean_num, [0.05, 0.25, 0.50, 0.75, 0.95])
        quantiles = dict(zip(q_keys, [float(v) for v in q_vals], strict=False))
    else:
        mean_val, std_val, min_val, max_val = None, None, None, None
        quantiles = {}

    return FeatureSummary(
        feature_name=name,
        dtype="numerical",
        count=n_total,
        missing_count=missing_count,
        missing_ratio=missing_ratio,
        distinct_count=distinct_count,
        mean=mean_val,
        std=std_val,
        min=min_val,
        max=max_val,
        quantiles=quantiles,
    )


def profile_dataframe(df: pd.DataFrame, categorical_cols: set[str]) -> DataProfile:
    """Generate DataProfile containing feature summaries for all columns in DataFrame."""
    features = {}
    for col in df.columns:
        is_cat = col in categorical_cols
        features[col] = profile_feature(df[col], is_categorical=is_cat)

    return DataProfile(n_rows=len(df), n_columns=len(df.columns), features=features)


class TabularDriftProfiler:
    """Comprehensive tabular drift profiler analyzing distribution stability across features."""

    def __init__(
        self,
        features: list[str] | None = None,
        categorical_features: list[str] | None = None,
        drift_share_threshold: float = 0.30,
        numerical_metrics: list[BaseDriftMetric] | None = None,
        categorical_metrics: list[BaseDriftMetric] | None = None,
        multivariate_evaluator: MMDEvaluator | None = None,
        evaluate_multivariate: bool = False,
    ) -> None:
        self.features = features
        self.categorical_features = categorical_features or []
        self.drift_share_threshold = drift_share_threshold

        self.numerical_metrics = (
            numerical_metrics
            if numerical_metrics is not None
            else [
                KSTestEvaluator(alpha=0.05),
                PSIEvaluator(threshold=0.10, critical_threshold=0.25),
                WassersteinEvaluator(threshold=0.10),
            ]
        )

        self.categorical_metrics = (
            categorical_metrics
            if categorical_metrics is not None
            else [
                ChiSquareEvaluator(alpha=0.05),
                JensenShannonEvaluator(threshold=0.10),
                CategoricalPSIEvaluator(threshold=0.10),
            ]
        )

        self.evaluate_multivariate = evaluate_multivariate
        self.multivariate_evaluator = (
            multivariate_evaluator
            if multivariate_evaluator is not None
            else (MMDEvaluator() if evaluate_multivariate else None)
        )

    def _infer_feature_types(
        self, df: pd.DataFrame, target_features: list[str]
    ) -> tuple[list[str], list[str]]:
        """Separate target features into numerical and categorical lists."""
        manual_cat = set(self.categorical_features)
        num_cols: list[str] = []
        cat_cols: list[str] = []

        for col in target_features:
            if col in manual_cat:
                cat_cols.append(col)
                continue

            dtype = df[col].dtype
            if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
                # If numeric with very low distinct values (<= 2) and small integer range, could be binary flag
                num_cols.append(col)
            else:
                cat_cols.append(col)

        return num_cols, cat_cols

    def compute_drift(
        self,
        reference_data: Any,
        current_data: Any,
    ) -> DriftReport:
        """Evaluate dataset distribution shift between reference and current batches."""
        ref_df = validate_dataframe(reference_data, min_rows=1, name="reference_data")
        curr_df = validate_dataframe(current_data, min_rows=1, name="current_data")

        # Determine target feature list
        if self.features is not None:
            missing_ref = [c for c in self.features if c not in ref_df.columns]
            missing_curr = [c for c in self.features if c not in curr_df.columns]
            if missing_ref or missing_curr:
                raise DataValidationError(
                    f"Specified features missing from datasets: ref={missing_ref}, curr={missing_curr}"
                )
            target_cols = list(self.features)
        else:
            shared = [c for c in ref_df.columns if c in curr_df.columns]
            if not shared:
                raise DataValidationError(
                    "Reference and Current datasets have no overlapping columns."
                )
            target_cols = shared

        num_cols, cat_cols = self._infer_feature_types(ref_df, target_cols)
        all_cat_set = set(cat_cols)

        ref_profile = profile_dataframe(ref_df[target_cols], all_cat_set)
        curr_profile = profile_dataframe(curr_df[target_cols], all_cat_set)

        all_results: list[MetricResult] = []
        feature_results: dict[str, list[MetricResult]] = {}
        drifted_features_set: set[str] = set()

        # Evaluate numerical features
        for col in num_cols:
            ref_vals = ref_df[col].to_numpy()
            curr_vals = curr_df[col].to_numpy()
            col_metrics: list[MetricResult] = []

            for metric in self.numerical_metrics:
                res = metric.calculate(ref_vals, curr_vals, feature_name=col)
                col_metrics.append(res)
                all_results.append(res)
                if res.drift_detected:
                    drifted_features_set.add(col)

            feature_results[col] = col_metrics

        # Evaluate categorical features
        for col in cat_cols:
            ref_vals = ref_df[col].to_numpy()
            curr_vals = curr_df[col].to_numpy()
            col_metrics = []

            for metric in self.categorical_metrics:
                res = metric.calculate(ref_vals, curr_vals, feature_name=col)
                col_metrics.append(res)
                all_results.append(res)
                if res.drift_detected:
                    drifted_features_set.add(col)

            feature_results[col] = col_metrics

        # Optional multivariate MMD
        multi_result: MetricResult | None = None
        if self.evaluate_multivariate and len(num_cols) >= 2 and self.multivariate_evaluator:
            ref_matrix = ref_df[num_cols].to_numpy(dtype=float)
            curr_matrix = curr_df[num_cols].to_numpy(dtype=float)
            multi_result = self.multivariate_evaluator.calculate(
                ref_matrix, curr_matrix, feature_name="__multivariate__"
            )
            all_results.append(multi_result)

        drifted_features = sorted(drifted_features_set)
        total_features = max(len(target_cols), 1)
        drift_share = float(len(drifted_features) / total_features)

        has_critical = any(m.severity == SeverityLevel.CRITICAL for m in all_results)
        has_drift = (drift_share >= self.drift_share_threshold) or has_critical
        if multi_result and multi_result.drift_detected:
            has_drift = True

        return DriftReport(
            reference_rows=len(ref_df),
            current_rows=len(curr_df),
            metrics=all_results,
            feature_metrics=feature_results,
            has_drift=has_drift,
            has_critical_drift=has_critical,
            drifted_features=drifted_features,
            drift_share=drift_share,
            reference_profile=ref_profile,
            current_profile=curr_profile,
            multivariate_metric=multi_result,
        )


class DriftDetector(TabularDriftProfiler):
    """High-level DriftDetector matching the primary interface contract.

    Example:
        >>> detector = DriftDetector(features=["age", "income"])
        >>> report = detector.compute_drift(reference_df, current_df)
        >>> assert report.has_drift in (True, False)
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
