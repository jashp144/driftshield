"""Abstract base metric definition for distribution drift estimators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from driftshield.core.models import MetricResult, SeverityLevel


class BaseDriftMetric(ABC):
    """Abstract base class for all statistical drift evaluators."""

    def __init__(
        self,
        threshold: float = 0.05,
        critical_threshold: float = 0.25,
        **kwargs: Any,
    ) -> None:
        self.threshold = threshold
        self.critical_threshold = critical_threshold
        self.params = kwargs

    @property
    @abstractmethod
    def metric_name(self) -> str:
        """Name of the statistical test or metric."""

    @abstractmethod
    def calculate(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        feature_name: str = "",
    ) -> MetricResult:
        """Compute the statistical metric and return a MetricResult."""

    def determine_severity_from_statistic(
        self,
        value: float,
        warning_thresh: float,
        critical_thresh: float,
    ) -> SeverityLevel:
        """Helper to determine severity when higher statistic value indicates greater drift."""
        if value < warning_thresh:
            return SeverityLevel.NONE
        if value < warning_thresh * 1.5:
            return SeverityLevel.LOW
        if value < critical_thresh:
            return SeverityLevel.MEDIUM
        if value < critical_thresh * 2.0:
            return SeverityLevel.HIGH
        return SeverityLevel.CRITICAL

    def determine_severity_from_pvalue(
        self,
        p_value: float,
        alpha_warning: float = 0.05,
        alpha_critical: float = 0.01,
    ) -> SeverityLevel:
        """Helper to determine severity when lower p-value indicates stronger drift evidence."""
        if p_value >= alpha_warning:
            return SeverityLevel.NONE
        if p_value >= alpha_critical:
            return SeverityLevel.MEDIUM
        if p_value >= 0.001:
            return SeverityLevel.HIGH
        return SeverityLevel.CRITICAL
