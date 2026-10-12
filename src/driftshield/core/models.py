"""Core data models and schemas for DriftShield."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SeverityLevel(str, Enum):
    """Categorical severity classification for detected distribution drift."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class MetricResult(BaseModel):
    """Result of a statistical drift evaluation on a single feature or dataset."""

    feature_name: str
    metric_name: str
    statistic_value: float
    p_value: float | None = None
    drift_detected: bool
    severity: SeverityLevel = SeverityLevel.NONE
    threshold: float
    details: dict[str, Any] = Field(default_factory=dict)


class FeatureSummary(BaseModel):
    """Statistical summary profile of an individual tabular feature."""

    feature_name: str
    dtype: str
    count: int
    missing_count: int
    missing_ratio: float
    distinct_count: int
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None
    quantiles: dict[str, float] = Field(default_factory=dict)
    category_frequencies: dict[str, float] = Field(default_factory=dict)


class DataProfile(BaseModel):
    """Dataset-level schema and statistical profile."""

    n_rows: int
    n_columns: int
    features: dict[str, FeatureSummary] = Field(default_factory=dict)


class DriftReport(BaseModel):
    """Consolidated drift report comparing reference and current distributions."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    reference_rows: int = 0
    current_rows: int = 0
    metrics: list[MetricResult] = Field(default_factory=list)
    feature_metrics: dict[str, list[MetricResult]] = Field(default_factory=dict)
    has_drift: bool = False
    has_critical_drift: bool = False
    drifted_features: list[str] = Field(default_factory=list)
    drift_share: float = 0.0
    reference_profile: DataProfile | None = None
    current_profile: DataProfile | None = None
    multivariate_metric: MetricResult | None = None

    def get_feature_metrics(self, feature_name: str) -> list[MetricResult]:
        """Return all metric results evaluated for a specific feature."""
        return self.feature_metrics.get(feature_name, [])

    def is_feature_drifted(self, feature_name: str) -> bool:
        """Return True if any metric on this feature flagged drift."""
        return feature_name in self.drifted_features

    def to_dict(self) -> dict[str, Any]:
        """Convert the report to a dictionary representation."""
        return self.model_dump(mode="json")

    def to_json(self, indent: int = 2) -> str:
        """Serialize the report to formatted JSON."""
        return self.model_dump_json(indent=indent)

    def to_markdown(self) -> str:
        """Render the drift report as a Markdown document."""
        from driftshield.reporting.markdown import MarkdownReporter

        return MarkdownReporter().render(self)
