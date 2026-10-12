"""Core data structures and algorithms for DriftShield."""

from driftshield.core.binning import (
    compute_binned_proportions,
    compute_equal_width_bins,
    compute_quantile_bins,
)
from driftshield.core.exceptions import (
    ConfigurationError,
    DataValidationError,
    DriftShieldError,
    MetricCalculationError,
)
from driftshield.core.models import (
    DataProfile,
    DriftReport,
    FeatureSummary,
    MetricResult,
    SeverityLevel,
)

__all__ = [
    "ConfigurationError",
    "DataProfile",
    "DataValidationError",
    "DriftReport",
    "DriftShieldError",
    "FeatureSummary",
    "MetricCalculationError",
    "MetricResult",
    "SeverityLevel",
    "compute_binned_proportions",
    "compute_equal_width_bins",
    "compute_quantile_bins",
]
