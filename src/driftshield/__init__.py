"""DriftShield: Production-Grade Tabular Drift Detection & Model Monitoring Framework."""

from __future__ import annotations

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
from driftshield.metrics.base import BaseDriftMetric
from driftshield.metrics.categorical import (
    CategoricalPSIEvaluator,
    ChiSquareEvaluator,
    JensenShannonEvaluator,
)
from driftshield.metrics.multivariate import MMDEvaluator
from driftshield.metrics.numerical import (
    KSTestEvaluator,
    MeanStdShiftEvaluator,
    PSIEvaluator,
    WassersteinEvaluator,
)
from driftshield.monitors.continuous import (
    AlertRecord,
    ContinuousModelMonitor,
    MonitoringObservation,
)
from driftshield.profilers.tabular import (
    DriftDetector,
    TabularDriftProfiler,
)
from driftshield.reporting.json_reporter import JSONReporter
from driftshield.reporting.markdown import MarkdownReporter

__version__ = "1.0.0"

__all__ = [
    "AlertRecord",
    "BaseDriftMetric",
    "CategoricalPSIEvaluator",
    "ChiSquareEvaluator",
    "ConfigurationError",
    "ContinuousModelMonitor",
    "DataProfile",
    "DataValidationError",
    "DriftDetector",
    "DriftReport",
    "DriftShieldError",
    "FeatureSummary",
    "JSONReporter",
    "JensenShannonEvaluator",
    "KSTestEvaluator",
    "MMDEvaluator",
    "MarkdownReporter",
    "MeanStdShiftEvaluator",
    "MetricCalculationError",
    "MetricResult",
    "MonitoringObservation",
    "PSIEvaluator",
    "SeverityLevel",
    "TabularDriftProfiler",
    "WassersteinEvaluator",
    "__version__",
]
