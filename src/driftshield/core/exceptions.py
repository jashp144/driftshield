"""Domain exceptions for DriftShield."""

from __future__ import annotations


class DriftShieldError(Exception):
    """Base exception for all driftshield errors."""


class DataValidationError(DriftShieldError):
    """Raised when input datasets fail validation checks (e.g. empty or mismatched columns)."""


class MetricCalculationError(DriftShieldError):
    """Raised when a statistical metric calculation encounters a numerical error."""


class ConfigurationError(DriftShieldError):
    """Raised when an invalid configuration or threshold is supplied."""
