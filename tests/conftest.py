"""Pytest global configuration, deterministic seeds, and dataset fixtures."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def set_deterministic_seed() -> None:
    """Ensure all tests execute with deterministic random seeds."""
    np.random.seed(42)
    random.seed(42)


@pytest.fixture
def synthetic_baseline_data() -> pd.DataFrame:
    """Standard synthetic baseline tabular dataset."""
    rng = np.random.default_rng(42)
    n = 1000
    return pd.DataFrame(
        {
            "num_normal": rng.normal(loc=10.0, scale=2.0, size=n),
            "num_uniform": rng.uniform(low=0.0, high=100.0, size=n),
            "num_exponential": rng.exponential(scale=5.0, size=n),
            "cat_platform": rng.choice(["ios", "android", "web"], p=[0.5, 0.4, 0.1], size=n),
            "cat_region": rng.choice(["NA", "EU", "APAC"], p=[0.4, 0.35, 0.25], size=n),
        }
    )


@pytest.fixture
def synthetic_identical_target(synthetic_baseline_data: pd.DataFrame) -> pd.DataFrame:
    """Synthetic dataset drawn from the identical distribution as baseline."""
    rng = np.random.default_rng(100)
    n = 1000
    return pd.DataFrame(
        {
            "num_normal": rng.normal(loc=10.0, scale=2.0, size=n),
            "num_uniform": rng.uniform(low=0.0, high=100.0, size=n),
            "num_exponential": rng.exponential(scale=5.0, size=n),
            "cat_platform": rng.choice(["ios", "android", "web"], p=[0.5, 0.4, 0.1], size=n),
            "cat_region": rng.choice(["NA", "EU", "APAC"], p=[0.4, 0.35, 0.25], size=n),
        }
    )


@pytest.fixture
def synthetic_drifted_target() -> pd.DataFrame:
    """Synthetic dataset with substantial covariate shifts and categorical distribution changes."""
    rng = np.random.default_rng(999)
    n = 1000
    return pd.DataFrame(
        {
            "num_normal": rng.normal(loc=15.0, scale=4.0, size=n),  # Mean + std shift
            "num_uniform": rng.uniform(low=50.0, high=150.0, size=n),  # Domain shift
            "num_exponential": rng.exponential(scale=15.0, size=n),  # Scale shift
            "cat_platform": rng.choice(
                ["ios", "android", "web"], p=[0.1, 0.2, 0.7], size=n
            ),  # Skew
            "cat_region": rng.choice(
                ["NA", "EU", "APAC", "LATAM"], p=[0.1, 0.1, 0.2, 0.6], size=n
            ),  # Unseen cat
        }
    )
