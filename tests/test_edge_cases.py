"""Unit tests for edge cases, malformed data, and fault tolerance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from driftshield.core.exceptions import DataValidationError
from driftshield.profilers.tabular import DriftDetector
from driftshield.utils.validation import (
    align_categorical_distributions,
    clean_numeric_array,
    validate_dataframe,
)


@pytest.mark.unit
class TestEdgeCases:
    def test_empty_dataframe_raises(self) -> None:
        empty_df = pd.DataFrame()
        detector = DriftDetector()
        with pytest.raises(DataValidationError, match="must contain at least 1 rows"):
            detector.compute_drift(empty_df, empty_df)

    def test_no_shared_columns_raises(self) -> None:
        df1 = pd.DataFrame({"col_a": [1, 2, 3]})
        df2 = pd.DataFrame({"col_b": [4, 5, 6]})
        detector = DriftDetector()
        with pytest.raises(DataValidationError, match="no overlapping columns"):
            detector.compute_drift(df1, df2)

    def test_all_nan_column_handling(self) -> None:
        df1 = pd.DataFrame({"feat": [np.nan, np.nan, np.nan]})
        df2 = pd.DataFrame({"feat": [np.nan, np.nan, np.nan]})
        detector = DriftDetector()
        report = detector.compute_drift(df1, df2)
        assert not report.has_drift

    def test_infinite_values_filtering(self) -> None:
        data_with_inf = np.array([1.0, 2.0, np.inf, -np.inf, 3.0, np.nan])
        cleaned = clean_numeric_array(data_with_inf)
        assert len(cleaned) == 3
        assert np.all(np.isfinite(cleaned))

    def test_align_categorical_empty_arrays(self) -> None:
        p, q, cats = align_categorical_distributions(np.array([]), np.array([]))
        assert len(p) == 1
        assert len(q) == 1
        assert cats == ["empty"]

    def test_invalid_dataframe_type(self) -> None:
        with pytest.raises(DataValidationError):
            validate_dataframe("not_a_dataframe")

    def test_single_row_profiling(self) -> None:
        df1 = pd.DataFrame({"col": [42.0]})
        df2 = pd.DataFrame({"col": [42.0]})
        detector = DriftDetector()
        report = detector.compute_drift(df1, df2)
        assert not report.has_drift
