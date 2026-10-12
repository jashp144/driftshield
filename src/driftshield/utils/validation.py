"""Data validation, cleansing, and normalization utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from driftshield.core.exceptions import DataValidationError


def validate_dataframe(
    df: Any,
    min_rows: int = 1,
    name: str = "dataset",
) -> pd.DataFrame:
    """Validate that input object is a valid, non-empty pandas DataFrame."""
    if not isinstance(df, pd.DataFrame):
        try:
            df = pd.DataFrame(df)
        except Exception as exc:
            raise DataValidationError(f"{name} must be a pandas DataFrame: {exc}") from exc

    if df.empty or len(df) < min_rows:
        raise DataValidationError(
            f"{name} must contain at least {min_rows} rows, but has {len(df)}."
        )

    return df


def clean_numeric_array(data: Any) -> np.ndarray:
    """Convert input to a clean 1D float64 NumPy array, filtering NaN and inf values."""
    if isinstance(data, pd.Series | pd.Index):
        arr = data.to_numpy(dtype=np.float64, na_value=np.nan)
    elif isinstance(data, np.ndarray):
        arr = data.astype(np.float64, copy=False)
    else:
        arr = np.asarray(data, dtype=np.float64)

    arr = arr.ravel()
    clean = arr[np.isfinite(arr)]
    return clean


def clean_categorical_array(data: Any, missing_token: str = "__missing__") -> np.ndarray:
    """Convert input to a clean 1D string NumPy array, standardizing missing values."""
    if isinstance(data, pd.Series | pd.Index):
        series = data.fillna(missing_token).astype(str)
        return series.to_numpy()

    arr = np.asarray(data)
    arr = arr.ravel()
    result = np.empty(arr.shape, dtype=object)
    for i, val in enumerate(arr):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            result[i] = missing_token
        else:
            result[i] = str(val)
    return result


def align_categorical_distributions(
    reference: np.ndarray,
    current: np.ndarray,
    min_freq: float = 0.0,
    other_token: str = "__other__",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Align categorical distributions into matching category vectors.

    Calculates empirical probabilities P (reference) and Q (current) across the union
    of observed categories. Rare categories below min_freq in reference can be pooled.

    Returns:
        tuple: (p_probabilities, q_probabilities, category_labels)
    """
    clean_ref = clean_categorical_array(reference)
    clean_curr = clean_categorical_array(current)

    n_ref = len(clean_ref)
    n_curr = len(clean_curr)

    if n_ref == 0 or n_curr == 0:
        return np.array([1.0]), np.array([1.0]), ["empty"]

    ref_vals, ref_counts = np.unique(clean_ref, return_counts=True)
    ref_map = dict(zip(ref_vals, ref_counts / n_ref, strict=False))

    curr_vals, curr_counts = np.unique(clean_curr, return_counts=True)
    curr_map = dict(zip(curr_vals, curr_counts / n_curr, strict=False))

    all_categories = sorted(set(ref_map.keys()) | set(curr_map.keys()))

    p_list = []
    q_list = []
    labels = []

    other_p = 0.0
    other_q = 0.0

    for cat in all_categories:
        p_val = ref_map.get(cat, 0.0)
        q_val = curr_map.get(cat, 0.0)

        if min_freq > 0.0 and p_val < min_freq:
            other_p += p_val
            other_q += q_val
        else:
            p_list.append(p_val)
            q_list.append(q_val)
            labels.append(cat)

    if other_p > 0.0 or other_q > 0.0:
        p_list.append(other_p)
        q_list.append(other_q)
        labels.append(other_token)

    p_arr = np.array(p_list, dtype=np.float64)
    q_arr = np.array(q_list, dtype=np.float64)

    # Normalize to ensure sum to 1.0
    p_sum = np.sum(p_arr)
    q_sum = np.sum(q_arr)

    if p_sum > 0:
        p_arr /= p_sum
    if q_sum > 0:
        q_arr /= q_sum

    return p_arr, q_arr, labels
