"""Binning algorithms for continuous distribution stability analysis."""

from __future__ import annotations

import numpy as np


def compute_quantile_bins(data: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Compute quantile-based bin edges from a 1D reference sample.

    Falls back to equal-width bins or jittered edges if quantiles collapse due to
    repeated values. Ensures strictly monotonically increasing bin edges bounded
    by -inf and +inf.
    """
    clean_data = data[~np.isnan(data)]
    if clean_data.size == 0:
        return np.array([-np.inf, np.inf])

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    raw_edges = np.quantile(clean_data, quantiles)
    unique_edges = np.unique(raw_edges)

    # If quantile collapse occurred (e.g., constant column or heavy discrete spikes)
    if len(unique_edges) < 3:
        dmin = float(np.min(clean_data))
        dmax = float(np.max(clean_data))
        if np.isclose(dmin, dmax):
            edges = np.array([-np.inf, dmin, np.inf])
            return edges
        unique_edges = np.linspace(dmin, dmax, n_bins + 1)

    inner_edges = unique_edges[1:-1]
    edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))
    return edges


def compute_equal_width_bins(data: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Compute equal-width bin edges bounded by -inf and +inf."""
    clean_data = data[~np.isnan(data)]
    if clean_data.size == 0:
        return np.array([-np.inf, np.inf])

    dmin = float(np.min(clean_data))
    dmax = float(np.max(clean_data))
    if np.isclose(dmin, dmax):
        return np.array([-np.inf, dmin, np.inf])

    inner = np.linspace(dmin, dmax, n_bins + 1)[1:-1]
    return np.concatenate(([-np.inf], inner, [np.inf]))


def compute_binned_proportions(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    binning_strategy: str = "quantile",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin reference and current datasets into aligned bins and calculate empirical proportions.

    Returns:
        tuple: (reference_proportions, current_proportions, bin_edges)
    """
    clean_ref = reference[~np.isnan(reference)]
    clean_curr = current[~np.isnan(current)]

    if clean_ref.size == 0 or clean_curr.size == 0:
        return np.array([1.0]), np.array([1.0]), np.array([-np.inf, np.inf])

    if binning_strategy == "equal_width":
        edges = compute_equal_width_bins(clean_ref, n_bins=n_bins)
    else:
        edges = compute_quantile_bins(clean_ref, n_bins=n_bins)

    ref_counts, _ = np.histogram(clean_ref, bins=edges)
    curr_counts, _ = np.histogram(clean_curr, bins=edges)

    ref_prop = ref_counts / max(clean_ref.size, 1)
    curr_prop = curr_counts / max(clean_curr.size, 1)

    return ref_prop, curr_prop, edges
