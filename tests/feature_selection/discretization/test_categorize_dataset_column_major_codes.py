"""``categorize_dataset`` on a wide float32 frame (columns stacked as rows, tiled transposes, no strided per-column gathers) gives the codes of the plain column-wise reference."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters.discretization import categorize_dataset
from mlframe.feature_selection.filters.discretization._discretization_dataset import _NUMERIC_CODE_CACHE, _NUMERIC_MATRIX_CACHE


def _frame(n=6000, k=24, seed=3):
    """A float32 frame of ``k`` standard-normal columns."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.standard_normal((n, k)).astype(np.float32), columns=[f"f{j}" for j in range(k)])


def test_wide_frame_codes_equal_per_column_reference():
    """The codes of a wide frame equal those of single-column frames."""
    X = _frame()
    _NUMERIC_CODE_CACHE.clear()
    _NUMERIC_MATRIX_CACHE.clear()
    got = categorize_dataset(X, method="quantile", n_bins=7)[0]
    _NUMERIC_CODE_CACHE.clear()
    _NUMERIC_MATRIX_CACHE.clear()
    for j in (0, 5, 23):
        ref = categorize_dataset(X[[f"f{j}"]], method="quantile", n_bins=7)[0]
        assert np.array_equal(np.asarray(got)[:, j], np.asarray(ref)[:, 0])


def test_repeat_call_served_from_cache_is_identical():
    """A call served from the per-column cache returns the codes of the first call."""
    X = _frame()
    _NUMERIC_CODE_CACHE.clear()
    _NUMERIC_MATRIX_CACHE.clear()
    first = np.array(categorize_dataset(X, method="quantile", n_bins=7)[0])
    _NUMERIC_MATRIX_CACHE.clear()  # force the per-column cache path
    second = np.array(categorize_dataset(X, method="quantile", n_bins=7)[0])
    assert np.array_equal(first, second)
