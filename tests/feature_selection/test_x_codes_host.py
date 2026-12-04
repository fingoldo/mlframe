"""The njit host codes of a column (``x_codes_host``) equal the numpy ``_wavelet_basis_fe._x_codes`` for continuous, low-cardinality, tied and constant columns; the KTC host side falls back to numpy on NaN."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _wavelet_basis_fe as W
from mlframe.feature_selection.filters import _wavelet_basis_fe_ktc as K
from mlframe.feature_selection.filters._numba_utils_fe_kernels import x_codes_host


def _column(kind: str, n: int) -> np.ndarray:
    """A float64 column of the given kind (fixed seed)."""
    rng = np.random.default_rng(3)
    if kind == "continuous":
        return rng.standard_normal(n)
    if kind == "few_levels":
        return rng.integers(0, 7, n).astype(np.float64)
    if kind == "ties":
        return np.round(rng.standard_normal(n), 1)
    if kind == "exactly_nbins":
        return rng.integers(0, 10, n).astype(np.float64)
    return np.ones(n)


@pytest.mark.parametrize("kind", ["continuous", "few_levels", "ties", "exactly_nbins", "constant"])
@pytest.mark.parametrize("nbins", [10, 20])
@pytest.mark.parametrize("n", [1_000, 50_000])
def test_codes_equal_the_numpy_form(kind, nbins, n):
    """Same integer codes as the numpy form, element by element."""
    v = _column(kind, n)
    np.testing.assert_array_equal(x_codes_host(v, nbins), W._x_codes(v, nbins))


def test_ktc_host_side_matches_numpy_with_nan():
    """A column holding NaN goes through the numpy form, so the entry's host side stays equal to it."""
    v = _column("continuous", 2_000)
    v[::97] = np.nan
    np.testing.assert_array_equal(K._host(v, 10), W._x_codes(v, 10))
