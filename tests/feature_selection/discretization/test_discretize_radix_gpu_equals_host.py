"""The radix device discretiser gives the host kernel's codes for finite float32 frames (ties, heavy tails, signed zeros, several column blocks) and declines what it cannot take."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters.discretization import _discretize_2d_array_njit
from mlframe.feature_selection.filters.discretization._discretize_radix_gpu import discretize_quantile_radix_device


def _host(a, n_bins):
    """The host kernel's codes."""
    return np.asarray(_discretize_2d_array_njit(arr=a, n_bins=n_bins, method="quantile", min_ncats=50, min_values=None, max_values=None, dtype=np.int16))


@pytest.mark.parametrize("kind", ["normal", "ties", "heavy"])
@pytest.mark.parametrize("n_bins", [4, 10, 33])
def test_codes_equal_the_host_kernel(kind, n_bins):
    """Equal codes, including exact ties on an edge and -0.0 next to 0.0."""
    rng = np.random.default_rng(1)
    n, k = 3000, 21
    if kind == "ties":
        a = rng.integers(0, 6, (n, k)).astype(np.float32)
    elif kind == "heavy":
        a = (rng.standard_normal((n, k)) ** 3).astype(np.float32)
    else:
        a = rng.standard_normal((n, k)).astype(np.float32)
    a[:4, 0], a[4:8, 0] = -0.0, 0.0
    got = discretize_quantile_radix_device(a, n_bins, np.int16)
    assert got is not None and np.array_equal(got, _host(a, n_bins))


def test_declines_nan_and_other_dtypes():
    """A NaN, a float64 frame and a one-row frame are left to the other backends."""
    a = np.random.default_rng(0).standard_normal((500, 3)).astype(np.float32)
    b = a.copy()
    b[3, 1] = np.nan
    assert discretize_quantile_radix_device(b, 10, np.int16) is None
    assert discretize_quantile_radix_device(a.astype(np.float64), 10, np.int16) is None
    assert discretize_quantile_radix_device(a[:1], 10, np.int16) is None
