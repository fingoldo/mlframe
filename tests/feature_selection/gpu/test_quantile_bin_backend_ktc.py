"""``quantile_bin_backend``: the equi-frequency bin codes from device cut values equal the host ``_quantile_bin_njit`` codes, and the device declines the cases the host rule must place."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _quantile_bin_ktc as K
from mlframe.feature_selection.filters._numba_utils import _quantile_bin_njit


def _need_device():
    """Skip without a usable CUDA device."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() <= 0:
            pytest.skip("no device")
    except Exception:
        pytest.skip("no device")


@pytest.mark.parametrize("n,bins", [(500, 10), (40000, 10), (40001, 7), (100000, 100)])
def test_device_cut_codes_equal_host(n, bins):
    """Continuous column: the device-cut codes are the host codes bit for bit, dtype int32."""
    _need_device()
    x = np.random.default_rng(n).standard_normal(n)
    got = K._dev(x, bins)
    want = _quantile_bin_njit(x, bins)
    assert got is not None and got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)


def test_device_declines_ties_nan_and_short_columns():
    """A run of equal values across a boundary, a NaN, and fewer than 8 rows per bin return None, so the host form places them."""
    _need_device()
    rng = np.random.default_rng(1)
    tied = rng.standard_normal(20000)
    tied[:9000] = 0.5
    assert K._dev(tied, 10) is None
    with_nan = rng.standard_normal(20000)
    with_nan[5] = np.nan
    assert K._dev(with_nan, 10) is None
    assert K._dev(rng.standard_normal(70), 10) is None


@pytest.mark.parametrize("n", [300, 60000])
def test_auto_equals_host_including_ties(n):
    """The dispatcher returns the host codes whichever side runs, also for a tied column."""
    rng = np.random.default_rng(n)
    x = rng.standard_normal(n)
    np.testing.assert_array_equal(K.quantile_bin_auto(x, 10), _quantile_bin_njit(x, 10))
    x[: n // 2] = 0.25
    np.testing.assert_array_equal(K.quantile_bin_auto(x, 10), _quantile_bin_njit(x, 10))
