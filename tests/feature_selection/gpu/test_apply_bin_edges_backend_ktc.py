"""The bin-edge entry: the njit host equals the numpy searchsorted form (NaN to the sentinel, edges equal to values, infinite edges), the device equals the host, and the public function routes."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _apply_bin_edges_ktc as K
from mlframe.feature_selection.filters.supervised_binning import apply_bin_edges, apply_bin_edges_host


def _numpy_codes(x, edges):
    """The numpy form the function had before the njit pass."""
    n_codes = max(1, len(edges) - 1)
    arr = np.asarray(x, dtype=np.float64)
    codes = np.searchsorted(edges[1:-1], arr, side="right").astype(np.int8 if n_codes < 127 else np.int16)
    codes[np.isnan(arr)] = n_codes
    return codes


def _case(n=5000, bins=10, seed=0):
    """Values with NaN, values exactly on edges, and infinite outer edges."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    inner = np.sort(rng.standard_normal(bins - 1))
    x[: bins - 1] = inner
    x[::50] = np.nan
    return x, np.concatenate([[-np.inf], inner, [np.inf]])


@pytest.mark.parametrize("bins", [2, 10, 200])
def test_host_equals_the_numpy_form(bins):
    """Same codes and dtype as the searchsorted form, including NaN rows and values on an edge."""
    x, edges = _case(bins=bins)
    got, want = apply_bin_edges_host(x, edges), _numpy_codes(x, edges)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)


def test_device_equals_host():
    """The device codes equal the host codes; skipped without a device."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() <= 0:
            pytest.skip("no device")
    except Exception:
        pytest.skip("no device")
    x, edges = _case(n=40000)
    np.testing.assert_array_equal(cp.asnumpy(K._dev(x, edges)), K._host(x, edges))


def test_the_public_function_returns_host_codes_and_a_forced_dtype_stays_on_the_host():
    """``apply_bin_edges`` returns the same codes as the host function; a forced narrow dtype that cannot hold the bins still raises."""
    x, edges = _case()
    np.testing.assert_array_equal(apply_bin_edges(x, edges), apply_bin_edges_host(x, edges))
    with pytest.raises(ValueError):
        apply_bin_edges(x, np.linspace(0, 1, 300), dtype=np.int8)
