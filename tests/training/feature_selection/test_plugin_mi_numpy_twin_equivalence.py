"""The numpy twin of the batch plug-in MI kernel agrees with the reference rank binner and MI estimator.

The reference is the un-jitted body of each njit function (``py_func`` where present), so the check does not depend on numba compiling.
"""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _numba_utils as nu
from mlframe.feature_selection.filters._plugin_mi_numpy_twin import plugin_mi_classif_batch_numpy, quantile_bin_numpy


def _ref(fn):
    """Ref."""
    return getattr(fn, "py_func", fn)


def _columns(seed):
    """Columns."""
    rng = np.random.default_rng(seed)
    n = 400
    cont = rng.standard_normal(n)
    ties = rng.integers(-5, 6, size=n).astype(np.float64)
    with_nan = cont.copy()
    with_nan[rng.choice(n, 30, replace=False)] = np.nan
    return np.column_stack([cont, ties, with_nan])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_quantile_bin_twin_matches_reference_on_tied_and_nan_columns(seed):
    """Test quantile bin twin matches reference on tied and nan columns."""
    X = _columns(seed)
    for j in range(X.shape[1]):
        ref = np.asarray(_ref(nu._quantile_bin_sorted_njit)(X[:, j].copy(), 8))
        got = quantile_bin_numpy(X[:, j], 8)
        np.testing.assert_array_equal(got, ref, err_msg=f"column {j}")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_batch_mi_twin_matches_reference_estimator(seed):
    """Test batch mi twin matches reference estimator."""
    X = _columns(seed)
    rng = np.random.default_rng(seed + 100)
    y = rng.integers(0, 3, size=X.shape[0]).astype(np.int64)
    n_bins = 8
    ref = np.array([float(_ref(nu._plugin_mi_classif_njit)(X[:, j].copy(), y, n_bins)) for j in range(X.shape[1])])
    got = plugin_mi_classif_batch_numpy(X, y, n_bins)
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bin_cache_is_byte_identical_to_uncached_binner(seed):
    """Test bin cache is byte identical to uncached binner."""
    from mlframe.feature_selection.filters import _plugin_mi_numpy_twin as tw

    X = _columns(seed)
    tw._BIN_CACHE.clear()
    for j in range(X.shape[1]):
        ref = tw._quantile_bin_numpy_uncached(X[:, j], 8)
        first = tw.quantile_bin_numpy(X[:, j], 8)
        again = tw.quantile_bin_numpy(X[:, j].copy(), 8)  # same content, different buffer: a hit
        assert first.tobytes() == ref.tobytes()
        assert again.tobytes() == ref.tobytes()
        again[:] = -7  # mutating a returned array must not reach the cache
        assert tw.quantile_bin_numpy(X[:, j], 8).tobytes() == ref.tobytes()
    assert len(tw._BIN_CACHE) == X.shape[1]
