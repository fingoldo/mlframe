"""``lof_scores_backend``: the parallel host pass and the device twin give the numpy brute-force LOF (kept here as the oracle), and the public function returns the host scores."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _lof_fe
from mlframe.feature_selection.filters import _lof_scores_ktc as K
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype


def _numpy_pairwise(X):
    """The matmul-expansion squared distance matrix with an infinite diagonal (the original host form)."""
    Xc = np.asarray(X, dtype=np.float64) - np.asarray(X, dtype=np.float64).mean(axis=0)  # Intentional float64: the oracle's cancellation-prone expansion
    sq = np.sum(Xc * Xc, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (Xc @ Xc.T)
    np.maximum(d2, 0.0, out=d2)
    np.fill_diagonal(d2, np.inf)
    return d2.astype(X.dtype, copy=False)


def _numpy_lof(X, k):
    """The original numpy LOF: k nearest neighbours by partition, reachability density, mean neighbour density ratio."""
    X = np.asarray(X, dtype=_crit_np_dtype())
    k_eff = min(k, X.shape[0] - 1)
    dist = np.sqrt(_numpy_pairwise(X))
    nn_idx = np.argpartition(dist, k_eff - 1, axis=1)[:, :k_eff]
    nn_dist = np.take_along_axis(dist, nn_idx, axis=1)
    k_distance = nn_dist.max(axis=1)
    lrd = 1.0 / np.maximum(np.maximum(k_distance[nn_idx], nn_dist).mean(axis=1), 1e-12)
    return lrd[nn_idx].mean(axis=1) / np.maximum(lrd, 1e-12), lrd, k_distance


def _need_device():
    """Skip without a usable CUDA device."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() <= 0:
            pytest.skip("no device")
    except Exception:
        pytest.skip("no device")


@pytest.mark.parametrize("n,p,k", [(50, 2, 5), (400, 3, 20), (1500, 4, 20)])
def test_host_equals_the_numpy_oracle(n, p, k):
    """The njit pass gives the numpy LOF scores, and the fit-reference pair, within the float32 criterion's rounding."""
    X = np.random.default_rng(n).standard_normal((n, p))
    want, lrd, kdist = _numpy_lof(X, k)
    np.testing.assert_allclose(_lof_fe.lof_scores_host(X, k=k), want, rtol=1e-4, atol=1e-6)
    got_lrd, got_kdist, k_eff = _lof_fe._lof_fit_reference_host(np.asarray(X, dtype=_crit_np_dtype()), k)
    assert k_eff == min(k, n - 1)
    np.testing.assert_allclose(got_lrd, lrd, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(got_kdist, kdist, rtol=1e-4, atol=1e-6)


def test_degenerate_input_is_all_nan_without_raising():
    """Fewer than three rows and a non-finite value give an all-NaN vector of the right length."""
    assert np.isnan(_lof_fe.lof_scores_host(np.ones((2, 2)))).all()
    X = np.random.default_rng(0).standard_normal((30, 2))
    X[3, 1] = np.nan
    out = _lof_fe.lof_scores(X, k=5)
    assert out.shape == (30,) and np.isnan(out).all()
    assert _lof_fe.lof_scores(np.arange(40.0), k=5).shape == (40,)


def test_device_equals_host():
    """The device scores equal the host scores within the entry's tolerance."""
    _need_device()
    X = np.random.default_rng(3).standard_normal((3000, 4)).astype(_crit_np_dtype())
    np.testing.assert_allclose(K._dev(X, 20), K._host(X, 20), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("n", [100, 5000])
def test_public_function_returns_the_host_scores(n):
    """``lof_scores`` is the host result whichever side the cache picks for this size."""
    X = np.random.default_rng(n).standard_normal((n, 3))
    np.testing.assert_allclose(_lof_fe.lof_scores(X, k=20), _lof_fe.lof_scores_host(X, k=20), rtol=1e-4, atol=1e-6)
