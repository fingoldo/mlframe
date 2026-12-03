"""Parity of the GPU twins of the set-I host functions, on small random inputs. Skipped without cupy or a CUDA device."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

try:
    _ndev = cp.cuda.runtime.getDeviceCount()
except Exception:  # no driver or no device
    _ndev = 0
pytestmark = pytest.mark.skipif(_ndev == 0, reason="no CUDA device")

from mlframe.feature_selection.filters import _mi_greedy_fe as mi_host
from mlframe.feature_selection.filters import _mi_greedy_fe_twin_gpu as mi_twin
from mlframe.feature_selection.filters import _streaming_ridge_probe as rp_host
from mlframe.feature_selection.filters import _streaming_ridge_probe_twin_gpu as rp_twin
from mlframe.feature_selection.filters import _target_encoding_fe as te_host
from mlframe.feature_selection.filters import _target_encoding_fe_twin_gpu as te_twin
from mlframe.feature_selection.filters import correlated_features as cf_host
from mlframe.feature_selection.filters import correlated_features_twin_gpu as cf_twin


def test_target_encoding_moments_twin_matches_host():
    """Device per-category centered moments for target encoding match the njit host moments within rtol and atol of 1e-9."""
    rng = np.random.default_rng(0)
    n, n_cats = 4000, 37
    inverse = rng.integers(0, n_cats, size=n).astype(np.int64)
    y = rng.normal(loc=1e3, scale=2.0, size=n)
    host = te_host._per_cat_centered_moments_njit(inverse, y.astype(np.float64), n_cats)
    dev = te_twin.per_cat_centered_moments_dev(inverse, y, n_cats, real="double")
    for h, d in zip(host, dev):
        np.testing.assert_allclose(cp.asnumpy(d), np.asarray(h), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("real", ["double", "float"])
def test_mi_greedy_binary_twin_matches_host(real):
    """Device binary transforms of two random columns match the host BINARY_TRANSFORMS outputs within 1e-5 for double and 1e-4 otherwise."""
    rng = np.random.default_rng(1)
    n = 3000
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    b[:5] = 0.0  # exercise the zero-denominator branch of div
    names = list(mi_host.BINARY_TRANSFORMS)
    dev = cp.asnumpy(mi_twin.binary_transforms_dev(a, b, names, real=real))
    # the host rounds its operands to its criterion dtype (float32 by default), so both modules are compared at that precision
    tol = 1e-5 if real == "double" else 1e-4
    for k, nm in enumerate(names):
        host = np.asarray(mi_host.BINARY_TRANSFORMS[nm](a.astype(np.float64), b.astype(np.float64)), dtype=np.float64)
        np.testing.assert_allclose(dev[k], host, rtol=tol, atol=tol, err_msg=nm)


@pytest.mark.parametrize("real", ["double", "float"])
def test_su_pairs_twin_matches_host(real):
    """Device results for random categorical code columns are compared against a numpy entropy reference."""
    rng = np.random.default_rng(2)
    n, p = 2500, 6
    ncats = np.array([3, 5, 10, 2, 7, 4], dtype=np.int64)
    codes = np.stack([rng.integers(0, int(c), size=n) for c in ncats], axis=1).astype(np.int64)
    h = np.zeros(p)
    for j in range(p):
        pr = np.bincount(codes[:, j], minlength=int(ncats[j])) / n
        pr = pr[pr > 0]
        h[j] = float(-(pr * np.log(pr)).sum())
    host = cf_host._su_pairs_python(codes, ncats, h)
    dev = cp.asnumpy(cf_twin.su_pairs_dev(codes, ncats, h, real=real))
    tol = 1e-9 if real == "double" else 1e-5
    np.testing.assert_allclose(dev, host, rtol=tol, atol=tol)


@pytest.mark.parametrize("real,np_dtype", [("double", np.float64), ("float", np.float32)])
def test_train_moments_twin_matches_host(real, np_dtype):
    """Device training moments match the host _train_moments for columns containing NaN, inf and a constant column."""
    rng = np.random.default_rng(3)
    n, p, sp = 5000, 5, 3500
    columns = [rng.normal(loc=10.0 * j, scale=1.0 + j, size=n).astype(np_dtype) for j in range(p)]
    columns[1][::97] = np.nan
    columns[2][::111] = np.inf
    columns[3][:] = 4.25  # constant column keeps a spread of 1
    rows = rp_host._chunk_rows(n, p)
    host_mean, host_scale = rp_host._train_moments(columns, sp, rows, np.dtype(np_dtype))
    dev_mean, dev_scale = rp_twin.train_moments_dev(columns, sp, real=real)
    tol = 1e-9 if real == "double" else 1e-5
    np.testing.assert_allclose(cp.asnumpy(dev_mean), host_mean, rtol=tol, atol=tol)
    np.testing.assert_allclose(cp.asnumpy(dev_scale), host_scale, rtol=tol, atol=tol)
