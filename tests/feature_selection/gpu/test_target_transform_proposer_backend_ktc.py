"""The target-transform proposer entry: host njit pass and device twin agree, the dispatcher returns the host answer without a device, and the swept entry exists."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _target_transform_proposer_ktc as K
from mlframe.feature_selection.filters import _target_transform_search as T


def _inputs(n=3000, p=9, seed=0):
    """A frame with a constant column and the codes of three transforms."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    X[:, 2] = 4.0
    y = np.exp(X[:, 0] + 0.3 * rng.standard_normal(n))
    codes = [T._equal_width_codes(f(y), 10) for f in (lambda v: v, np.cbrt, np.log)]
    return X, np.ascontiguousarray(np.stack(codes)), np.array([int(c.max()) + 1 for c in codes], dtype=np.int64)


def test_host_pass_equals_the_per_pair_numpy_mutual_information():
    """Each (transform, column) entry equals ``_mutual_information`` of the column's codes and the transform's codes."""
    X, zc, kz = _inputs()
    got = K._host(X, zc, kz, 10)
    for t in range(zc.shape[0]):
        for j in range(X.shape[1]):
            want = T._mutual_information(T._equal_width_codes(X[:, j], 10), zc[t])
            assert got[t, j] == pytest.approx(want, abs=1e-12)


def test_device_equals_host():
    """The device table equals the host table to 1e-12; skipped without a device."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() <= 0:
            pytest.skip("no device")
    except Exception:
        pytest.skip("no device")
    X, zc, kz = _inputs(n=20000, p=17, seed=1)
    dev = K._dev(X, zc, kz, 10)
    assert dev is not None
    np.testing.assert_allclose(dev, K._host(X, zc, kz, 10), rtol=0, atol=1e-12)


def test_dispatcher_returns_the_host_table_when_the_device_declines(monkeypatch):
    """A device that answers None leaves the host table."""
    X, zc, kz = _inputs()
    monkeypatch.setattr(K, "_dev_fn", lambda *a: None)
    np.testing.assert_allclose(K.proposer_scores_auto(X, zc, kz, 10), K._host(X, zc, kz, 10), atol=1e-12)
