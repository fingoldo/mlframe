"""The column content hash is the same on the host and the device, ignores the storage precision and sees row order; the KSG memo keyed by it is shared between a
caller holding the columns on the device and one holding them on the host."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._column_content_hash import column_hashes_device, column_hashes_host
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_scoring_memo as M


def _matrix(n: int = 5000, k: int = 40) -> np.ndarray:
    """Gaussian float32 columns."""
    return np.random.default_rng(2).standard_normal((n, k)).astype(np.float32)


def test_host_and_device_hashes_agree_and_ignore_precision():
    """The device kernel gives the host integers; a float64 copy hashes like its float32 original; every column hashes apart."""
    X = _matrix()
    host = column_hashes_host(X)
    assert host.dtype == np.uint64 and host.shape == (X.shape[1], 2)
    np.testing.assert_array_equal(column_hashes_device(cp.ascontiguousarray(cp.asarray(X).T)), host)
    np.testing.assert_array_equal(column_hashes_host(X.astype(np.float64)), host)
    np.testing.assert_array_equal(column_hashes_host(np.asfortranarray(X)), host)
    assert len({tuple(r) for r in host.tolist()}) == X.shape[1]


def test_nan_columns_hash_alike_on_both_sides():
    """A float32 NaN widens to different double payloads on the host and on the card; both hash every NaN as one pattern, so a column with holes keys alike, and a
    NaN with another payload hashes like the standard one."""
    X = _matrix()
    X[::5, 2] = np.nan
    other = np.array([0x7FC00001], dtype=np.uint32).view(np.float32)[0]  # a quiet NaN with a nonzero payload
    X[1, 6] = other
    host = column_hashes_host(X)
    np.testing.assert_array_equal(column_hashes_device(cp.ascontiguousarray(cp.asarray(X).T)), host)
    Y = X.copy()
    Y[1, 6] = np.nan
    np.testing.assert_array_equal(column_hashes_host(Y), host)


def test_reordered_rows_hash_differently():
    """Swapping two rows of a column changes both lanes of its hash and no other column's."""
    X = _matrix()
    Y = X.copy()
    Y[[3, 7], 4] = Y[[7, 3], 4]
    a, b = column_hashes_host(X), column_hashes_host(Y)
    assert (a[4] != b[4]).all()
    np.testing.assert_array_equal(np.delete(a, 4, axis=0), np.delete(b, 4, axis=0))


def test_ksg_memo_is_shared_between_device_and_host_callers(monkeypatch):
    """A device-block call fills the memo; the host call of the same columns is a full hit with the same values, and both equal the unmemoised scores."""
    X = _matrix(n=4000, k=12)
    y = (X[:, 0] + 0.5 * np.random.default_rng(3).standard_normal(4000) > 0).astype(np.int64)
    plain = M.cached_ksg_columns(X, y, n_neighbors=3, random_state=0)  # outside a scope: no memo
    with M.orth_scoring_memo_scope():
        dev = cp.ascontiguousarray(cp.asarray(X).T)
        first = M.cached_ksg_columns(X, y, n_neighbors=3, random_state=0, device_block=dev)
        from mlframe.feature_selection.filters import _ksg_cd_fast

        monkeypatch.setattr(_ksg_cd_fast, "ksg_mi_discrete_target_columns", lambda *a, **k: pytest.fail("the host call must hit the memo"))
        second = M.cached_ksg_columns(X, y, n_neighbors=3, random_state=0)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first, plain, rtol=1e-9, atol=1e-12)
