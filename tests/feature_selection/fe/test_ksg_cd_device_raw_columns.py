"""The device KSG path that scales and noises the raw columns itself gives the host path's MI, with tie-free and tied columns, and uploads each column once in its own type."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _ksg_cd_fast as host
from mlframe.feature_selection.filters import _ksg_cd_gpu as gpu


def _raw(n=9000, p=8, seed=0):
    """Float32 columns: informative continuous ones, noise ones, and two heavily tied (rounded) ones; a three-class label."""
    r = np.random.default_rng(seed)
    d = r.integers(0, 3, n).astype(np.int64)
    X = r.standard_normal((n, p)).astype(np.float32)
    X[:, :3] += (d[:, None] * 0.5).astype(np.float32)
    X[:, p - 2 :] = np.round(X[:, p - 2 :] * 2.0)
    return np.ascontiguousarray(X), d


@pytest.mark.parametrize("f32", ["0", "1"])
def test_raw_device_path_matches_the_host_path(monkeypatch, f32):
    """Same MI per column as the host kernel on the host-prepared columns (to rounding in double, to the float32 rounding of the data otherwise)."""
    monkeypatch.setenv("MLFRAME_KSG_F32", f32)
    X, d = _raw()
    monkeypatch.setattr(gpu, "use_device", lambda n_rows: False)
    want = host.ksg_mi_discrete_target_columns(X, d, n_neighbors=3, random_state=0)
    monkeypatch.setattr(gpu, "use_device", lambda n_rows: True)
    got = host.ksg_mi_discrete_target_columns(X, d, n_neighbors=3, random_state=0)
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=5e-4)
    assert got[:3].min() > got[3:6].max()


def test_columns_are_uploaded_once_in_their_own_type(monkeypatch):
    """Float32 columns cross the bus as float32 bytes, tied or not: no double-precision upload of the columns float32 cannot hold."""
    monkeypatch.setenv("MLFRAME_KSG_F32", "1")
    X, d = _raw()
    monkeypatch.setattr(gpu, "use_device", lambda n_rows: True)
    sizes = []
    real = cp.asarray

    def spy(a, *args, **kw):
        """Record the bytes of every host array that goes up."""
        if isinstance(a, np.ndarray):
            sizes.append(a.nbytes)
        return real(a, *args, **kw)

    monkeypatch.setattr(cp, "asarray", spy)
    host.ksg_mi_discrete_target_columns(X, d, n_neighbors=3, random_state=0)
    assert sum(s for s in sizes if s >= X.nbytes // 8) <= X.nbytes + 2 * 8 * len(d) + 64  # the columns, the noise draw and the psi table


def test_a_resident_block_is_scored_without_an_upload(monkeypatch):
    """The ``(columns, rows)`` block a caller already holds on the device gives the same MI as the host columns and uploads no column."""
    monkeypatch.setenv("MLFRAME_KSG_F32", "1")
    X, d = _raw()
    monkeypatch.setattr(gpu, "use_device", lambda n_rows: True)
    want = host.ksg_mi_discrete_target_columns(X, d, n_neighbors=3, random_state=0)
    dev = cp.ascontiguousarray(cp.asarray(X).T)
    sizes = []
    real = cp.asarray

    def spy(a, *args, **kw):
        """Record the bytes of every host array that goes up."""
        if isinstance(a, np.ndarray):
            sizes.append(a.nbytes)
        return real(a, *args, **kw)

    monkeypatch.setattr(cp, "asarray", spy)
    got = host.ksg_mi_discrete_target_columns(X, d, n_neighbors=3, random_state=0, device_block=dev)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-9)
    assert max(sizes, default=0) < X.nbytes // 2
