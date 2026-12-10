"""Dense ranks of tied float32 columns computed on the device equal the host kernel's, and the tied replicate MI of a registered matrix does not upload its ranks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_frame_device_store as store
from mlframe.feature_selection.filters._bootstrap_rank_mi_njit import bootstrap_rank_mi, dense_ranks_f32
from mlframe.feature_selection.filters._bootstrap_rank_mi_tied_gpu import device_dense_ranks


def _tied(n: int = 3000, p: int = 12) -> np.ndarray:
    """Float32 columns with repeated values: roundings, digits, a signed zero, a constant and a non-finite column."""
    r = np.random.default_rng(3)
    cols = [np.round(r.standard_normal(n), k % 3).astype(np.float32) for k in range(p)]
    cols[0][:50] = -0.0
    cols[1][50:100] = 0.0
    cols[2] = np.full(n, 1.5, dtype=np.float32)
    cols[3][7] = np.nan
    cols[4][9] = np.inf
    return np.ascontiguousarray(np.stack(cols, axis=1))


def test_device_dense_ranks_equal_the_host_kernel():
    """Ranks, level counts and the finite flags equal ``dense_ranks_f32``'s on every column that is finite."""
    arr = _tied()
    rk_h, nl_h, ok_h = dense_ranks_f32(np.ascontiguousarray(arr).view(np.uint32), 4)
    rk_d, nl_d, ok_d = device_dense_ranks(cp, cp.asarray(arr))
    np.testing.assert_array_equal(ok_d, ok_h)
    good = np.flatnonzero(ok_h)
    np.testing.assert_array_equal(nl_d[good], nl_h[good])
    np.testing.assert_array_equal(cp.asnumpy(rk_d)[good], rk_h[good])


def test_tied_replicate_mi_of_a_registered_matrix_is_the_same_and_uploads_no_ranks(monkeypatch):
    """The scores of a registered matrix (ranks on the device) equal the unregistered matrix's (host ranks)."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    monkeypatch.setenv("MLFRAME_BOOTSTRAP_RANK_TIED_DEVICE", "1")
    store.clear_frame_store()
    arr = _tied()
    n = arr.shape[0]
    r = np.random.default_rng(4)
    y = (arr[:, 5] + 0.5 * r.standard_normal(n) > 0).astype(np.int64)
    reps = [np.sort(r.integers(0, n, size=int(0.8 * n))) for _ in range(4)]
    base_mi, base_ok = bootstrap_rank_mi(arr, y, reps, 10)
    frame = pd.DataFrame(arr, columns=[f"c{j}" for j in range(arr.shape[1])])
    store.register_matrix(arr, frame, list(frame.columns))
    assert store.frame_matrix(frame, list(frame.columns), np.float32) is not None
    from mlframe.feature_selection.filters import _bootstrap_rank_mi_tied_gpu as tied

    calls: list = []
    real = tied.device_dense_ranks
    monkeypatch.setattr(tied, "device_dense_ranks", lambda c, d: calls.append(tuple(d.shape)) or real(c, d))
    got_mi, got_ok = bootstrap_rank_mi(arr, y, reps, 10)
    assert calls, "the ranks were not computed on the device"
    np.testing.assert_array_equal(got_ok, base_ok)
    np.testing.assert_allclose(got_mi, base_mi, rtol=1e-9, atol=1e-12)
    store.clear_frame_store()


class _CountingCupy:
    """The cupy module with its host read-backs counted."""

    def __init__(self) -> None:
        """Start with no read-back."""
        self.reads = 0

    def __getattr__(self, name: str):
        """Everything but ``asnumpy`` is cupy's own."""
        return getattr(cp, name)

    def asnumpy(self, a):
        """cupy's ``asnumpy``, counted."""
        self.reads += 1
        return cp.asnumpy(a)


def test_device_dense_ranks_read_the_flags_and_level_counts_back_in_one_transfer():
    """A block of three sub-blocks of columns is read back once (the ok flags and the level counts together), whatever the number of sub-blocks."""
    r = np.random.default_rng(8)
    arr = np.ascontiguousarray(np.round(r.standard_normal((2000, 70)), 1).astype(np.float32))
    counting = _CountingCupy()
    _rk, n_levels, ok = device_dense_ranks(counting, cp.asarray(arr))
    assert counting.reads == 1
    assert ok.shape == (70,) and bool(ok.all())
    _, nl_h, ok_h = dense_ranks_f32(np.ascontiguousarray(arr).view(np.uint32), 4)
    assert np.array_equal(n_levels, nl_h) and np.array_equal(ok, ok_h)
