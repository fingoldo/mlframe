"""The dense ranks of ``device_dense_ranks`` and the dense renumber of ``_dense_renumber_device`` come from one fused launch (value changes, their running count across tiles by look-back, the
scatter) and equal the chained route and ``cupy.unique`` exactly, ties, signed zeros, NaN, infinities and many tiles included."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

cp = pytest.importorskip("cupy")

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]

from mlframe.feature_selection.filters import _bootstrap_rank_mi_tied_gpu as T
from mlframe.feature_selection.filters import _dense_rank_levels_gpu as D
from mlframe.feature_selection.filters import _mi_greedy_cmi_fe_steps as S


def _matrix(n, w, seed):
    """A float32 ``(n, w)`` device matrix with heavy ties, signed zeros, and a NaN and an infinity in two of its columns."""
    rng = np.random.default_rng(seed)
    x = rng.integers(-40, 40, (n, w)).astype(np.float32) * np.float32(0.5)
    x[rng.random((n, w)) < 0.1] = -0.0
    x[:, 0] = rng.standard_normal(n).astype(np.float32)  # all distinct
    x[:, 1 % w] = 3.0  # constant
    if w > 3:
        x[n // 2, 2] = np.nan
        x[n // 3, 3] = np.inf
    return cp.asarray(x)


def _chained(monkeypatch, dev):
    """The chained route of ``device_dense_ranks`` (the fused kernel refused)."""
    with monkeypatch.context() as m:
        m.setattr(D, "supports", lambda v, order: False)
        return T.device_dense_ranks(cp, dev)


@pytest.mark.parametrize("n,w", [(1, 1), (31, 3), (2048, 5), (2049, 4), (100000, 40), (7000, 70)])
def test_dense_ranks_equal_the_chained_route(monkeypatch, n, w):
    """Ranks, distinct counts and finite flags equal the chained route's for one row, a tile edge, many tiles of look-back and several 32-column sub-blocks."""
    dev = _matrix(n, w, n + w)
    rk, levels, ok = T.device_dense_ranks(cp, dev)
    rk0, levels0, ok0 = _chained(monkeypatch, dev)
    np.testing.assert_array_equal(cp.asnumpy(rk), cp.asnumpy(rk0))
    np.testing.assert_array_equal(levels, levels0)
    np.testing.assert_array_equal(ok, ok0)
    assert levels.dtype == np.int64 and ok.dtype == np.bool_


def test_dense_ranks_run_one_fused_launch_per_sub_block(monkeypatch):
    """No value-change, cumsum, scatter or finite-reduction launch on the fused route: one fused launch per 32-column sub-block and one read-back."""
    calls = []
    real = D.dense_rank_levels
    monkeypatch.setattr(D, "dense_rank_levels", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    monkeypatch.setattr(T, "_value_change_kernel", lambda cp_: pytest.fail("chained value-change kernel ran"))
    monkeypatch.setattr(T, "_scatter_level_kernel", lambda cp_: pytest.fail("chained scatter kernel ran"))
    monkeypatch.setattr(cp, "cumsum", lambda *a, **k: pytest.fail("cumsum ran"))
    T.device_dense_ranks(cp, _matrix(5000, 70, 1))
    assert len(calls) == 3


@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.uint32, np.float64])
@pytest.mark.parametrize("n", [1, 2, 2047, 2048, 100003])
def test_renumber_equals_cupy_unique(dtype, n):
    """The fused renumber gives ``cupy.unique``'s inverse and cardinality for every key type it takes, across tile edges and dozens of look-back tiles."""
    rng = np.random.default_rng(n)
    keys = cp.asarray(rng.integers(0, max(2, n // 7), n).astype(dtype))
    inv, k = S._dense_renumber_device(cp, keys)
    uniq, want = cp.unique(keys, return_inverse=True)
    assert inv.dtype == np.int64 and k.dtype == np.int64 and k.ndim == 0
    np.testing.assert_array_equal(cp.asnumpy(inv), cp.asnumpy(want).ravel())
    assert int(k) == int(uniq.size)


def test_renumber_runs_no_chained_kernel(monkeypatch):
    """The fused renumber replaces the run-start kernel, the cumsum and the scatter; an unsupported key type keeps them."""
    monkeypatch.setattr(S, "_run_start_kernel", lambda cp_: pytest.fail("chained run-start kernel ran"))
    inv, k = S._dense_renumber_device(cp, cp.asarray(np.array([5, 1, 5, 9, 1], dtype=np.int64)))
    assert cp.asnumpy(inv).tolist() == [1, 0, 1, 2, 0] and int(k) == 3
    monkeypatch.undo()
    inv, k = S._dense_renumber_device(cp, cp.asarray(np.array([5, 1, 5, 9, 1], dtype=np.int16)))  # no warp shuffle for 16-bit keys: the chained route
    assert cp.asnumpy(inv).tolist() == [1, 0, 1, 2, 0] and int(k) == 3


@pytest.mark.parametrize("epochs", [None, 3])
def test_epoch_route_reuses_the_state_with_no_memset(monkeypatch, epochs):
    """The default route reuses the stream's tile statuses across calls of changing shapes (a grown table, rows of one and of many tiles) without a ``cupy.zeros``; the ranks equal the
    memset route's on every call, also when the epochs wrap every few calls (the state is zeroed on the wrap)."""
    if epochs is not None:
        monkeypatch.setattr(D, "_EPOCHS", epochs)
    shapes = [(100000, 3), (31, 2), (2049, 70), (100000, 1), (7000, 9), (2048, 40), (100000, 3)]
    want = []
    monkeypatch.setenv("MLFRAME_DENSE_RANK_EPOCH", "0")
    for i, (n, w) in enumerate(shapes):
        want.append(T.device_dense_ranks(cp, _matrix(n, w, i)))
    monkeypatch.setenv("MLFRAME_DENSE_RANK_EPOCH", "1")
    real_zeros, real_levels = cp.zeros, D.dense_rank_levels
    inside, zeros, launches = [False], [], []

    def levels_spy(*a, **k):
        """Run ``dense_rank_levels``, marking the zeros calls made inside it."""
        inside[0] = True
        launches.append(1)
        try:
            return real_levels(*a, **k)
        finally:
            inside[0] = False

    monkeypatch.setattr(cp, "zeros", lambda *a, **k: (inside[0] and zeros.append(a), real_zeros(*a, **k))[1])
    monkeypatch.setattr(D, "dense_rank_levels", levels_spy)
    for _rep in range(2):
        for i, (n, w) in enumerate(shapes):
            rk, levels, ok = T.device_dense_ranks(cp, _matrix(n, w, i))
            np.testing.assert_array_equal(cp.asnumpy(rk), cp.asnumpy(want[i][0]))
            np.testing.assert_array_equal(levels, want[i][1])
            np.testing.assert_array_equal(ok, want[i][2])
    assert launches and not zeros


def test_epoch_route_renumber_equals_unique():
    """The 1-D renumber on the epoch route equals ``cupy.unique``'s inverse and count, called repeatedly on the same stream."""
    rng = np.random.default_rng(4)
    for n in (5, 4097, 100000, 17):
        keys = cp.asarray(rng.integers(0, max(2, n // 3), n).astype(np.int64))
        got = D.dense_renumber(cp, keys, cp.argsort(keys, kind="stable"))
        uniq, inv = cp.unique(keys, return_inverse=True)
        np.testing.assert_array_equal(cp.asnumpy(got[0]), cp.asnumpy(inv.ravel()))
        assert int(got[1]) == int(uniq.shape[0])
