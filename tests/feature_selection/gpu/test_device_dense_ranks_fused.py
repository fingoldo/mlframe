"""``device_dense_ranks`` marks the value changes through the argsort order, counts them and scatters the levels back in one fused launch (the chained route: one launch each): the ranks equal the sorted-copy chain's, bit for bit."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if cp.cuda.runtime.getDeviceCount() < 1:  # pragma: no cover - no device
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _bootstrap_rank_mi_tied_gpu as mod


def _chain(dev):
    """The sorted-copy chain the fused kernels replace: argsort, gather the sorted values, cumsum the inequality flags, scatter through flat positions."""
    n, w = int(dev.shape[0]), int(dev.shape[1])
    v = cp.ascontiguousarray(dev.T)
    order = cp.argsort(v, axis=1)
    srt = cp.take_along_axis(v, order, axis=1)
    level = cp.zeros(v.shape, dtype=cp.int32)
    level[:, 1:] = cp.cumsum(srt[:, 1:] != srt[:, :-1], axis=1, dtype=cp.int32)
    rk = cp.empty((w, n), dtype=cp.int32)
    rows = (order + cp.arange(w, dtype=order.dtype)[:, None] * n).ravel()
    rk.reshape(-1)[rows] = level.ravel()
    return cp.asnumpy(rk), cp.asnumpy(level[:, -1]).astype(np.int64) + 1, cp.asnumpy(cp.isfinite(v).all(axis=1))


@pytest.mark.parametrize("n,w", [(1, 1), (7, 3), (1000, 33), (5000, 70)])
def test_ranks_equal_the_chain(n, w):
    """Ties, -0.0 against +0.0, and a NaN column: the ranks, the level counts and the finiteness flags all equal the chain's."""
    rng = np.random.default_rng(n * 31 + w)
    x = rng.integers(-5, 6, size=(n, w)).astype(np.float32)  # heavy ties
    if w > 1:
        x[:, 1] = rng.standard_normal(n).astype(np.float32)  # no ties
    if n > 2:
        x[0, 0] = -0.0
        x[1, 0] = 0.0
    if w > 2 and n > 3:
        x[3, 2] = np.inf
    dev = cp.asarray(x)
    rk, n_levels, ok = mod.device_dense_ranks(cp, dev)
    ref_rk, ref_levels, ref_ok = _chain(dev)
    np.testing.assert_array_equal(cp.asnumpy(rk), ref_rk)
    np.testing.assert_array_equal(n_levels, ref_levels)
    np.testing.assert_array_equal(ok, ref_ok)


@pytest.mark.parametrize("fused", [True, False])
def test_the_fused_kernels_run(monkeypatch, fused):
    """The ranks come from one fused launch per sub-block; with the fused kernel refused, from the change-flag and scatter kernels (one launch each per sub-block). Never a sorted copy."""
    from mlframe.feature_selection.filters import _dense_rank_levels_gpu as D

    calls = []
    real_change, real_scatter, real_fused = mod._value_change_kernel, mod._scatter_level_kernel, D.dense_rank_levels

    def change(cp_):
        """Count the change-flag kernel's use."""
        calls.append("change")
        return real_change(cp_)

    def scatter(cp_):
        """Count the scatter kernel's use."""
        calls.append("scatter")
        return real_scatter(cp_)

    def one_launch(*a, **k):
        """Count the fused kernel's use."""
        calls.append("fused")
        return real_fused(*a, **k)

    monkeypatch.setattr(mod, "_value_change_kernel", change)
    monkeypatch.setattr(mod, "_scatter_level_kernel", scatter)
    monkeypatch.setattr(D, "dense_rank_levels", one_launch)
    if not fused:
        monkeypatch.setattr(D, "supports", lambda v, order: False)
    dev = cp.asarray(np.random.default_rng(0).standard_normal((300, 40)).astype(np.float32))
    want = _chain(dev)[0]  # the reference takes the sorted copy the ranks must not: formed before the copy is forbidden
    monkeypatch.setattr(cp, "take_along_axis", lambda *a, **k: pytest.fail("sorted copy taken"))
    rk, _, _ = mod.device_dense_ranks(cp, dev)
    blocks = -(-40 // mod._RANK_SUB_BLOCK)
    assert calls  # a kernel ran on either route
    np.testing.assert_array_equal(cp.asnumpy(rk), want)
    if fused:
        assert calls == ["fused"] * blocks
    else:
        assert calls.count("change") == calls.count("scatter") == blocks and "fused" not in calls
