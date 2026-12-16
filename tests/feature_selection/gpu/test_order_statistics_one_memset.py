"""``_order_statistics_f32`` carves its three radix histograms from one zeroed buffer: the stream's self-clearing workspace for a small table (no memset; the picks clear what they read), one
``cupy.zeros`` for a large one or under ``MLFRAME_RADIX_WORKSPACE=0``. The order statistics equal a host sort's either way."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # pragma: no cover - no device
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _quantile_codes_gpu as mod


@pytest.mark.parametrize("workspace", ["1", "0"])
@pytest.mark.parametrize("cb,n,T", [(1, 1, 1), (3, 1000, 4), (17, 5000, 9), (40, 2000, 30), (100, 600, 30)])
def test_order_statistics_equal_a_host_sort(cb, n, T, workspace, monkeypatch):
    """Ties, negatives, -0.0 and +0.0: every requested rank is the host sorted value (bitwise, as the radix keys order float32); (100, 30) is above the workspace size."""
    monkeypatch.setenv("MLFRAME_RADIX_WORKSPACE", workspace)
    rng = np.random.default_rng(cb * 7 + n + T)
    v = rng.standard_normal((cb, n)).astype(np.float32)
    v[:, : n // 3] = np.round(v[:, : n // 3])  # ties, among them -0.0 and +0.0
    ranks = np.sort(rng.choice(n, size=min(T, n), replace=False)).astype(np.int64)
    got = cp.asnumpy(mod._order_statistics_f32(cp, cp.asarray(v), ranks))
    want = np.sort(v, axis=1)[:, ranks]
    np.testing.assert_array_equal(got, want)


def test_one_zeroed_buffer(monkeypatch):
    """With the workspace off the three histograms come from a single ``cupy.zeros`` call."""
    monkeypatch.setenv("MLFRAME_RADIX_WORKSPACE", "0")
    calls = []
    real = cp.zeros

    def spy(*a, **k):
        """Count the zeroed allocations."""
        calls.append(a[0] if a else k.get("shape"))
        return real(*a, **k)

    monkeypatch.setattr(cp, "zeros", spy)
    v = cp.asarray(np.random.default_rng(0).standard_normal((5, 3000)).astype(np.float32))
    mod._order_statistics_f32(cp, v, np.array([10, 1500, 2999], dtype=np.int64))
    assert len(calls) == 1


def _spy_zeros(monkeypatch):
    """Record every ``cupy.zeros`` call; the list of their positional arguments."""
    calls = []
    real = cp.zeros
    monkeypatch.setattr(cp, "zeros", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    return calls


def test_small_select_runs_on_the_self_clearing_workspace(monkeypatch):
    """Small tables of changing shapes: no ``cupy.zeros``, every call equal to a host sort, and the workspace all zero after each call."""
    from mlframe.feature_selection.filters._zeroed_workspace import zeroed_workspace

    monkeypatch.setenv("MLFRAME_RADIX_WORKSPACE", "1")
    calls = _spy_zeros(monkeypatch)
    rng = np.random.default_rng(3)
    for cb, n, T in ((5, 3000, 3), (2, 70000, 12), (9, 400, 1), (5, 3000, 3)):
        v = rng.standard_normal((cb, n)).astype(np.float32)
        v[:, ::3] = np.round(v[:, ::3])
        ranks = np.sort(rng.choice(n, size=T, replace=False)).astype(np.int64)
        got = cp.asnumpy(mod._order_statistics_f32(cp, cp.asarray(v), ranks))
        np.testing.assert_array_equal(got, np.sort(v, axis=1)[:, ranks])
        assert int(zeroed_workspace(cp, "radix_hist", 1, np.uint32).sum()) == 0
    assert not calls


def test_a_select_cut_short_leaves_the_workspace_zero(monkeypatch):
    """An error between the launches (after the first histogram counted) zeroes the workspace before it propagates, so the next call is exact."""
    from mlframe.feature_selection.filters._zeroed_workspace import zeroed_workspace

    monkeypatch.setenv("MLFRAME_RADIX_WORKSPACE", "1")
    v = cp.asarray(np.random.default_rng(1).standard_normal((4, 5000)).astype(np.float32))
    ranks = np.array([3, 2500, 4999], dtype=np.int64)
    real_ac = cp.ascontiguousarray

    def broken(*a, **k):
        """Fail the call between the first histogram and its select."""
        raise RuntimeError("cut short")

    monkeypatch.setattr(cp, "ascontiguousarray", broken)
    with pytest.raises(RuntimeError, match="cut short"):
        mod._order_statistics_f32(cp, v, ranks)
    monkeypatch.setattr(cp, "ascontiguousarray", real_ac)
    assert int(zeroed_workspace(cp, "radix_hist", 1, np.uint32).sum()) == 0
    np.testing.assert_array_equal(cp.asnumpy(mod._order_statistics_f32(cp, v, ranks)), np.sort(cp.asnumpy(v), axis=1)[:, ranks])


def test_the_workspace_size_bounds_the_route():
    """(100, 30) needs more words than the workspace holds and (40, 30) fewer: the parametrised cases cover both routes."""
    assert 40 * (2048 + 30 * 3072) <= mod._RADIX_WORKSPACE_WORDS < 100 * (2048 + 30 * 3072)
