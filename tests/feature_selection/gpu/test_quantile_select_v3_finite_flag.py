"""The v3 radix select gives v2's keys and distinct counts on finite rows and flags a row holding a NaN or an infinity (distinct -1), so the quantile edges drop their separate finite pass."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters.discretization import _quantile_select_gpu as Q


def _keys(kernel, xd, ranks, cap):
    """``(keys, distinct)`` of one launch of ``kernel``."""
    b, n = int(xd.shape[0]), int(xd.shape[1])
    keys = cp.empty((b, ranks.shape[0]), dtype=cp.uint32)
    distinct = cp.empty(b, dtype=cp.int32)
    kernel(cp, int(ranks.shape[0]))((b,), (512,), (cp.ascontiguousarray(xd), np.int64(n), cp.asarray(ranks.astype(np.int32)), np.int32(ranks.shape[0]), keys, distinct, np.int32(cap)))
    return keys.get(), distinct.get()


@pytest.mark.parametrize("n,r,cap", [(1, 1, 32), (5, 3, 32), (1001, 38, 32), (100_003, 9, 32), (4096, 70, 127), (777, 12, -1)])
def test_v3_equals_v2_on_finite_rows(n, r, cap):
    """Same keys and counts on finite rows: continuous, few distinct values, signed zeros, the largest finite floats, misaligned row starts."""
    rng = np.random.default_rng(n + r)
    x = rng.standard_normal((9, n)).astype(np.float32)
    x[1] = rng.integers(0, 5, n).astype(np.float32)
    x[2, ::2] = -0.0
    x[3, : max(1, n // 3)] = np.finfo(np.float32).max
    x[4, : max(1, n // 4)] = -np.finfo(np.float32).max
    ranks = np.unique(np.linspace(0, n - 1, r).astype(np.int64))
    xd = cp.asarray(x)[:, : n - 1] if n > 3 else cp.asarray(x)  # n - 1 rows: the rows of a strided view start off 16-byte alignment after the copy
    ranks = ranks[ranks < int(xd.shape[1])]
    k2, d2 = _keys(Q._kernel_v2, xd, ranks, cap)
    k3, d3 = _keys(Q._kernel_v3, xd, ranks, cap)
    np.testing.assert_array_equal(k3, k2)
    np.testing.assert_array_equal(d3, d2)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, "negnan"])
@pytest.mark.parametrize("cap", [32, -1])
def test_v3_flags_exactly_the_non_finite_rows(bad, cap):
    """A NaN (either sign), +inf or -inf anywhere in a row gives distinct -1 for that row only."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((6, 5000)).astype(np.float32)
    value = np.float32(np.nan) if bad == "negnan" else np.float32(bad)
    if bad == "negnan":
        value = -np.abs(value)  # the sign bit set on a NaN
    x[2, 4999] = value
    x[4, 0] = value
    _k, d = _keys(Q._kernel_v3, cp.asarray(x), np.array([0, 2500, 4999]), cap)
    assert [int(v) < 0 for v in d] == [False, False, True, False, True, False]


def test_quantile_edges_refuse_a_non_finite_block_without_the_finite_pass(monkeypatch):
    """The device quantile edges answer ``None`` for a block with an infinity through the select's flag, and run no ``isfinite`` over the block when the select answers."""
    from mlframe.feature_selection.filters.discretization import _partition_edges_gpu as PE

    calls = []
    real = cp.isfinite

    def _spy(a, *args, **kw):
        """Count the finite passes over a whole block."""
        if getattr(a, "ndim", 0) == 2:
            calls.append(a.shape)
        return real(a, *args, **kw)

    monkeypatch.setattr(cp, "isfinite", _spy)
    rng = np.random.default_rng(4)
    x = rng.standard_normal((20000, 30)).astype(np.float32)
    assert PE.quantile_order_stats_device(np.asfortranarray(x), 10) is not None
    assert calls == []
    x[777, 11] = np.inf
    assert PE.quantile_order_stats_device(np.asfortranarray(x), 10) is None
