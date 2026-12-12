"""``packed_f32_argsort`` gives the stable order of ``cupy.argsort`` per row, ties and signed zeros included."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._device_sort_safe import packed_f32_argsort


def test_equals_stable_argsort_with_ties_negatives_and_signed_zeros():
    """Rows with heavy ties, negative values, ``-0.0`` and ``0.0`` mixed, infinities."""
    rng = np.random.default_rng(0)
    x = rng.integers(-5, 6, (7, 3000)).astype(np.float32)
    x[1, ::7] = -0.0
    x[2, 5::11] = 0.0
    x[3] = rng.standard_normal(3000).astype(np.float32) * 1e6
    x[4, 10] = np.inf
    x[4, 20] = -np.inf
    xd = cp.asarray(x)
    got = cp.asnumpy(packed_f32_argsort(cp, xd))
    for j in range(x.shape[0]):
        want = np.argsort(x[j], kind="stable")
        assert np.array_equal(got[j], want), j


def test_nan_of_either_sign_sorts_last_in_row_order():
    """Every NaN, whatever its sign bit, sorts after +inf and keeps row order, as ``np.argsort`` does."""
    rng = np.random.default_rng(1)
    x = rng.integers(-3, 4, (5, 4000)).astype(np.float32)
    x[:, 7] = np.nan
    x[:, 900] = np.float32(np.nan).view(np.uint32) | np.uint32(0x80000000)  # a NaN with the sign bit set
    x[:, 901] = np.float32(np.nan).view(np.uint32) | np.uint32(0x80000000)
    x[2, 3] = np.inf
    xd = cp.asarray(x.view(np.float32))
    got = cp.asnumpy(packed_f32_argsort(cp, xd))
    want = np.stack([np.argsort(row, kind="stable") for row in x])
    assert got.shape == want.shape == x.shape
    bad = np.flatnonzero((got != want).any(axis=1))
    assert bad.size == 0, f"rows whose order differs from np.argsort: {bad.tolist()}"


def test_fused_kernels_equal_the_unfused_expression():
    """The fused key and row-id kernels give the order of ``packed_f32_argsort_v1`` on a block with ties and signed zeros."""
    from mlframe.feature_selection.filters._device_sort_safe import packed_f32_argsort_v1

    rng = np.random.default_rng(2)
    x = np.round(rng.standard_normal((9, 20000)) * 20).astype(np.float32)
    x[3, ::5] = -0.0
    xd = cp.asarray(x)
    assert np.array_equal(cp.asnumpy(packed_f32_argsort(cp, xd)), cp.asnumpy(packed_f32_argsort_v1(cp, xd)))


def test_long_vector_argsort_takes_the_packed_route_and_equals_the_per_vector_order(monkeypatch):
    """A long float32 block is ordered by one packed sort (the per-vector loop is not entered) and the order is the per-vector one; a strided block still goes through the loop."""
    from mlframe.feature_selection.filters import _device_sort_safe as safe

    rng = np.random.default_rng(3)
    x = np.round(rng.standard_normal((6, 100000)) * 30).astype(np.float32)
    xd = cp.asarray(x)
    want = np.stack([np.argsort(r, kind="stable") for r in x])
    calls = []
    real = safe._sorted_per_vector
    monkeypatch.setattr(safe, "_sorted_per_vector", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert np.array_equal(cp.asnumpy(safe.device_argsort(xd, axis=1)), want)
    assert not calls
    strided = cp.asarray(np.ascontiguousarray(x.T)).T  # (6, 100000) view with a column-major layout
    assert np.array_equal(cp.asnumpy(safe.device_argsort(strided, axis=1)), want)
    assert calls
