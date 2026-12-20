"""The radix interpolation kernel reads the order statistics in the type they were selected in: a float32 select feeds it without a widening copy, with the edges the widened
copy gave (the widening is exact, the interpolation is double in both)."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

pytestmark = pytest.mark.skipif(not _need_cuda(), reason="no usable CUDA device")


def _interp(cp, osv, bi, ai, w, K, ne):
    """The edges of one launch of the interpolation kernel compiled for ``osv``'s dtype."""
    from mlframe.feature_selection.filters._gpu_resident_select_kernels import _get_radix_interp_kernel

    edges = cp.empty((ne, K), dtype=cp.float64)
    total = ne * K
    _get_radix_interp_kernel(osv.dtype)(((total + 127) // 128,), (128,), (osv, bi, ai, w, np.int32(K), np.int32(ne), edges))
    return edges


def test_float32_order_statistics_give_the_edges_of_their_double_copy():
    """Float32 order statistics read directly equal the same statistics widened to double first, bit for bit."""
    import cupy as cp

    rng = np.random.default_rng(7)
    R, K, ne = 9, 37, 8
    osv32 = cp.asarray(rng.standard_normal((R, K)).astype(np.float32) * 1e3)
    bi = cp.asarray(np.arange(ne, dtype=np.int64))
    ai = cp.asarray(np.arange(1, ne + 1, dtype=np.int64))
    w = cp.asarray(rng.random(ne))
    got = _interp(cp, osv32, bi, ai, w, K, ne)
    want = _interp(cp, osv32.astype(cp.float64), bi, ai, w, K, ne)
    assert got.dtype == cp.float64
    assert cp.array_equal(got, want)


def test_the_select_quantiles_launch_no_widening_copy(monkeypatch):
    """The two-kernel quantile path hands the float32 order statistics to the interpolation as they are: no ``astype`` to double runs on them."""
    import cupy as cp

    from mlframe.feature_selection.filters import _gpu_resident_select as sel

    seen = []
    real_get = sel._get_radix_interp_kernel

    def spy(real=np.float64):
        """The kernel getter, the dtype it was asked for recorded."""
        seen.append(np.dtype(real))
        return real_get(real)

    monkeypatch.setattr(sel, "_get_radix_interp_kernel", spy)
    rng = np.random.default_rng(3)
    X = cp.asarray(rng.standard_normal((5000, 12)).astype(np.float32))
    got = sel._radix_quantiles(X, [0.25, 0.5, 0.75])
    assert got is not None, "the radix path applies to 12 finite float32 columns of 5000 rows"
    want = cp.percentile(X.astype(cp.float64), [25.0, 50.0, 75.0], axis=0)
    assert seen and all(d == np.float32 for d in seen), seen
    assert cp.allclose(got, want, rtol=0, atol=1e-12)
