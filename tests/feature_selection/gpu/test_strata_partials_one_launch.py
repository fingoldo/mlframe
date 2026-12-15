"""The strata kernels' block partials are summed by one finishing launch: the occupied-cell counts equal the reduction chain's exactly, the entropies up to the order of the double sum."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # pragma: no cover - no device
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _cmi_null_strata_gpu as strata
from mlframe.feature_selection.filters import _cmi_null_strata_wide_gpu as wide


@pytest.mark.parametrize("P,b1,b2", [(1, 1, 0), (3, 31, 0), (9, 33, 0), (17, 300, 0), (5, 40, 3), (8, 1, 70)])
def test_partials_sum_equals_the_chain(P, b1, b2):
    """Rows and widths around the warp size and the 8-rows-a-block grid, with and without the second set."""
    rng = np.random.default_rng(P * 1000 + b1 + b2)
    h1 = cp.asarray(rng.random((P, b1)))
    k1 = cp.asarray(rng.integers(0, 5000, (P, b1)).astype(np.int32))
    h2 = cp.asarray(rng.random((P, b2))) if b2 else None
    k2 = cp.asarray(rng.integers(0, 5000, (P, b2)).astype(np.int32)) if b2 else None
    h, k = strata.partials_sum(cp, h1, k1, h2, k2)
    ref_h, ref_k = h1.sum(axis=1), k1.sum(axis=1, dtype=cp.int64)
    if b2:
        ref_h, ref_k = ref_h + h2.sum(axis=1), ref_k + k2.sum(axis=1, dtype=cp.int64)
    assert h.dtype == cp.float64 and k.dtype == cp.int64 and h.shape == (P,)
    np.testing.assert_array_equal(cp.asnumpy(k), cp.asnumpy(ref_k))
    np.testing.assert_allclose(cp.asnumpy(h), cp.asnumpy(ref_h), rtol=1e-14, atol=0)


def _strata(rng, n, S):
    """Sorted stratum ranks with every one of the ``S`` strata present, and the run starts."""
    z = np.sort(np.concatenate([np.arange(S), rng.integers(0, S, n - S)])).astype(np.int32)
    starts = np.zeros(S + 1, np.int32)
    starts[1:] = np.cumsum(np.bincount(z, minlength=S))
    return cp.asarray(z), cp.asarray(starts)


@pytest.mark.parametrize("rows", [False, True])
def test_joint_entropy_matches_a_host_count(rows):
    """``strata_joint_entropy`` over many blocks of strata: the occupied cells equal a host count exactly, the entropy up to rounding."""
    rng = np.random.default_rng(7)
    n, S, P, kx, ky = 20000, 2000, 4, 4, 3
    z, starts = _strata(rng, n, S)
    xs = rng.integers(0, kx, (P, n)).astype(np.uint8)
    ys = rng.integers(0, ky, n).astype(np.uint8)
    h, k = strata.strata_joint_entropy(cp, cp.asarray(xs), cp.asarray(ys), starts, kx, ky, z if rows else None)
    zh = cp.asnumpy(z)
    for p in range(P):
        cells = np.unique((zh.astype(np.int64) * kx + xs[p]) * ky + ys, return_counts=True)[1]
        q = cells / n
        assert int(k[p]) == cells.size
        assert float(h[p]) == pytest.approx(float(-(q * np.log(q)).sum()), rel=1e-12)


def test_wide_route_sums_short_and_long_strata_in_one_launch(monkeypatch):
    """The wide route with long strata present: one finishing launch adds both sets; counts and entropy match a host count."""
    calls = []
    real = strata.partials_sum

    def spy(*a, **kw):
        """Record the finishing call."""
        calls.append(len(a))
        return real(*a, **kw)

    monkeypatch.setattr(wide, "partials_sum", spy)
    rng = np.random.default_rng(3)
    n, S, P, kx, ky = 30000, 600, 3, 20, 20
    z, starts = _strata(rng, n, S)
    xs = rng.integers(0, kx, (P, n)).astype(np.uint8)
    ys = rng.integers(0, ky, n).astype(np.uint8)
    ent = strata._entropy_table(cp, n)
    h, k = wide.wide_joint_entropy(cp, cp.asarray(xs), cp.asarray(ys), starts, kx, ky, ent)
    assert calls == [5]  # both sets in one call
    zh = cp.asnumpy(z)
    for p in range(P):
        cells = np.unique((zh.astype(np.int64) * kx + xs[p]) * ky + ys, return_counts=True)[1]
        q = cells / n
        assert int(k[p]) == cells.size
        assert float(h[p]) == pytest.approx(float(-(q * np.log(q)).sum()), rel=1e-12)
