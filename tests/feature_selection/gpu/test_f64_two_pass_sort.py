"""Double rows are sorted by two stable radix passes (value key, then column) instead of cupy's comparison merge sort; the order is cupy's, ties, ``-0.0`` and NaN included.

Also covers the two double-precision consumers fixed with it: the warp scorer's held-out quantiles from the radix select (no row sort) and the KSG block scaling's square.
"""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _device_sort_safe as dss


def _device_ok() -> bool:
    """Whether a CUDA device answers."""
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # no driver: skipped
        return False


pytestmark = pytest.mark.skipif(not _device_ok(), reason="no CUDA device")


@pytest.mark.parametrize("shape", [(3, 7), (40, 1000), (5, 90_000)])
@pytest.mark.parametrize("ties", [False, True])
def test_two_pass_equals_cupy_argsort(shape, ties):
    """The two-pass order equals ``cupy.argsort(axis=1)`` with ties, signed zeros, infinities and NaN in the rows."""
    rng = np.random.default_rng(5)
    x = rng.standard_normal(shape)
    if ties:
        x = np.round(x, 1)
    x[0, : min(3, shape[1])] = np.nan
    x[-1, :2] = -0.0
    x[-1, 2:4] = 0.0
    x[1 % shape[0], -1] = np.inf
    x[1 % shape[0], 0] = -np.inf
    a = cp.asarray(x)
    got = dss.two_pass_f64_argsort(cp, a)
    assert got.dtype == cp.int64 and got.shape == a.shape
    assert cp.array_equal(got, cp.argsort(a, axis=1))


def test_route_takes_large_double_rows_only(monkeypatch):
    """``device_argsort`` / ``device_sort`` route a large double row sort through the two passes (asserted by a counter) with cupy's result; float32, small and column sorts do not."""
    calls = []
    orig = dss.two_pass_f64_argsort
    monkeypatch.setattr(dss, "two_pass_f64_argsort", lambda cp_, a: calls.append(a.shape) or orig(cp_, a))
    a = cp.asarray(np.round(np.random.default_rng(6).standard_normal((50, 10_000)), 2))
    assert cp.array_equal(dss.device_argsort(a, axis=1), cp.argsort(a, axis=1))
    assert cp.array_equal(dss.device_sort(a, axis=-1), cp.sort(a, axis=-1))
    assert calls == [(50, 10_000), (50, 10_000)]
    dss.device_argsort(a[:, :100], axis=1)
    dss.device_argsort(a.astype(cp.float32), axis=1)
    dss.device_argsort(cp.ascontiguousarray(a.T), axis=0)
    assert len(calls) == 2
    monkeypatch.setenv("MLFRAME_F64_TWO_PASS_SORT", "0")
    dss.device_argsort(a, axis=1)
    assert len(calls) == 2


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_warp_full_row_quantiles_equal_the_sorted_form(dtype):
    """The warp scorer's held-out quantiles from the radix select equal the sorted-row form bit for bit (ties included)."""
    from mlframe.feature_selection.filters._oof_warp_gpu import _full_row_quantiles, _row_quantiles

    rng = np.random.default_rng(7)
    x = rng.standard_normal((30, 5001)).astype(dtype)
    x[:5] = np.round(x[:5], 1)
    a = cp.asarray(x)
    probs = np.linspace(0.0, 1.0, 11)[1:-1]
    want = _row_quantiles(cp, cp.sort(a, axis=1), cp.full(30, 5001, dtype=cp.int64), probs)
    got = _full_row_quantiles(cp, a, probs)
    assert got.dtype == cp.float64
    assert cp.array_equal(got, want)


def test_ksg_block_scaling_matches_the_host():
    """The KSG block scaling (``cp.square`` of the deviations, no double ``pow``) equals the host's ``_prepare_columns`` to rounding far below the 1e-10 noise."""
    from mlframe.feature_selection.filters._ksg_cd_fast import _prepare_columns
    from mlframe.feature_selection.filters._ksg_cd_gpu import _prepare_block_device

    rng = np.random.default_rng(8)
    X = rng.standard_normal((4000, 6)).astype(np.float32) * np.array([1, 10, 1e-3, 1, 5, 0], dtype=np.float32)
    draw = rng.standard_normal(4000)
    want = _prepare_columns(X.astype(np.float64), draw)
    got = cp.asnumpy(_prepare_block_device(cp, cp.asarray(np.ascontiguousarray(X.T)), cp.asarray(draw), None)).T
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)
