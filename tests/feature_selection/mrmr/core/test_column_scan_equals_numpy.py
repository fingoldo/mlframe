"""``scan_columns`` (host and device, strided views of one matrix or separate columns) equals the numpy tests it replaced: all finite, minimum and maximum of the finite values."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _column_scan as scan


def _reference(cols):
    """The per-column numpy answers."""
    fin = np.array([bool(np.isfinite(c).all()) for c in cols])
    lo = np.array([float(np.min(c[np.isfinite(c)])) if np.isfinite(c).any() else np.inf for c in cols])
    hi = np.array([float(np.max(c[np.isfinite(c)])) if np.isfinite(c).any() else -np.inf for c in cols])
    return fin, lo, hi


def _columns(kind):
    """Views of one (n, K) matrix (the layout of a frame built from a 2-D array) or independent columns, with a NaN, an inf, a constant and an all-NaN column."""
    rng = np.random.default_rng(0)
    n, k = 3000, 24
    m = rng.standard_normal((n, k)).astype(np.float32)
    m[5, 2] = np.nan
    m[9, 4] = np.inf
    m[:, 6] = 3.0
    m[:, 8] = np.nan
    if kind == "views":
        return [m[:, j] for j in range(k)]
    return [np.ascontiguousarray(m[:, j]) for j in range(k)]


@pytest.mark.parametrize("kind", ["views", "separate"])
@pytest.mark.parametrize("backend", ["host", "device"])
def test_scan_equals_numpy(kind, backend):
    """Every backend and layout gives the numpy flags and ends (ends compared where the column is finite)."""
    if backend == "device":
        pytest.importorskip("cupy")
    cols = _columns(kind)
    fin, lo, hi = (scan._scan_host if backend == "host" else scan._scan_device)(cols)
    rf, rl, rh = _reference(cols)
    assert np.array_equal(fin, rf)
    assert np.array_equal(lo[rf], rl[rf]) and np.array_equal(hi[rf], rh[rf])


def test_finite_non_constant_mask():
    """The constant, NaN, inf and all-NaN columns drop; the others stay."""
    mask = scan.finite_non_constant(_columns("views"))
    assert [j for j, ok in enumerate(mask.tolist()) if not ok] == [2, 4, 6, 8]


@pytest.mark.parametrize("kind", ["views", "separate"])
@pytest.mark.parametrize("device", [False, True])
def test_variances_equal_numpy_float64(kind, device):
    """Shifted one-pass sums give ``np.var`` of the float64 values to rounding; a column with a non-finite value is NaN."""
    if device:
        pytest.importorskip("cupy")
    cols = _columns(kind)
    got = scan.column_variances(cols, device=device)
    want = np.array([np.var(c.astype(np.float64)) for c in cols])
    ok = np.isfinite(want)
    assert np.allclose(got[ok], want[ok], rtol=1e-9)
    assert np.isnan(got[~ok]).all()


def test_host_loose_variances_stack_in_blocks(monkeypatch):
    """The host route stacks loose columns at most ``_BLOCK_BYTES`` at a time (one stack of every column took 6.3 GB at 1000000 rows) and still gives ``np.var``."""
    cols = _columns("separate")
    n = int(cols[0].shape[0])
    monkeypatch.setattr(scan, "_BLOCK_BYTES", 5 * n * 4)
    seen = []
    real = scan._variance_rows_njit

    def spy(mat_t, shift, v):
        """Record the rows of each stacked block."""
        seen.append(int(mat_t.shape[0]))
        return real(mat_t, shift, v)

    monkeypatch.setattr(scan, "_variance_rows_njit", spy)
    got = scan.column_variances(cols, device=False)
    assert seen and max(seen) <= 5 and sum(seen) == len(cols)
    want = np.array([np.var(c.astype(np.float64)) for c in cols])
    ok = np.isfinite(want)
    assert np.allclose(got[ok], want[ok], rtol=1e-9)
    assert np.isnan(got[~ok]).all()
