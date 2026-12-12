"""The device codes of tied-edge columns equal the numpy rule of ``quantile_bin_batched``."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._quantile_tied_codes_gpu import tied_quantile_codes_device


def _numpy_codes(arr, nbins):
    """The per-column numpy rule of ``quantile_bin_batched`` for tied columns."""
    edges = np.quantile(arr, np.linspace(0.0, 1.0, nbins + 1), axis=0)
    out = np.zeros(arr.shape, dtype=np.int64)
    for j in range(arr.shape[1]):
        ce = np.unique(edges[:, j])
        if ce.size <= 2:
            if ce.size == 2:
                out[:, j] = arr[:, j] >= ce[1]
            continue
        out[:, j] = np.searchsorted(ce[1:-1], arr[:, j], side="right")
    return out


def test_tied_codes_equal_numpy_rule():
    """Few-level, binary, constant, rounded-normal and skewed columns give the same codes."""
    pytest.importorskip("cupy")
    rng = np.random.default_rng(1)
    n = 4000
    cols = [rng.integers(0, 3, n), rng.integers(0, 2, n), np.full(n, 4.0), rng.integers(0, 6, n), (rng.standard_normal(n) > 0.5) * 1.0, np.round(rng.standard_normal(n), 1)]
    arr = np.stack(cols, 1).astype(np.float64)
    got = tied_quantile_codes_device(arr, 10, np.int64)
    assert got is not None
    want = _numpy_codes(arr, 10)
    assert np.array_equal(got, want), np.argwhere(got != want)[:5]


def test_float32_columns_equal_numpy_double_rule():
    """A float32 block (radix selection, edges interpolated in double) gives the codes numpy gets from the same values in double."""
    pytest.importorskip("cupy")
    rng = np.random.default_rng(5)
    n = 6000
    arr32 = np.column_stack([rng.integers(0, 4, n), np.round(rng.standard_normal(n), 1), rng.integers(0, 7, n), (rng.standard_normal(n) > 1) * 1.0]).astype(np.float32)
    got = tied_quantile_codes_device(arr32, 10, np.int64)
    assert got is not None
    want = _numpy_codes(arr32.astype(np.float64), 10)
    assert np.array_equal(got, want), np.argwhere(got != want)[:5]
