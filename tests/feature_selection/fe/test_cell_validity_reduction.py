"""The device cell-validity statistics as one reduction: the same expressions run on numpy (the host reference) agree with a plain per-column loop."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from mlframe.feature_selection.filters._cell_validity_gpu import cell_validity_device, cell_validity_gpu

#: numpy wearing the cupy names the validity code uses (``asnumpy`` is the identity on host).
_HOST = SimpleNamespace(
    zeros=np.zeros,
    bool_=np.bool_,
    float64=np.float64,
    ascontiguousarray=np.ascontiguousarray,
    isfinite=np.isfinite,
    mean=np.mean,
    var=np.var,
    sqrt=np.sqrt,
    concatenate=np.concatenate,
    asnumpy=np.asarray,
)


def _block(n: int, dtype: type) -> np.ndarray:
    """A row-major block with a finite column, a column with a NaN, an infinite column, a constant column and a tiny-spread column."""
    rng = np.random.default_rng(3)
    cols = [
        rng.normal(2.0, 3.0, n),
        rng.lognormal(0.0, 1.0, n),
        rng.normal(size=n),
        np.full(n, 1.5),
        rng.normal(size=n) * 1e-14,
    ]
    cols[2][n // 2] = np.nan
    cols[4][7] = np.inf
    return np.column_stack(cols).astype(dtype)


def _loop_reference(block: np.ndarray, min_std: float) -> "tuple[np.ndarray, np.ndarray]":
    """Per column, in plain Python: finiteness, the mean and the two-pass population standard deviation of the finite values in float64."""
    usable, mean = [], []
    for j in range(block.shape[1]):
        col = [float(v) for v in block[:, j]]
        finite = all(math.isfinite(v) for v in col)
        mu = math.fsum(col) / len(col)
        var = math.fsum((v - mu) ** 2 for v in col) / len(col) if finite else math.nan
        usable.append(finite and math.sqrt(var) > min_std)
        mean.append(mu)
    return np.asarray(usable, dtype=bool), np.asarray(mean, dtype=np.float64)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_reduction_matches_the_per_column_loop(dtype):
    """Usable flags agree exactly with the loop reference and the means within float64 rounding."""
    block = _block(5000, dtype)
    usable, mean = cell_validity_device(_HOST, block)
    ref_usable, ref_mean = _loop_reference(block.astype(np.float64), 1e-12)
    np.testing.assert_array_equal(np.asarray(usable), ref_usable)
    finite_cols = np.isfinite(block.astype(np.float64)).all(axis=0)
    np.testing.assert_allclose(np.asarray(mean)[finite_cols], ref_mean[finite_cols], rtol=1e-9, atol=1e-12)
    assert list(np.asarray(usable)) == [True, True, False, False, False]


def test_the_host_read_returns_the_same_vectors_as_the_device_form():
    """The one-read wrapper returns the flags as bool and the means as float64, equal to the reduction's own values."""
    block = _block(800, np.float64)
    usable, mean = cell_validity_gpu(_HOST, block)
    dev_usable, dev_mean = cell_validity_device(_HOST, block)
    assert usable.dtype == bool and mean.dtype == np.float64
    np.testing.assert_array_equal(usable, np.asarray(dev_usable))
    np.testing.assert_array_equal(mean, np.asarray(dev_mean))


def test_empty_blocks_give_empty_statistics():
    """No rows or no columns: nothing is usable and the means are empty or zero, without a reduction."""
    usable, mean = cell_validity_gpu(_HOST, np.zeros((0, 3)))
    assert usable.shape == (3,) and not usable.any() and mean.shape == (3,)
    usable, mean = cell_validity_gpu(_HOST, np.zeros((4, 0)))
    assert usable.shape == (0,) and mean.shape == (0,)
