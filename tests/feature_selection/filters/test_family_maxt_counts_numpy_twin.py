"""The NumPy twins of ``mi_all_columns_counts`` and ``column_bin_bitsets`` (family-wise null kernels) give the loops' values bit for bit, in either JIT mode."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _family_maxt_null_v2_njit as fm


def _loop(name: str):
    """The loop body of a kernel: the dispatcher's ``py_func`` when compiled, the saved original when the module bound the twin in its place."""
    fn = getattr(fm, name)
    return fn.py_func if hasattr(fn, "py_func") else getattr(fm, name + "_loop")


@pytest.mark.parametrize("n, n_y", [(64, 2), (200, 3), (1000, 5)])
def test_mi_all_columns_counts_twin_is_bit_equal(n, n_y):
    """Columns with different bin counts, labels with several classes, a row count at and off a multiple of 64."""
    rng = np.random.default_rng(n)
    n_x = np.array([2, 5, 9, 3], dtype=np.int64)
    cols = np.stack([rng.integers(0, int(b), n) for b in n_x]).astype(np.int8)
    y = rng.integers(0, n_y, n).astype(np.int64)
    got = fm._mi_all_columns_counts_numpy(cols, n_x, y, n_y)
    want = _loop("mi_all_columns_counts")(cols, n_x, y, n_y)
    assert np.array_equal(got, want)


@pytest.mark.parametrize("n", [1, 63, 64, 65, 300])
def test_column_bin_bitsets_twin_is_bit_equal(n):
    """Row counts below, at and past the 64-bit word edge; bins beyond a column's own bin count stay empty."""
    rng = np.random.default_rng(n)
    cap = 6
    n_x = np.array([2, 6, 4], dtype=np.int64)
    cols = np.stack([rng.integers(0, int(b), n) for b in n_x]).astype(np.int8)
    got = fm._column_bin_bitsets_numpy(cols, n_x, cap)
    want = _loop("column_bin_bitsets")(cols, n_x, cap)
    assert got.dtype == np.uint64 and got.shape == want.shape
    assert np.array_equal(got, want)
