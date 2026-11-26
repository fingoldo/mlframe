"""``stack_columns`` is ``np.ascontiguousarray(np.column_stack(...))`` made through transposed blocks."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._fast_host_ops import stack_columns


@pytest.mark.parametrize("k", [1, 7, 8, 9, 20])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
def test_equals_column_stack(k, dtype):
    """Same values, dtype and C layout for column counts around the block width."""
    rng = np.random.default_rng(0)
    cols = [(rng.standard_normal(1000) * 50).astype(dtype) for _ in range(k)]
    want = np.ascontiguousarray(np.column_stack(cols))
    got = stack_columns(cols)
    assert got.dtype == want.dtype and got.flags.c_contiguous and np.array_equal(got, want)


def test_mixed_dtypes_promote_like_column_stack():
    """int and float columns give the common dtype of ``column_stack``."""
    cols = [np.arange(10, dtype=np.int16), np.linspace(0, 1, 10, dtype=np.float32)]
    assert stack_columns(cols).dtype == np.column_stack(cols).dtype
