"""The NumPy twin of the family gate's permutation filler gives the loop's Fisher-Yates rows bit for bit, in either JIT mode."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _family_maxt_gate as gate


def _loop():
    """The loop kernel: the compiled dispatcher itself (its ``py_func`` would hand compiled helpers a Python int past int64), the saved interpreted original when the module bound the twin in its place."""
    fn = gate._fill_permutations
    return fn if hasattr(fn, "py_func") else gate._fill_permutations_loop


@pytest.mark.parametrize("m, n", [(1, 2), (3, 7), (8, 64), (5, 301)])
@pytest.mark.parametrize("dtype", [np.uint16, np.int32])
def test_twin_equals_the_loop(m, n, dtype):
    """Row counts and lengths around tiny and odd shapes, both index dtypes the cache uses."""
    want = np.empty((m, n), dtype=dtype)
    got = np.empty((m, n), dtype=dtype)
    _loop()(want, 12345)
    gate._fill_permutations_numpy(got, 12345)
    assert np.array_equal(got, want)
    assert bool(len(got)) and all(np.array_equal(np.sort(r), np.arange(n)) for r in got)


def test_a_large_seed_wraps_like_the_loop():
    """A base seed near 2**31 plus the row offset is the same 64-bit state in both."""
    want = np.empty((4, 40), dtype=np.int32)
    got = np.empty((4, 40), dtype=np.int32)
    _loop()(want, 2**31 - 2)
    gate._fill_permutations_numpy(got, 2**31 - 2)
    assert np.array_equal(got, want)
