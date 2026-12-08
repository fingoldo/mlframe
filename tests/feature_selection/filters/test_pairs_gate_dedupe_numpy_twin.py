"""The NumPy twin of the pair gate's column fingerprints gives the kernel's 64-bit values bit for bit, and ``distinct_columns`` finds the same copies through it."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_gate_dedupe as dd


def _multipliers(n: int, seed: int = 0) -> "tuple[np.ndarray, np.ndarray]":
    """The two odd 64-bit row multipliers ``distinct_columns`` draws."""
    rng = np.random.default_rng(seed)
    return rng.integers(1, 2**62, n, dtype=np.uint64) | np.uint64(1), rng.integers(1, 2**62, n, dtype=np.uint64) | np.uint64(1)


@pytest.mark.parametrize("dtype", [np.int8, np.int32])
@pytest.mark.parametrize("k", [3, 256, 300])
def test_twin_equals_the_kernel_body(dtype, k):
    """Column counts below, at and past the chunk width (256): the same uint64 pairs as the kernel's Python body (its scalar overflow warnings are the wraparound the twin reproduces)."""
    rng = np.random.default_rng(k)
    codes = rng.integers(0, 100, (60, k)).astype(dtype)
    mul_a, mul_b = _multipliers(60)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        want = dd._column_fingerprints.py_func(codes, mul_a, mul_b)
    got = dd._column_fingerprints_numpy(codes, mul_a, mul_b)
    assert got.dtype == np.uint64 and got.shape == (k, 2)
    assert np.array_equal(got, want)


def test_distinct_columns_finds_the_copies_through_the_twin(monkeypatch):
    """With the interpreter switch on, a matrix with repeated columns gives their first-occurrence ``keep`` and ``inverse``."""
    monkeypatch.setattr(dd.numba.config, "DISABLE_JIT", True)
    rng = np.random.default_rng(1)
    base = rng.integers(0, 50, (200, 300)).astype(np.int8)
    base[:, 150] = base[:, 3]
    base[:, 299] = base[:, 3]
    keep, inverse = dd.distinct_columns(base)
    assert 150 not in keep and 299 not in keep and 3 in keep
    assert inverse[150] == inverse[3] == inverse[299]
    assert keep.size == 298
