"""The batched heavy-tail flags equal the exact per-column gate on the same columns; a column the cache does not hold takes the exact gate."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _columns(seed=0):
    """Clean, spike-contaminated, heavy-tailed and NaN-holding columns of one length."""
    rng = np.random.default_rng(seed)
    n = 40_000
    cols = []
    for k in range(16):
        x = rng.standard_normal(n)
        if k % 3 == 0:
            x[rng.integers(0, n, 6)] *= 1000.0
        if k % 4 == 1:
            x = np.exp(rng.standard_normal(n))
        if k % 5 == 2:
            x[::97] = np.nan
        cols.append(x)
    return cols


def test_batched_flags_equal_the_exact_gate():
    """Every column the batch stores answers True/False as the exact gate does."""
    import mlframe.feature_selection.filters.hermite_fe._hermite_robust as R

    cols = _columns()
    R._HEAVY_TAIL_FLAGS.clear()
    stored = R.precompute_heavy_tail_flags(cols)
    assert stored == len(cols)
    mismatches = [i for i, c in enumerate(cols) if R._detect_heavy_tail(c) != R._detect_heavy_tail_exact(c)]
    assert mismatches == []


def test_a_column_outside_the_cache_takes_the_exact_gate():
    """A miss (an unseen column) answers as the exact gate, not from a stale entry."""
    import mlframe.feature_selection.filters.hermite_fe._hermite_robust as R

    R._HEAVY_TAIL_FLAGS.clear()
    x = np.random.default_rng(9).standard_normal(5000)
    assert R._detect_heavy_tail(x) == R._detect_heavy_tail_exact(x)
