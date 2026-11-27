"""The fused one-variable relevance kernel reports out-of-range codes instead of writing past its histogram."""

import numpy as np

from mlframe.feature_selection.filters._numba_utils_cross_module import _relevance_mi_1var_fused


def _data(n=2000, nb=6, k=3, seed=0):
    """Codes of one column, target classes and their frequencies."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, nb, (n, 2)).astype(np.int64)
    y = rng.integers(0, k, n).astype(np.int64)
    return x, y, np.bincount(y, minlength=k) / n


def test_in_range_codes_give_the_same_mi_whatever_the_declared_bins_above_the_range():
    """Declaring more bins than the codes use changes nothing."""
    x, y, fy = _data()
    a = _relevance_mi_1var_fused(x, 0, 6, y, fy)
    b = _relevance_mi_1var_fused(x, 0, 11, y, fy)
    assert a == b and a[1] == 6


def test_code_beyond_declared_bins_is_reported_not_written():
    """A code at the declared bin count, a negative code and a class beyond the frequencies each return (-1, -1)."""
    x, y, fy = _data()
    assert _relevance_mi_1var_fused(x, 0, 5, y, fy) == (-1.0, -1)
    x2 = x.copy()
    x2[7, 0] = -1
    assert _relevance_mi_1var_fused(x2, 0, 6, y, fy) == (-1.0, -1)
    assert _relevance_mi_1var_fused(x, 0, 6, y, fy[:2]) == (-1.0, -1)
