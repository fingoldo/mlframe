"""Regression test for audit 12-F57: bench cache keys must change with the data values and the code."""
import numpy as np
import pandas as pd

from mlframe.feature_selection._benchmarks.fs_hybrid._cache_fingerprint import cache_fingerprint


def _one(x):
    """Return x unchanged (first fingerprinted function)."""
    return x


def _two(x):
    """Return x doubled (second fingerprinted function)."""
    return 2 * x


def test_same_shape_different_values_gives_different_key():
    """A regenerated frame of identical shape must not reuse the old cache entry."""
    a = pd.DataFrame(np.arange(6.0).reshape(3, 2), columns=["a", "b"])
    b = a.copy()
    b.iloc[1, 1] += 1e-9
    assert cache_fingerprint((a,)) != cache_fingerprint((b,))
    assert cache_fingerprint((a,)) == cache_fingerprint((a.copy(),))


def test_code_change_and_target_change_change_the_key():
    """Different selector source or a different target gives a different key."""
    a = pd.DataFrame({"a": [1.0, 2.0]})
    assert cache_fingerprint((a,), code=(_one,)) != cache_fingerprint((a,), code=(_two,))
    assert cache_fingerprint((a, pd.Series([0, 1]))) != cache_fingerprint((a, pd.Series([1, 0])))
    assert cache_fingerprint((np.zeros(3),)) != cache_fingerprint((np.zeros(4),))
