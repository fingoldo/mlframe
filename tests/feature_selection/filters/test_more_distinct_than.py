"""``more_distinct_than`` answers ``nunique(dropna=True) > cap`` as pandas does, and the target-dependent column scan uses it instead of hashing columns."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._fast_host_ops import more_distinct_than
from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages import _binning


def _cases(rng):
    """Arrays of every kind the scan takes: continuous, low cardinality, NaN-only, signed zeros, integers, unsigned, booleans, empty."""
    n = 3000
    yield rng.standard_normal(n).astype(np.float32)
    yield rng.standard_normal(n)
    yield np.round(rng.standard_normal(n) * 4).astype(np.float32)
    low = rng.integers(0, 30, n).astype(np.float64)
    low[rng.random(n) < 0.3] = np.nan
    yield low
    yield np.full(n, np.nan)
    yield np.array([0.0, -0.0, 1.0, np.nan] * 50)
    yield rng.integers(0, 33, n).astype(np.int8)
    yield rng.integers(0, 32, n).astype(np.int64)
    yield rng.integers(0, 1000, n).astype(np.uint16)
    yield rng.random(n) < 0.5
    yield np.empty(0, dtype=np.float32)


@pytest.mark.parametrize("cap", [0, 1, 2, 31, 32, 33])
def test_matches_pandas_nunique(cap):
    """For every array kind and cap, the answer is ``pd.Series(a).nunique(dropna=True) > cap``."""
    cases = list(_cases(np.random.default_rng(cap)))
    assert cases
    for a in cases:
        assert more_distinct_than(a, cap) == (pd.Series(a).nunique(dropna=True) > cap), (a.dtype, cap)


def test_other_kinds_are_left_to_pandas():
    """Datetimes, objects, float16 and 2-D arrays return ``None``: the caller counts them with pandas."""
    assert more_distinct_than(np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[D]"), 1) is None
    assert more_distinct_than(np.array(["a", "b"], dtype=object), 1) is None
    assert more_distinct_than(np.zeros(4, dtype=np.float16), 1) is None
    assert more_distinct_than(np.zeros((2, 2)), 1) is None


def test_binning_scan_no_longer_hashes_numeric_columns(monkeypatch):
    """``_has_more_than_distinct`` decides numeric arrays without ``pd.unique``, and still counts a datetime array with it, with the same answers."""
    calls = []
    real = pd.unique
    monkeypatch.setattr(pd, "unique", lambda v: calls.append(1) or real(v))
    rng = np.random.default_rng(0)
    assert _binning._has_more_than_distinct(rng.standard_normal(10000).astype(np.float32), 32)
    assert not _binning._has_more_than_distinct(rng.integers(0, 20, 10000).astype(np.int8), 32)
    assert calls == []
    dates = np.arange(50).astype("datetime64[D]")
    assert _binning._has_more_than_distinct(dates, 32)
    assert calls
