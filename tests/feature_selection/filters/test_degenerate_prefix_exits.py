"""The degenerate-column audit settles a column from its first rows when it can: a float column with two distinct values in its prefix is not constant
without the placement choice, a column with a present first entry is not all-NaN without a full pass; the other columns keep the full check."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _mrmr_degenerate as D
from mlframe.feature_selection.filters import _mrmr_degenerate_ktc as K


def test_prefix_settles_a_varying_column_without_the_dispatch(monkeypatch):
    """Two distinct values in the prefix answer False and the dispatched kernel is not called."""
    monkeypatch.setattr(K, "_auto", lambda *a, **k: pytest.fail("the dispatched kernel ran for a column its prefix settles"))
    x = np.random.default_rng(0).normal(size=100_000)
    assert K.float_is_constant_auto(x) is False
    x2 = np.full(50_000, 2.0)
    x2[:10] = np.nan
    x2[17] = 3.0
    assert K.float_is_constant_auto(x2) is False


@pytest.mark.parametrize(
    "values, expected",
    [
        (np.r_[np.full(5000, 1.5), [2.5]], False),  # constant prefix, a different value at the end
        (np.where(np.arange(5000) % 7 == 0, np.nan, 4.0), True),  # constant with NaN holes
        (np.full(300, np.nan), False),  # all NaN: not constant (reported as all_nan)
        (np.r_[np.full(300, np.inf), [-np.inf]], False),
        (np.full(10, 0.0), True),
    ],
)
def test_columns_the_prefix_does_not_settle_keep_the_full_check(monkeypatch, values, expected):
    """A column whose prefix is constant (or empty of values) goes to the dispatched kernel and gets its exact answer."""
    calls = []
    real = K._auto
    monkeypatch.setattr(K, "_auto", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert K.float_is_constant_auto(values) is expected
    assert calls == [1]
    assert D._is_constant(values) is expected


def test_is_all_nan_exits_on_a_present_first_entry_and_keeps_the_full_check():
    """A present first entry is not all-NaN; a leading NaN keeps the full check."""
    assert D._is_all_nan(np.r_[[1.0], np.full(10, np.nan)]) is False
    assert D._is_all_nan(np.full(10, np.nan)) is True
    assert D._is_all_nan(np.r_[np.full(10, np.nan), [0.0]]) is False
    assert D._is_all_nan(np.array([], dtype=np.float64)) is False
    assert D._is_all_nan(np.array([complex(np.nan, 0), complex(np.nan, 0)])) is True
