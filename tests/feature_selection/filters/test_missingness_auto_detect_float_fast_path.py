"""``auto_detect_missing_cols`` counts a float column's NaNs on its array and keeps pandas ``isna()`` for the other dtypes; the picked columns equal the ``isna()`` rule's."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _missingness_fe as MF


def _reference(X, lo=0.01, hi=0.99):
    """The ``isna()`` rule on every column."""
    return [c for c in X.columns if lo <= X[c].isna().sum() / len(X) <= hi]


def test_picked_columns_equal_the_isna_rule():
    """float32 / float64 with NaN at several rates, an all-NaN column, an object and a nullable-integer column, a strided float column."""
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame(rng.standard_normal((n, 6)).astype(np.float32), columns=[f"x{i}" for i in range(6)])
    X.iloc[::50, 1] = np.nan  # 2 %
    X.iloc[::2, 2] = np.nan  # 50 %
    X.iloc[:, 3] = np.nan  # all
    X.iloc[::500, 4] = np.nan  # 0.2 %, under the floor
    X["f64"] = np.where(rng.random(n) < 0.1, np.nan, 1.0)
    X["obj"] = pd.Series(["a", None] * (n // 2), dtype=object)
    X["nullable"] = pd.array([1, None] * (n // 2), dtype="Int64")
    X["strided"] = np.asfortranarray(np.where(rng.random((n, 2)) < 0.3, np.nan, 2.0))[:, 0]
    got = MF.auto_detect_missing_cols(X)
    assert got == _reference(X)
    assert set(got) == {"x1", "x2", "f64", "obj", "nullable", "strided"}


def test_float_columns_skip_pandas_isna(monkeypatch):
    """A float column does not go through ``Series.isna``."""
    X = pd.DataFrame({"a": np.array([1.0, np.nan] * 100, dtype=np.float32)})
    monkeypatch.setattr(pd.Series, "isna", lambda self: (_ for _ in ()).throw(AssertionError("isna called")))
    assert MF.auto_detect_missing_cols(X) == ["a"]
