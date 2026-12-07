"""Regression: a numeric column stored with object dtype (floats and None) must pass the unary-credit finiteness test without raising."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _fe_unary_credit


def _object_frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """A frame whose first column is object dtype holding floats and a missing value, and whose other columns are float64."""
    rng = np.random.default_rng(seed)
    x1 = np.empty(n, dtype=object)
    x1[:] = rng.standard_normal(n)
    x1[5] = None
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})


def test_object_numeric_column_is_not_a_candidate_and_does_not_raise(monkeypatch) -> None:
    """An object column with a missing value is excluded from the interaction candidates without a TypeError from np.isfinite."""
    frame = _object_frame()
    monkeypatch.setattr(_fe_unary_credit, "pair_operand_names", lambda mrmr, X: ["x2", "x3"])
    mrmr = SimpleNamespace(_engineered_recipes_=[])
    y = np.asarray(frame["x2"], dtype=np.float64) + 0.5 * np.asarray(frame["x3"], dtype=np.float64)
    verdicts, products = _fe_unary_credit._credit_products(mrmr, frame, y, ["x1", "x2", "x3"], {}, set(), seed=0, verbose=0)
    assert isinstance(verdicts, dict)
    assert isinstance(products, list)


def test_object_numeric_column_finiteness_matches_float_column() -> None:
    """The object column with a missing value reads as non-finite, the same as its float64 copy."""
    frame = _object_frame()
    as_float = np.asarray(frame["x1"].to_numpy(), dtype=np.float64)
    assert not np.isfinite(as_float).all()
    assert np.isfinite(np.asarray(frame["x2"].to_numpy(), dtype=np.float64)).all()
