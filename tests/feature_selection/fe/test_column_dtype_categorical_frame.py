"""A frame with a pandas categorical column must not take the residual rescue (or the other numeric-column filters) down: ``np.issubdtype`` raises ``TypeError`` on ``CategoricalDtype``."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._column_dtype import is_number_dtype


@pytest.mark.parametrize(
    "dtype, expected",
    [
        (np.dtype("float32"), True),
        (np.dtype("int8"), True),
        (pd.Int64Dtype(), True),
        (pd.Float64Dtype(), True),
        (np.dtype("bool"), False),
        (np.dtype("O"), False),
        (pd.CategoricalDtype(["a", "b"]), False),
        (pd.StringDtype(), False),
    ],
)
def test_is_number_dtype(dtype, expected):
    """Numeric numpy and pandas nullable dtypes are numbers; bool, object, category and string are not, and none of them raises."""
    assert is_number_dtype(dtype) is expected


def test_residual_rescue_runs_beside_a_categorical_column(caplog):
    """The regression frame of the ablation, 12 numeric columns, a group and one categorical column: the rescue stage must finish instead of logging a failure."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    n = 4000
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.standard_normal((n, 6)).astype(np.float32), columns=[f"x{i}" for i in range(6)])
    X["c0"] = pd.Categorical(rng.integers(0, 15, n).astype(str))
    y = 2.0 * np.maximum(X["x0"].to_numpy() - 0.3, 0) + 1.5 * X["x2"].to_numpy() * X["x3"].to_numpy() + 0.5 * rng.standard_normal(n)
    with caplog.at_level(logging.WARNING):
        MRMR(verbose=0, random_seed=0, n_jobs=1).fit(X, y)
    failed = [r.getMessage() for r in caplog.records if "residual rescue failed" in r.getMessage()]
    assert not failed, failed


def test_interaction_credit_ignores_a_column_with_missing_values():
    """A pair operand with missing values used to enter the regression design of every other column as a main effect: the decomposition did not converge and the whole credit stage was skipped."""
    from types import SimpleNamespace

    from mlframe.feature_selection.filters._fe_unary_credit import _credit_products

    n = 3000
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.standard_normal((n, 4)), columns=["x0", "x1", "x2", "m0"])
    X.loc[rng.random(n) < 0.1, "m0"] = np.nan
    y = X["x0"].to_numpy() * X["x1"].to_numpy() + 1.5 * np.abs(X["x2"].to_numpy()) ** 1.5 + 2.0 * np.maximum(X["x0"].to_numpy() - 0.3, 0) + 0.3 * rng.standard_normal(n)
    recipes = [SimpleNamespace(src_names=("x0", "x1"), kind="pair"), SimpleNamespace(src_names=("x1", "m0"), kind="pair"), SimpleNamespace(src_names=("x2", "m0"), kind="pair")]
    mrmr = SimpleNamespace(_engineered_features_=[], _engineered_recipes_=recipes, feature_names_in_=np.array(list(X.columns)), _credit_passes=1)
    verdicts, products = _credit_products(mrmr, X, y, ["x0"], {}, set(), seed=0, verbose=0)
    assert "m0" not in verdicts
    assert bool(products) and all("m0" not in str(name) for _recipe, name in products)
