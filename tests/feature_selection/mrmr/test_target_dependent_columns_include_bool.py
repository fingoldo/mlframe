"""AUD23-44: with the target-aware categorical fold, the columns whose codes change under a permuted target include bool columns (pandas calls bool numeric, so the numeric-only test missed them)."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages._binning import _target_dependent_columns


def _frame(n=500):
    """A bool column, an object column, a low-cardinality int column and a continuous column."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({"flag": rng.random(n) > 0.5, "cat": rng.choice(list("abc"), n), "small": rng.integers(0, 3, n), "cont": rng.standard_normal(n)})


def test_a_bool_column_is_target_dependent_when_the_categorical_fold_is_on():
    """``include_categorical=True``: bool and object columns are returned with the continuous one; the low-cardinality int is not."""
    X = _frame()
    got = _target_dependent_columns(X, list(X.columns), include_categorical=True)
    assert got == {"flag", "cat", "cont"}


def test_without_the_categorical_fold_only_the_continuous_column_is_target_dependent():
    """The default is unchanged: bool and object columns are binned without the target."""
    X = _frame()
    assert _target_dependent_columns(X, list(X.columns)) == {"cont"}
