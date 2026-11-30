"""The credit stage is skipped before its tests when raw columns already explain the target linearly."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._fe_unary_credit import linear_explains_target


def _frame(n=4000, seed=0):
    """Five independent uniform columns."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({c: rng.uniform(0.5, 5, n) for c in "abcde"})


def test_a_linear_target_skips_the_credit_stage():
    """A near-noiseless linear target is explained out of fold."""
    X = _frame()
    y = 2 * X.a - X.b + 0.5 * X.c + 1e-3 * np.random.default_rng(1).normal(size=len(X))
    assert linear_explains_target(X, y.to_numpy(), list(X.columns))


def test_a_curved_target_keeps_the_credit_stage():
    """A target with a square term leaves variance the forms could explain."""
    X = _frame()
    y = X.a**2 / X.b + X.e / 5
    assert not linear_explains_target(X, y.to_numpy(), list(X.columns))


def test_a_faint_form_on_a_linear_target_keeps_the_credit_stage():
    """A form worth 2 percent of the variance on top of a linear signal is still searched for."""
    X = _frame()
    lin = 2 * X.a - X.b
    y = lin + 0.15 * np.sin(3 * X.c) * lin.std()
    assert not linear_explains_target(X, y.to_numpy(), list(X.columns))
