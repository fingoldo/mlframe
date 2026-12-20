"""The adaptive-degree recipes freeze the basis-preprocess params computed when each emitted column was built: the same params as a fresh fit on the source column, without
evaluating every emitted column a second time."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _orthogonal_adaptive_degree_fe as A
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _evaluate_basis_column


def _frame(n: int = 2000):
    """Gaussian columns and a target that depends non-linearly on two of them."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.standard_normal((n, 5)), columns=[f"x{i}" for i in range(5)])
    y = ((X["x0"] ** 2 + X["x1"] ** 3 + 0.3 * rng.standard_normal(n)) > 1.2).astype(np.int64).to_numpy()
    return X, y


def test_recipe_params_equal_a_fresh_fit_and_each_column_is_evaluated_once(monkeypatch):
    """Every recipe carries the params a fresh ``return_params`` fit gives; the basis evaluation runs once per emitted column."""
    X, y = _frame()
    calls = []
    real = A._evaluate_basis_column

    def counting(*a, **k):
        """Count the evaluations that fit the preprocess params (the candidate scoring evaluates values only), then run the real one."""
        if k.get("return_params"):
            calls.append(a[1:3])
        return real(*a, **k)

    real_fe = A.hybrid_orth_mi_adaptive_degree_fe
    built = []

    def fe_then_reset(*a, **k):
        """Run the selection, note how many params it fitted, then forget them so only the recipe builder's own evaluations stay counted."""
        out = real_fe(*a, **k)
        built.append(len(calls))
        calls.clear()
        return out

    monkeypatch.setattr(A, "_evaluate_basis_column", counting)
    monkeypatch.setattr(A, "hybrid_orth_mi_adaptive_degree_fe", fe_then_reset)
    _X_aug, scores, recipes = A.hybrid_orth_mi_adaptive_degree_fe_with_recipes(X, y, min_uplift=1.0)
    assert recipes, "the frame must emit at least one column for the check to mean anything"
    assert built == [len(recipes)]  # one params fit per emitted column, while it is built
    assert calls == []  # the recipe builder evaluates nothing again
    for rec in recipes:
        row = scores.loc[scores["engineered_col"] == rec.name].iloc[0]
        x = np.asarray(X[row["source_col"]].to_numpy(), dtype=np.float64)
        _, fresh = _evaluate_basis_column(x, str(row["basis"]), int(row["degree"]), return_params=True)
        got = rec.extra["preprocess_params"] if "preprocess_params" in getattr(rec, "extra", {}) else rec.preprocess_params
        assert got.keys() == fresh.keys()
        for key in fresh:
            np.testing.assert_array_equal(np.asarray(got[key]), np.asarray(fresh[key]))
