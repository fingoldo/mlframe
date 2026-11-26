"""AUD23-56 (not reproduced, pinned): an explicitly named all-NaN column never reaches the missingness-indicator family. The degenerate-column drop removes it from ``X`` before the FE stages, so the explicit list is
cut to the usable columns and no constant indicator is built."""

import numpy as np
import pandas as pd

from tests.feature_selection.conftest import make_fast_mrmr


def _frame(n=1500, seed=0):
    """A target driven by the missingness of one column, a pure-noise column, and an all-NaN column."""
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal(n)
    missing = rng.random(n) < 0.3
    y = (missing ^ (signal > 1.2)).astype(int)
    good = np.where(missing, np.nan, signal)
    return pd.DataFrame({"good": good, "noise": rng.standard_normal(n), "empty": np.full(n, np.nan)}), y


def test_an_explicitly_named_all_nan_column_gets_no_indicator():
    """``empty`` is named explicitly next to a usable column: only the usable column's indicator is requested."""
    from mlframe.feature_selection.filters import _missingness_fe as M

    X, y = _frame()
    built = []
    real = M.missing_indicator_with_recipes

    def spy(X_, *a, cols=None, **k):
        """Record the columns the indicator family was asked for."""
        built.append(list(cols or []))
        return real(X_, *a, cols=cols, **k)

    M.missing_indicator_with_recipes = spy
    try:
        make_fast_mrmr(fe_missingness_indicator_enable=True, fe_missingness_indicator_cols=("good", "empty")).fit(X, y)
    finally:
        M.missing_indicator_with_recipes = real
    assert built and all("empty" not in cols for cols in built if cols), built
    assert any("good" in cols for cols in built)
