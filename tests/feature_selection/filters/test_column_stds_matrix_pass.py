"""``_column_stds`` (one row-major pass over a frame matrix) agrees with the per-column ``_finite_std``, NaN-holding and non-float columns included, and gives the same base-trim order."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _fe_pure_form_retention as R


def _frame(n=30000, k=40, seed=0):
    """One 2-D float32 array as a frame (strided columns) with NaN-holding columns, a constant column and an int column added."""
    rng = np.random.default_rng(seed)
    m = (rng.standard_normal((n, k)) * rng.uniform(0.2, 5.0, k)).astype(np.float32)
    m[::13, 3] = np.nan
    m[:, 5] = 2.0
    m[:, 9] = np.inf
    X = pd.DataFrame(m, columns=[f"c{j}" for j in range(k)], copy=False)
    X["i"] = rng.integers(0, 9, n)
    return X


def test_stds_equal_per_column_finite_std():
    """Every column's value equals ``_finite_std`` of it to double rounding."""
    X = _frame()
    names = list(X.columns)
    got = R._column_stds(X, names)
    for nm in names:
        ref = R._finite_std(X[nm].to_numpy())
        assert abs(got[nm] - ref) <= 1e-9 * max(1.0, abs(ref)), nm


def test_base_trim_order_unchanged():
    """The std-ordered base of the trim is the one the per-column stds give."""
    X = _frame(seed=2)
    names = [c for c in X.columns if c != "i"]
    ref = {nm: R._finite_std(X[nm].to_numpy()) for nm in names}
    want = sorted(names, key=lambda nm: (-ref[nm], str(nm)))
    got_std = R._column_stds(X, names)
    assert sorted(names, key=lambda nm: (-got_std[nm], str(nm))) == want
