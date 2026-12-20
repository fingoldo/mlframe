"""The binned-aggregate redundancy gate conditions on the column's own cells.

An aggregate of a noise column over ``qbin(x1)`` is a function of its own cells and the fold. The gate used to condition on the ``nbins_base`` quantile bins of the
sources only; their edges are not the column's, so the column still told which side of its own edges ``x1`` falls on. On ``y = sign(x1**2 - 1)`` ten of sixteen
noise aggregates cleared the null that way, one of them displaced ``x1__He2`` in MRMR and a linear model's held-out AUC fell from 0.99 to 0.54."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._binned_numeric_agg_fe import binned_numeric_agg_with_recipes


def _quadratic(seed: int, n: int = 750):
    """``y = sign(x1**2 - 1)``; every other column is noise."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({c: rng.standard_normal(n) for c in ("x1", "x2", "noise_a", "noise_b", "noise_c")})
    y = ((X["x1"] ** 2 - 1.0) + 0.05 * rng.standard_normal(n) > 0).astype(int).to_numpy()
    return X, y


def test_noise_aggregates_over_an_informative_group_are_rejected():
    """No aggregate of a noise column survives the gate when only the group column carries the target (the linear-usability rescue off, to test the CMI gate)."""
    X, y = _quadratic(13)
    _, appended, _ = binned_numeric_agg_with_recipes(X, y, linear_usability=False)
    assert appended == [], f"noise aggregates over qbin(x1) passed the redundancy gate: {appended}"
