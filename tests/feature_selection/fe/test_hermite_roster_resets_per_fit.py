"""A refit starts the polynom-pair roster ``_hermite_features_`` empty instead of carrying the previous fit's injected columns."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters.mrmr import MRMR


def test_a_refit_does_not_carry_the_previous_fits_polynom_columns():
    """An entry left on the estimator by an earlier fit is gone after the next fit: the per-fit cascade start resets the roster."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=600), "b": rng.normal(size=600), "c": rng.normal(size=600)})
    y = (X["a"] + 0.5 * rng.normal(size=600) > 0).astype(int)
    m = MRMR(random_seed=0, verbose=0, n_workers=1, fe_max_steps=1)
    m._hermite_features_ = [{"name": "_polynom_from_an_earlier_fit"}]
    m.fit(X, y)
    assert "_polynom_from_an_earlier_fit" not in [e.get("name") for e in m._hermite_features_]
