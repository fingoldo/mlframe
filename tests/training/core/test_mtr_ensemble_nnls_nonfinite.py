"""MTR per-column NNLS fit tolerates NaN component predictions."""

from __future__ import annotations

import numpy as np

from mlframe.training.core._phase_composite_post_xt_ensemble._post_xt_ensemble_mtr import MTRPerColumnEqualMeanEnsemble


class _Const:
    """Component predicting a fixed (N, 2) matrix."""

    def __init__(self, pred):
        """Store the prediction matrix."""
        self.pred = pred

    def predict(self, X):
        """Return the stored matrix."""
        return self.pred


def test_fit_drops_nan_rows_instead_of_raising():
    """A NaN in one component's column still yields finite non-negative weights."""
    rng = np.random.default_rng(0)
    y = rng.normal(size=(50, 2)) + 5.0
    p1 = y + rng.normal(scale=0.1, size=y.shape)
    p2 = y + rng.normal(scale=1.0, size=y.shape)
    p2[3, 0] = np.nan
    ens = MTRPerColumnEqualMeanEnsemble([_Const(p1), _Const(p2)], ["a", "b"], 2, strategy="nnls")
    ens.fit(np.zeros((50, 1)), y)
    w = np.asarray(ens.weights)
    assert w.shape == (2, 2)
    assert np.isfinite(w).all()
    assert (w >= 0).all()
