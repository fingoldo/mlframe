"""The IRLS robust fit scales rows by ``row_weight`` exactly like the OLS solve (row scale rw, not sqrt(rw))."""

import numpy as np

from mlframe.feature_selection.filters.hermite_fe import _hermite_robust

from mlframe.feature_selection.filters.hermite_fe._hermite_robust import _huber_irls_lstsq, _ols_lstsq


def test_irls_without_outliers_equals_weighted_ols(monkeypatch):
    """With no residual beyond the Huber threshold the IRLS solution is the row-weighted OLS one."""
    monkeypatch.setattr(_hermite_robust, "_HUBER_C", 1e9)  # no Huber down-weighting: only the row_weight geometry is compared
    rng = np.random.default_rng(0)
    B = rng.normal(size=(200, 3))
    y = B @ np.array([1.0, -2.0, 0.5]) + rng.normal(scale=0.3, size=200)
    rw = rng.uniform(0.2, 3.0, size=200)
    ref = _ols_lstsq(B * rw[:, None], y * rw)
    got = _huber_irls_lstsq(B, y, row_weight=rw)
    assert ref is not None and got is not None
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-8)
