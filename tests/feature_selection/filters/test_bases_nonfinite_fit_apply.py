"""RBF / sigmoid fits take their quantiles on the finite entries only and the apply step treats non-finite entries as the fit did."""

import numpy as np

from mlframe.feature_selection.filters.bases import _rbf_apply, _rbf_fit, _sigmoid_fit


def test_rbf_centres_ignore_nonfinite_rows():
    """Centres of a column with 30% NaN equal those of its finite part (no fabricated zeros)."""
    base = np.linspace(10.0, 20.0, 100)
    x = np.concatenate([base, np.full(40, np.nan)])
    _, p_nan = _rbf_fit(x)
    _, p_ref = _rbf_fit(base)
    np.testing.assert_allclose(p_nan["centres"], p_ref["centres"])
    assert p_nan["centres"].min() >= 10.0


def test_sigmoid_thresholds_ignore_nonfinite_rows():
    """Sigmoid thresholds likewise come from the finite part."""
    base = np.linspace(10.0, 20.0, 100)
    _, p_nan = _sigmoid_fit(np.concatenate([base, [np.nan, np.inf]]))
    _, p_ref = _sigmoid_fit(base)
    np.testing.assert_allclose(p_nan["thresholds"], p_ref["thresholds"])


def test_apply_matches_fit_scrub():
    """apply returns the same scrubbed values fit returned, never NaN."""
    x = np.array([1.0, np.nan, 3.0, np.inf])
    fitted, params = _rbf_fit(x)
    np.testing.assert_array_equal(_rbf_apply(x, params), fitted)
