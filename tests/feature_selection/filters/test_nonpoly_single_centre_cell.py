"""The rbf / sigmoid one-hot cells come from the single-centre kernels and equal the packed evaluators bit for bit."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import bases
from mlframe.feature_selection.filters.hermite_fe._nonpoly_cells import nonpoly_cell


@pytest.mark.parametrize("degree", range(1, 10))
def test_single_centre_cells_equal_packed_evaluator(degree, monkeypatch):
    """Each one-hot cell equals the packed evaluator exactly and never calls it."""
    rng = np.random.default_rng(degree)
    z = rng.standard_normal(5000)
    z[::97] = 40.0  # far tails: underflowing exponentials must still match
    centres = np.linspace(-2.0, 2.0, 9)
    c = np.zeros(degree)
    c[degree - 1] = 1.0
    packed_rbf = bases._rbf_eval_kernel_njit(z, c, centres, 0.7)
    packed_sig = bases._sigmoid_eval_kernel_njit(z, c, centres, 3.0)
    calls = []

    def _no_packed(*a):
        """Fail if the packed evaluator is reached."""
        calls.append(a)
        raise AssertionError("packed evaluator used for a one-hot cell")

    monkeypatch.setattr(bases, "_rbf_eval_kernel_njit", _no_packed)
    monkeypatch.setattr(bases, "_sigmoid_eval_kernel_njit", _no_packed)
    np.testing.assert_array_equal(nonpoly_cell("rbf", z, degree, {"centres": centres, "bandwidth": 0.7}), packed_rbf)
    np.testing.assert_array_equal(nonpoly_cell("sigmoid", z, degree, {"thresholds": centres, "slope": 3.0}), packed_sig)
    assert not calls
