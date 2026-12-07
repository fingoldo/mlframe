"""RBF Gram KTC entry: four placements, sweep runs in each, the call site equals the host Gram matrix."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _renyi_alpha_ktc as K
from mlframe.feature_selection.filters._renyi_alpha import _rbf_gram


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("sigma", [None, 0.7])
def test_call_site_equals_host_gram(sigma):
    """Check that call site equals host gram."""
    (x,) = K._sweep_inputs({"n_samples": 200})
    np.testing.assert_allclose(K.rbf_gram_auto(x, sigma), _rbf_gram(x, sigma), rtol=1e-8, atol=1e-10)


def test_one_dimensional_input_is_a_column():
    """Check that one dimensional input is a column."""
    x = np.linspace(0.0, 1.0, 50)
    np.testing.assert_allclose(K.rbf_gram_auto(x), _rbf_gram(x), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-8, atol=1e-10, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
