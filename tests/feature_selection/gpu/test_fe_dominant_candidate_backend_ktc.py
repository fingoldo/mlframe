"""Entropy-and-bias KTC entry: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_dominant_candidate_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._fe_dominant_candidate import _entropy_and_bias


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    (codes,) = K._sweep_inputs({"n_samples": 3000})
    np.testing.assert_allclose(K.entropy_and_bias_auto(codes), _entropy_and_bias(codes), rtol=1e-9, atol=1e-12)


def test_returns_python_floats():
    """Check that returns python floats."""
    h, bias = K.entropy_and_bias_auto(np.array([0, 1, 1, 2, 2, 2]))
    assert isinstance(h, float) and isinstance(bias, float)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
