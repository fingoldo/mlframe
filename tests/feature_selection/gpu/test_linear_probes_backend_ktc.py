"""Logistic loss/residual KTC entry: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _linear_probes_ktc as K


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function_with_extreme_scores():
    """Check that call site equals host function with extreme scores."""
    z, y = K._sweep_inputs({"n_samples": 5_000})
    z[:3] = [800.0, -800.0, 0.0]
    total, r = K.logistic_loss_and_residual_auto(z, y)
    ref_total, ref_r = K._host_fn(z, y)
    np.testing.assert_allclose(total, ref_total, rtol=1e-8)
    np.testing.assert_allclose(r, ref_r, atol=1e-9)
    assert np.isfinite(r).all()


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-8, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
