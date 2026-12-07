"""Modular-column KTC entry: four placements, sweep runs in each, the call site equals ``apply_modular`` for every op."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _periodic_fe_ktc as K
from mlframe.feature_selection.filters._periodic_fe import apply_modular


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("op", ["mod", "sin", "cos", "parity"])
def test_call_site_equals_host_function(op):
    """Check that call site equals host function."""
    x, period, _ = K._sweep_inputs({"n_samples": 5_000})
    got = K.apply_modular_auto(x, period, op)
    want = apply_modular(x, period, op)
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


def test_invalid_period_raises_as_the_host_does():
    """Check that invalid period raises as the host does."""
    with pytest.raises(ValueError):
        K.apply_modular_auto(np.arange(10.0), 0.0, "mod")


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-5, atol=1e-6, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
