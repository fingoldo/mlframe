"""SIR fit KTC entry: four placements, sweep runs in each, the call site equals the host fit up to the direction sign."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _sliced_inverse_regression_ktc as K


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_fit_up_to_sign():
    """Check that call site equals host fit up to sign."""
    X, y, h, _k, caller = K._sweep_inputs({"n_samples": 4_000})
    mean, dirs = K.sir_fit_auto(X, y, h, 2, caller)
    ref_mean, ref_dirs = K._host_fn(X, y, h, 2, caller)
    np.testing.assert_allclose(mean, ref_mean, rtol=1e-6)
    np.testing.assert_allclose(np.abs(dirs[:, 0]), np.abs(ref_dirs[:, 0]), rtol=1e-4, atol=1e-6)
    assert dirs.shape == ref_dirs.shape


def test_degenerate_target_gives_none():
    """Check that degenerate target gives none."""
    X, _, h, _, caller = K._sweep_inputs({"n_samples": 500})
    assert K.sir_fit_auto(X, np.zeros(500), h, 1, caller) is None


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-4, atol=1e-6, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
