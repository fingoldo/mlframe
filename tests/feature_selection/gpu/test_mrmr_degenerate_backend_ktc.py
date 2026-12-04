"""Constant-column KTC entry: four placements, sweep runs in each, the call site equals the host kernel."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _mrmr_degenerate_ktc as K
from mlframe.feature_selection.filters._mrmr_degenerate import _float_is_constant_kernel


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize(
    "col",
    [
        np.array([1.0, np.nan, 1.0, 1.0]),
        np.array([1.0, 2.0, 1.0]),
        np.array([np.nan, np.nan]),
        np.array([-np.inf, np.inf]),
        np.array([np.inf, np.inf, np.nan]),
        np.array([0.0, -0.0]),
        np.empty(0),
        np.array([2.5], dtype=np.float32),
    ],
)
def test_call_site_equals_host_kernel(col):
    """Check that call site equals host kernel."""
    assert K.float_is_constant_auto(col) == bool(_float_is_constant_kernel(np.ascontiguousarray(col)))


def test_sweep_input_is_constant():
    """Check that sweep input is constant."""
    (x,) = K._sweep_inputs({"n_samples": 5_000})
    assert K.float_is_constant_auto(x) is True


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
