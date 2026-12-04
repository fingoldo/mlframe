"""Conditional-gate mask KTC entry: four placements, sweep runs in each, the call site equals the numpy per-tau form including the NaN rule."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _conditional_gate_kernels_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def _numpy_mask(cv, av, taus):
    """The numpy per-tau form ``av * (cv > tau)`` (the NaN of ``av`` survives)."""
    return np.stack([np.multiply(av, cv > t) for t in taus], axis=1)


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_call_site_equals_numpy_form(dtype):
    """Check that call site equals numpy form."""
    cv, av, taus = (v.astype(dtype) for v in K._sweep_inputs({"n_samples": 5_000}))
    av[11] = np.nan
    got = K.gate_mask_auto(cv, av, taus)
    assert got.dtype == dtype
    np.testing.assert_array_equal(got, _numpy_mask(cv, av, taus))


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
