"""Wavelet x-codes KTC entry: four placements, sweep runs in each, the call site equals the numpy host."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _wavelet_basis_fe_ktc as K
from mlframe.feature_selection.filters._wavelet_basis_fe import _x_codes


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_for_continuous_and_low_cardinality_columns():
    """Check that call site equals host for continuous and low cardinality columns."""
    v, nbins = K._sweep_inputs({"n_samples": 3_000})
    np.testing.assert_array_equal(K.x_codes_auto(v, nbins), _x_codes(v, nbins))
    low = np.random.default_rng(2).integers(0, 4, 500).astype(np.float64)
    np.testing.assert_array_equal(K.x_codes_auto(low, nbins), _x_codes(low, nbins))
    assert K.x_codes_auto(low, nbins).max() == 3


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
