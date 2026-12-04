"""Noise-gate reduction KTC entry: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _batch_mi_noise_gate_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._batch_mi_noise_gate_kernels import _gate_from_mi


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    om, pm, p, _ = K._sweep_inputs({"n_samples": 2_000})
    got = K.gate_from_mi_auto(om, pm, p, 0.9)
    np.testing.assert_array_equal(got, _gate_from_mi(om, pm, p, 0.9))


def test_list_of_permutations_and_zero_permutations():
    """Check that list of permutations and zero permutations."""
    om, pm, p, _ = K._sweep_inputs({"n_samples": 500})
    np.testing.assert_array_equal(K.gate_from_mi_auto(om, list(pm), p, 0.95), _gate_from_mi(om, list(pm), p, 0.95))
    np.testing.assert_array_equal(K.gate_from_mi_auto(om, [], 0, 0.95), om)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
