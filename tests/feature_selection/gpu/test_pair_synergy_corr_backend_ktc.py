"""Pair-synergy correlation KTC entry: four placements, sweep runs in each, the call site equals the host loop."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _pairs_setup_corr_ktc as K


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_equals_host_loop_and_constant_column_gives_zero():
    """Check that equals host loop and constant column gives zero."""
    wa, wb, y = K._sweep_inputs({"n_samples": 5_000})
    wa[:, 0] = 1.0
    got = K.pair_synergy_corr_auto(wa, wb, y)
    np.testing.assert_allclose(got, K._host_numpy(wa, wb, y), atol=1e-9)
    assert got[0, 1] == 0.0


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1


def test_njit_host_equals_numpy_reference():
    """Check that njit host equals numpy reference."""
    wa, wb, y = K._sweep_inputs({"n_samples": 4_000})
    wb[:, 3] = 2.0
    np.testing.assert_allclose(K._host(wa, wb, y), K._host_numpy(wa, wb, y), atol=1e-9)
