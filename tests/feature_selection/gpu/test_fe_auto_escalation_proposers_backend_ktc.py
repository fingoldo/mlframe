"""Held-out |corr| KTC entry: four placements, sweep runs in each, the call site equals the numpy ``_heldout_abs_corr``."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_auto_escalation_proposers_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from tests.feature_selection.gpu._ktc_oracles import _heldout_abs_corr


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_numpy_reference():
    """Check that call site equals numpy reference."""
    x, y = K._sweep_inputs({"n_samples": 5_000})
    y = y - y.mean()
    assert K.heldout_abs_corr_auto(x, y) == pytest.approx(_heldout_abs_corr(x, y), rel=1e-6, abs=1e-9)


def test_constant_candidate_gives_zero():
    """Check that constant candidate gives zero."""
    _, y = K._sweep_inputs({"n_samples": 500})
    assert K.heldout_abs_corr_auto(np.full(500, 3.0), y) == 0.0
    assert K.heldout_abs_corr_auto(np.full(500, np.nan), y) == 0.0


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-6, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
