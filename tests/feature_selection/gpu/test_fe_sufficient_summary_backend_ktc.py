"""Shannon-entropy KTC entry: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_sufficient_summary_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._fe_sufficient_summary import _shannon_entropy_nats


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("hint", [0, 50])
def test_call_site_equals_host_function(hint):
    """Check that call site equals host function."""
    codes, _ = K._sweep_inputs({"n_samples": 3000})
    assert K.shannon_entropy_nats_auto(codes, hint) == pytest.approx(_shannon_entropy_nats(codes, hint), rel=1e-9, abs=1e-12)


def test_empty_codes_give_zero():
    """Check that empty codes give zero."""
    assert K.shannon_entropy_nats_auto(np.zeros(0, dtype=np.int64)) == 0.0


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
