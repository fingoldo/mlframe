"""abs_pearson KTC entry: four placements, sweep runs in each, call site equals the host value (also above the host row cap)."""

import pytest

from mlframe.feature_selection.filters import _fe_usability_signal as H
from mlframe.feature_selection.filters import _fe_usability_signal_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("n", [1_000, 30_000, 90_000])
def test_equals_host(n):
    """Check that equals host."""
    y, v = K._sweep_inputs({"n_samples": n})
    assert abs(K.abs_pearson_auto(y, v) - H.abs_pearson(y, v)) < 1e-9


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    tuner = F.host_device_sweep(K._auto._owner, K._auto._sweep_host, K._auto._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
