"""Knuth best-bin-count KTC entry: four placements, sweep runs in each, the call site returns the host bin count."""

import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters.discretization import _discretization_edges_ktc as K
from mlframe.feature_selection.filters.discretization._discretization_edges import _knuth_best_M


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._KNUTH_SPEC is not None and tuple(K._KNUTH_SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("n", [2_000, 50_000])
def test_call_site_equals_host(n):
    """Check that call site equals host."""
    args = K._knuth_inputs({"n_samples": n})
    assert K.knuth_best_M_auto(*args) == int(_knuth_best_M(*args))


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._knuth_auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._KNUTH_ROWS) + 1
