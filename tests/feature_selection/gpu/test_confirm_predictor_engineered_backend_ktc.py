"""Occupied-cell count KTC entry: four placements, sweep runs in each, the call site equals the set-of-tuples count and the -1 rule."""

import pytest

from mlframe.feature_selection.filters import _confirm_predictor_engineered_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_distinct_tuple_count():
    """Check that call site equals distinct tuple count."""
    base, codes, vars_, nbins, span = K._sweep_inputs({"n_samples": 5_000})
    want = len({(int(b), *map(int, row[vars_])) for b, row in zip(base, codes)})
    assert K.occupied_cells_auto(base, codes, vars_, nbins, span) == want


def test_code_outside_bins_gives_minus_one():
    """Check that code outside bins gives minus one."""
    base, codes, vars_, nbins, span = K._sweep_inputs({"n_samples": 2_000})
    codes[5, 1] = int(nbins[1])
    assert K.occupied_cells_auto(base, codes, vars_, nbins, span) == -1


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
