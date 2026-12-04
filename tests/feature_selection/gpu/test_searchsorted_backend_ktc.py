"""The searchsorted KTC entry is registered with the four placements, its sweep runs in each, and the call site returns the host bin indices exactly."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fast_host_ops_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def test_spec_registered_with_all_four_placements():
    """Check that spec registered with all four placements."""
    assert K._SPEC is not None
    assert tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("n", [50_000, 400_000])
def test_dispatch_equals_host_exactly(n):
    """Check that dispatch equals host exactly."""
    edges, x = K._sweep_inputs({"n_samples": n})
    np.testing.assert_array_equal(K.searchsorted_right_auto(edges, x), K._sweep_host(edges, x))


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    tuner = F.host_device_sweep(K.__name__, K._sweep_host, K._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
