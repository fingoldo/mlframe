"""code-row gather KTC entry: four placements, sweep runs in each, the call site fills ``out`` as the host kernel does for every code dtype."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters.discretization import _null_binner as H
from mlframe.feature_selection.filters.discretization import _null_binner_ktc as K


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32])
def test_fills_out_like_host(dtype):
    """Check that fills out like host."""
    table, slots = K._sweep_inputs({"n_samples": 5_000})
    table = table.astype(dtype)
    a = np.empty((slots.size, 5_000), dtype=dtype)
    b = np.empty_like(a)
    K.gather_code_columns_auto(table, slots, a)
    H._gather_code_columns(table, slots, b)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
