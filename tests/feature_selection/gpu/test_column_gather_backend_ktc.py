"""gather_columns_cm KTC entry: four placements, sweep runs in each, call site equals the host gather for every dtype."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _column_gather as H
from mlframe.feature_selection.filters import _column_gather_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("dtype", [np.uint8, np.int32, np.int64])
@pytest.mark.parametrize("pad_to", [1, 4])
def test_equals_host(dtype, pad_to):
    """Check that equals host."""
    data, cols = K._sweep_inputs({"n_samples": 10_001})
    if dtype != np.uint8:
        data = data.astype(dtype)
    np.testing.assert_array_equal(K.gather_columns_cm_auto(data, cols, pad_to=pad_to, dtype=dtype), H.gather_columns_cm(data, cols, pad_to=pad_to, dtype=dtype))


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
