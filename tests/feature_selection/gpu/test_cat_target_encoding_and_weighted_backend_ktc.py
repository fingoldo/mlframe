"""Per-cell sum and count KTC entry: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _cat_target_encoding_and_weighted_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._cat_target_encoding_and_weighted import _cell_sum_cnt_njit


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    classes, y, n_cells = K._sweep_inputs({"n_samples": 5_000})
    got_s, got_c = K.cell_sum_cnt_auto(classes, y, n_cells)
    want_s, want_c = _cell_sum_cnt_njit(classes, y, n_cells)
    np.testing.assert_allclose(got_s, want_s, rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(got_c, want_c)


def test_empty_cells_and_int32_codes():
    """Check that empty cells and int32 codes."""
    classes = np.array([0, 0, 3, 3, 3], dtype=np.int32)
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    s, c = K.cell_sum_cnt_auto(classes, y, 5)
    np.testing.assert_allclose(s, [3.0, 0.0, 0.0, 12.0, 0.0])
    np.testing.assert_array_equal(c, [2, 0, 0, 3, 0])


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
