"""Row bit-pack KTC entry: four placements, sweep runs in each, the call site equals the njit host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _missingness_fe_ktc as K
from mlframe.feature_selection.filters._missingness_fe import _bitpack_rows_njit, _row_pattern_signature


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    (arr,) = K._sweep_inputs({"n_samples": 4_000})
    np.testing.assert_array_equal(K.bitpack_rows_auto(arr), _bitpack_rows_njit(arr))


def test_row_signature_matches_numpy_form():
    """Check that row signature matches numpy form."""
    rng = np.random.default_rng(1)
    arr = rng.random((2_500, 7)) < 0.4
    want = (arr.astype(np.int64) * (1 << np.arange(7))).sum(axis=1)
    np.testing.assert_array_equal(_row_pattern_signature(arr), want)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
