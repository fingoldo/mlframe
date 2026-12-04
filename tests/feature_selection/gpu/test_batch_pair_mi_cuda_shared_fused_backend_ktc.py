"""Column code-bounds KTC entry: four placements, sweep runs in each, the call sites equal the numpy oracle."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _batch_pair_mi_cuda_shared_fused_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._batch_pair_mi_cuda_shared_fused import column_code_bounds, validate_pair_codes


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_call_site_equals_numpy_oracle(dtype):
    """Check that call site equals numpy oracle."""
    (codes,) = K._sweep_inputs({"n_samples": 6_000})
    codes = codes.astype(dtype)
    lo, hi = K.column_code_bounds_auto(codes)
    np.testing.assert_array_equal(lo, codes.min(axis=0))
    np.testing.assert_array_equal(hi, codes.max(axis=0))
    host_lo, host_hi = column_code_bounds(codes)
    np.testing.assert_array_equal(lo, host_lo)
    np.testing.assert_array_equal(hi, host_hi)


def test_validate_pair_codes_still_rejects_out_of_range():
    """Check that validate pair codes still rejects out of range."""
    codes = np.zeros((50, 3), dtype=np.int32)
    codes[7, 1] = 9
    y = np.zeros(50, dtype=np.int64)
    with pytest.raises(ValueError):
        validate_pair_codes(codes, np.array([0]), np.array([1]), np.array([2, 2, 2]), y, 2)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
