"""Code-range KTC entry: four placements, sweep runs in each, the call site equals numpy min/max and the guard still raises."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_batched_mi_guards_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._fe_batched_mi_guards import _assert_codes_in_range


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.int64])
def test_call_site_equals_numpy_min_max(dtype):
    """Check that call site equals numpy min max."""
    (codes,) = K._sweep_inputs({"n_samples": 5_000})
    codes = codes.astype(dtype)
    assert K.code_range_auto(codes) == (int(codes.min()), int(codes.max()))
    assert K.code_range_auto(codes.reshape(-1, 2)) == (int(codes.min()), int(codes.max()))


def test_guard_raises_on_negative_and_too_large_code():
    """Check that guard raises on negative and too large code."""
    (codes,) = K._sweep_inputs({"n_samples": 1_000})
    _assert_codes_in_range(codes, K._NBINS, "ok")
    bad = codes.copy()
    bad[3] = -1
    with pytest.raises(ValueError, match="negative"):
        _assert_codes_in_range(bad, K._NBINS, "neg")
    with pytest.raises(ValueError, match="out of range"):
        _assert_codes_in_range(codes, K._NBINS - 1, "big")


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
