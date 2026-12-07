"""fold_cell_sum_cnt KTC entry: four placements, sweep runs in each, call site equals the host (same dtypes, same validation)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fold_cell_stats as H
from mlframe.feature_selection.filters import _fold_cell_stats_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("skip", [-1, 2])
@pytest.mark.parametrize("use_valid", [False, True])
def test_equals_host(skip, use_valid):
    """Check that equals host."""
    codes, y, folds = K._sweep_inputs({"n_samples": 20_000})
    valid = (np.arange(codes.size) % 7 != 0) if use_valid else None
    s, c = K.fold_cell_sum_cnt_auto(codes, y, folds, skip, 64, valid, trusted_codes=True)
    s0, c0 = H.fold_cell_sum_cnt(codes, y, folds, skip, 64, valid, trusted_codes=True)
    np.testing.assert_allclose(s, s0, rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(c, c0)
    assert c.dtype == c0.dtype


def test_bad_codes_still_raise():
    """Check that bad codes still raise."""
    codes, y, folds = K._sweep_inputs({"n_samples": 100})
    with pytest.raises(ValueError):
        K.fold_cell_sum_cnt_auto(codes + 100, y, folds, -1, 64)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    tuner = F.host_device_sweep(K._auto._owner, K._auto._sweep_host, K._auto._sweep_device, rtol=1e-9, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
