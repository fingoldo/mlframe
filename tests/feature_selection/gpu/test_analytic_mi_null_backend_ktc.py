"""Occupied-bins-per-column KTC entry: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _analytic_mi_null_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._analytic_mi_null import _occupied_bins_per_col


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    codes, nt = K._sweep_inputs({"n_samples": 4_000})
    got = K.occupied_bins_per_col_auto(codes, nt)
    np.testing.assert_array_equal(got, _occupied_bins_per_col(codes, nt))


def test_matches_unique_count_and_all_negative_column():
    """Check that matches unique count and all negative column."""
    rng = np.random.default_rng(2)
    codes = rng.integers(0, 7, (2_000, 3)).astype(np.int64)
    codes[:, 2] = -1
    got = K.occupied_bins_per_col_auto(codes, 2)
    want = [np.unique(codes[codes[:, k] >= 0, k]).size for k in range(3)]
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
