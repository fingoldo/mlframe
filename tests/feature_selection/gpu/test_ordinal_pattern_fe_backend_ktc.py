"""Ordinal-pattern id KTC entry: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _ordinal_pattern_fe_ktc as K
from mlframe.feature_selection.filters._ordinal_pattern_fe import ordinal_pattern_ids


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    x, tie = K._sweep_inputs({"n_samples": 4_000})
    np.testing.assert_array_equal(K.ordinal_pattern_ids_auto(x, tie), ordinal_pattern_ids(x, tie_policy=tie))


@pytest.mark.parametrize("tie_policy", ["nan", "ignore"])
def test_tied_rows_follow_the_policy(tie_policy):
    """Check that tied rows follow the policy."""
    x = np.array([[1.0, 1.0, 2.0], [3.0, 2.0, 1.0], [np.nan, 1.0, 2.0]], dtype=np.float32)
    got = K.ordinal_pattern_ids_auto(x, tie_policy)
    want = ordinal_pattern_ids(x, tie_policy=tie_policy)
    np.testing.assert_array_equal(got, want)
    assert np.isnan(got[2]) and np.isnan(got[0]) == (tie_policy == "nan")


def test_invalid_policy_still_raises():
    """Check that invalid policy still raises."""
    with pytest.raises(ValueError):
        K.ordinal_pattern_ids_auto(np.zeros((4, 3)), "bogus")


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
