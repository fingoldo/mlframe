"""Relative-uplift KTC entry: four placements, sweep runs in each, the call site equals the host function and the scalar oracle."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _relative_uplift_ktc as K
from mlframe.feature_selection.filters._relative_uplift import relative_uplift, relative_uplift_array


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function_and_scalar_oracle():
    """Check that call site equals host function and scalar oracle."""
    e, b = K._sweep_inputs({"n_samples": 2_000})
    got = K.relative_uplift_auto(e, b)
    want = relative_uplift_array(e, b)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)
    oracle = np.asarray([relative_uplift(float(x), float(y)) for x, y in zip(e, b)])
    np.testing.assert_allclose(got, oracle, rtol=1e-5, equal_nan=True)
    assert np.isnan(got[0]) and np.isnan(got[1])


def test_empty_replicate():
    """Check that empty replicate."""
    assert K.relative_uplift_auto(np.empty(0), np.empty(0)).shape == (0,)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-6, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
