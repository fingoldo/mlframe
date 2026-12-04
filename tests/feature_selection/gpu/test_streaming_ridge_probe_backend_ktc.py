"""Train-moments KTC entry: four placements, sweep runs in each, the call site equals the host merge."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _streaming_ridge_probe_ktc as K
from mlframe.feature_selection.filters._streaming_ridge_probe import _train_moments, heldout_ridge_r2_of_columns


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_call_site_equals_host_merge(dtype):
    """Check that call site equals host merge."""
    _key, cols, _sp, _rows, _isz = K._sweep_inputs({"n_samples": 6_000})
    columns = [np.ascontiguousarray(c) for c in cols]
    mean, scale = K.train_moments_auto(columns, 4_000, 1_024, np.dtype(dtype))
    want_mean, want_scale = _train_moments(columns, 4_000, 1_024, np.dtype(dtype))
    np.testing.assert_allclose(mean, want_mean, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(scale, want_scale, rtol=1e-8, atol=1e-10)
    assert scale[0] == 1.0


def test_other_dtype_takes_host_merge():
    """Check that other dtype takes host merge."""
    columns = [np.arange(200, dtype=np.float64), np.ones(200)]
    mean, scale = K.train_moments_auto(columns, 150, 64, np.dtype(np.float16))
    want = _train_moments(columns, 150, 64, np.dtype(np.float16))
    np.testing.assert_array_equal(mean, want[0])
    np.testing.assert_array_equal(scale, want[1])


def test_probe_r2_runs_through_the_call_site():
    """Check that probe r2 runs through the call site."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 2_000)).astype(np.float32)
    y = x[0] + 0.1 * rng.standard_normal(2_000)
    assert heldout_ridge_r2_of_columns(list(x), y) > 0.9


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-8, atol=1e-10, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
