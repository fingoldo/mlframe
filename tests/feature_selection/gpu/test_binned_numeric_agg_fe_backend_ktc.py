"""Centred-moments KTC entry: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _binned_numeric_agg_fe_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._binned_numeric_agg_fe import _centered_moments_njit


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    (v,) = K._sweep_inputs({"n_samples": 5_000})
    got = K.centered_moments_auto(v)
    want = _centered_moments_njit(v)
    np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-8)


def test_float32_input_and_constant_column():
    """Check that float32 input and constant column."""
    v = np.random.default_rng(3).standard_normal(3_000).astype(np.float32)
    np.testing.assert_allclose(K.centered_moments_auto(v), _centered_moments_njit(v.astype(np.float64)), rtol=1e-8, atol=1e-8)  # Intentional float64: oracle precision
    mean, s2, _s3, s4 = K.centered_moments_auto(np.full(100, 2.5))
    assert mean == pytest.approx(2.5) and s2 == pytest.approx(0.0, abs=1e-12) and s4 == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-8, atol=1e-8, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
