"""Frozen-statistics Mahalanobis KTC entry: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _mahalanobis_density_fe_ktc as K
from mlframe.feature_selection.filters._mahalanobis_density_fe import _score_from_frozen


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    X, mu, S = K._sweep_inputs({"n_samples": 400})
    got = K.mahalanobis_scores_auto(X, mu, S)
    want = _score_from_frozen(X, mu, S)
    assert got.dtype == want.dtype
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


def test_empty_rows_follow_the_host():
    """Check that empty rows follow the host."""
    X, mu, S = K._sweep_inputs({"n_samples": 10})
    assert K.mahalanobis_scores_auto(X[:0], mu, S).shape == (0,)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-5, atol=1e-6, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
