"""Stability-cluster marginal |corr| KTC entry: four placements, sweep runs in each, the call site equals the host screen."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _stability_cluster_ktc as K
from mlframe.feature_selection.filters._stability_cluster import _marginal_abs_corr_host


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_screen_in_double_and_single():
    """Check that call site equals host screen in double and single."""
    X, y, _ = K._sweep_inputs({"n_samples": 3_000})
    np.testing.assert_allclose(K.marginal_abs_corr_auto(X, y, np.float64), _marginal_abs_corr_host(X, y, np.float64), rtol=1e-7, atol=1e-9)
    X32 = X.astype(np.float32)
    np.testing.assert_allclose(K.marginal_abs_corr_auto(X32, y, np.float32), _marginal_abs_corr_host(X32, y, np.float32), rtol=1e-3, atol=1e-4)


def test_constant_column_and_constant_target_score_zero():
    """Check that constant column and constant target score zero."""
    X, y, _ = K._sweep_inputs({"n_samples": 1_000})
    assert K.marginal_abs_corr_auto(X, y, np.float64)[-1] == 0.0
    assert not K.marginal_abs_corr_auto(X, np.ones(1_000), np.float64).any()


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-7, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
