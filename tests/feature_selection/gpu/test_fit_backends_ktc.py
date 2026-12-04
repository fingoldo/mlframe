"""Ridge and logistic-Newton KTC entries: four placements, sweep runs in each, call sites equal the host fit."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _fe_probe_ridge_ktc as R
from mlframe.feature_selection.filters import _fe_accuracy_gate_newton_ktc as N

MODS = [R, N]


@pytest.mark.parametrize("K", MODS)
def test_spec_registered_with_all_four_placements(K):
    """Check that spec registered with all four placements."""
    assert K._SPEC is not None
    assert tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_ridge_dispatch_equals_host():
    """Check that ridge dispatch equals host."""
    X, y = R._sweep_inputs({"n_samples": 3_000})
    w, b = R.fit_ridge_closed_form_auto(X, y, 1.0)
    w0, b0 = R._host_fit(X, y, 1.0)
    np.testing.assert_allclose(w, w0, rtol=1e-9, atol=1e-12)
    assert abs(b - b0) < 1e-9


def test_newton_dispatch_equals_host():
    """Check that newton dispatch equals host."""
    X, y = N._sweep_inputs({"n_samples": 3_000})
    w, _b = N.fit_logistic_ridge_newton_auto(X, y, 1.0)
    w0, _b0 = N._host_fit(X, y, 1.0)
    np.testing.assert_allclose(w, w0, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("K", MODS)
@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(K, scenario):
    """Check that sweep runs in every placement."""
    tuner = F.host_device_sweep(K.__name__, K._sweep_host, K._sweep_device, rtol=1e-6, atol=1e-8, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
