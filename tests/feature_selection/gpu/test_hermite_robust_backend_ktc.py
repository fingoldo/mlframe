"""Huber IRLS KTC entry: four placements, sweep runs in each, the call site equals the host solve and the fit dispatcher routes through it."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters.hermite_fe import _hermite_robust_ktc as K
from mlframe.feature_selection.filters.hermite_fe._hermite_robust import _huber_irls_lstsq, fit_basis_coef_robust


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_solve():
    """Check that call site equals host solve."""
    B, y, _ = K._sweep_inputs({"n_samples": 4_000})
    np.testing.assert_allclose(K.huber_irls_auto(B, y), _huber_irls_lstsq(B, y), rtol=1e-5, atol=1e-7)


def test_row_weight_is_passed_through():
    """Check that row weight is passed through."""
    B, y, _ = K._sweep_inputs({"n_samples": 4_000})
    w = np.random.default_rng(1).uniform(0.5, 2.0, B.shape[0])
    np.testing.assert_allclose(K.huber_irls_auto(B, y, w), _huber_irls_lstsq(B, y, row_weight=w), rtol=1e-5, atol=1e-7)


def test_degenerate_solve_is_none():
    """Check that degenerate solve is none."""
    assert K.huber_irls_auto(np.ones((2, 5)), np.ones(2)) is None


def test_fit_dispatcher_uses_the_robust_solve_on_a_spiked_operand():
    """Check that fit dispatcher uses the robust solve on a spiked operand."""
    B, y, _ = K._sweep_inputs({"n_samples": 4_000})
    x = B[:, 1].copy()
    x[:6] *= 1000.0
    coef, used, _ = fit_basis_coef_robust(B, y, x)
    assert used and coef is not None
    np.testing.assert_allclose(coef, _huber_irls_lstsq(B, y), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-5, atol=1e-7, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
