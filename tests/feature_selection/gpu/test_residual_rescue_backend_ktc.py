"""Residual-rescue solver KTC entries: four placements each, sweep runs in each, the call sites equal the host solvers."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _residual_rescue_fe as H
from mlframe.feature_selection.filters import _residual_rescue_ols_ktc as K

_ENTRIES = [(K._SPEC, K._auto, K._SWEEP_ROWS), (K._SPEC_GRAM, K._auto_gram, K._SWEEP_ORDERS)]


@pytest.mark.parametrize("entry", _ENTRIES)
def test_registered_with_four_placements(entry):
    """Check that registered with four placements."""
    assert entry[0] is not None and tuple(entry[0].residencies) == F.SWEEP_PLACEMENTS


def test_ols_call_site_equals_host():
    """Check that ols call site equals host."""
    A, B = K._sweep_inputs({"n_samples": 3_000})
    np.testing.assert_allclose(K.ols_solve_auto(A, B), H._ols_solve(A, B), rtol=1e-6, atol=1e-9)
    B2 = np.stack([B, 2 * B], axis=1)
    np.testing.assert_allclose(K.ols_solve_auto(A, B2), H._ols_solve(A, B2), rtol=1e-6, atol=1e-9)


def test_gram_call_site_equals_host_and_rank_deficient_pseudo_inverse():
    """Check that gram call site equals host and rank deficient pseudo inverse."""
    G, r = K._sweep_gram_inputs({"n_samples": 12})
    np.testing.assert_allclose(K.solve_normal_equations_auto(G, r), H._solve_normal_equations(G, r), rtol=1e-6, atol=1e-9)
    G[:, 3] = G[:, 2]
    G[3, :] = G[2, :]
    np.testing.assert_allclose(K.solve_normal_equations_auto(G, G @ r), H._solve_normal_equations(G, G @ r), rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
@pytest.mark.parametrize("entry", _ENTRIES)
def test_sweep_runs_in_every_placement(entry, scenario):
    """Check that sweep runs in every placement."""
    a = entry[1]
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-6, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(entry[2]) + 1
