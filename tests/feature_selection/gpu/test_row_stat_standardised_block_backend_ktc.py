"""Standardised-block KTC entry: four placements, sweep runs in each, the call site equals the host block."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _row_stat_fe_ktc as K
from mlframe.feature_selection.filters._row_stat_fe import _standardised_block


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_block_and_scrubs_non_finite():
    """Check that call site equals host block and scrubs non finite."""
    A, mu, sd = K._sweep_inputs({"n_samples": 5_000})
    got = K.standardised_block_auto(A, mu, sd)
    want = _standardised_block(A, mu, sd)
    assert got.shape == want.shape and got.flags["C_CONTIGUOUS"] and np.isfinite(got).all()
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


def test_empty_block_keeps_the_host_answer():
    """Check that empty block keeps the host answer."""
    A = np.zeros((0, 3), dtype=np.float32)
    assert K.standardised_block_auto(A, np.zeros(3), np.ones(3)).shape == (3, 0)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-5, atol=1e-6, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
