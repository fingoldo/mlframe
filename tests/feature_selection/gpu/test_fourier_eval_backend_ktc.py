"""Fourier basis KTC entry: four placements, sweep runs in each, the host equals the direct sin/cos sum and the call sites equal the host."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import bases_ktc as K
from mlframe.feature_selection.filters.hermite_fe._nonpoly_cells import nonpoly_cell


def _direct_sum(z, c):
    """The direct ``sum_k a_k sin(2 pi k z) + b_k cos(2 pi k z)`` kept as the oracle of the recurrence host."""
    out = np.zeros(len(z))
    for k in range(1, len(c) // 2 + 1):
        out += c[2 * (k - 1)] * np.sin(2 * np.pi * k * z) + c[2 * (k - 1) + 1] * np.cos(2 * np.pi * k * z)
    return out


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_host_equals_direct_sum():
    """Check that host equals direct sum."""
    z, c = K._sweep_inputs({"n_samples": 5_000})
    np.testing.assert_allclose(K._host(z, c), _direct_sum(z, c), atol=1e-10)


def test_call_site_equals_host_and_empty_input():
    """Check that call site equals host and empty input."""
    z, c = K._sweep_inputs({"n_samples": 4_000})
    np.testing.assert_allclose(K.fourier_eval_auto(z, c), K._host(z, c), atol=1e-10)
    assert K.fourier_eval_auto(np.empty(0), c).shape == (0,)


def test_nonpoly_cell_fourier_is_one_harmonic():
    """Check that nonpoly cell fourier is one harmonic."""
    z = np.random.default_rng(2).random(1_000)
    np.testing.assert_allclose(nonpoly_cell("fourier", z, 1, None), np.sin(2 * np.pi * z), atol=1e-10)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-10, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
