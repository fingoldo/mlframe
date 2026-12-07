"""Maxima-of-permutation-MI KTC entry: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._mrmr_fit_impl import _fallback_maxt_ktc as K
from mlframe.feature_selection.filters._mrmr_fit_impl._fallback_maxt import _plain_null_maxima, fallback_maxt_floor


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    y, cand, n_x, n_y, seed, n_perm = K._sweep_inputs({"n_samples": 3_000})
    got = K.plain_null_maxima_auto(cand, n_x, y, n_y, seed, n_perm)
    np.testing.assert_allclose(got, _plain_null_maxima(cand, n_x, y, n_y, seed, n_perm), rtol=1e-9, atol=1e-12)


def test_large_permutation_matrix_stays_on_host(monkeypatch):
    """Check that large permutation matrix stays on host."""
    monkeypatch.setattr(K, "_PERM_BYTES_MAX", 1)
    monkeypatch.setattr(K, "_auto", lambda *a: pytest.fail("the cache must not be asked"))
    y, cand, n_x, n_y, seed, n_perm = K._sweep_inputs({"n_samples": 1_000})
    got = K.plain_null_maxima_auto(cand, n_x, y, n_y, seed, n_perm)
    np.testing.assert_array_equal(got, _plain_null_maxima(cand, n_x, y, n_y, seed, n_perm))


def test_floor_runs_through_the_call_site():
    """Check that floor runs through the call site."""
    rng = np.random.default_rng(1)
    n = 2_000
    data = rng.integers(0, 4, (n, 4)).astype(np.int64)
    nbins = np.full(4, 4, dtype=np.int64)
    observed, null_max = fallback_maxt_floor(data, nbins, 3, [0, 1, 2], 0.01, n_perm=20, seed=7)
    assert observed.shape == (3,) and null_max.shape == (20,) and (null_max >= 0).all()


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
