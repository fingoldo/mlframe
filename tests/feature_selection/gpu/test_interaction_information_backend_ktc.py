"""Marginal-MI-of-codes KTC entry: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _interaction_information_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._interaction_information import _marginal_mi_codes


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    x, y, kx, ky, inv_n = K._sweep_inputs({"n_samples": 4_000})
    mi, occ = K.marginal_mi_codes_auto(x, y, kx, ky, inv_n)
    want_mi, want_occ = _marginal_mi_codes(x, y, kx, ky, inv_n)
    assert mi == pytest.approx(want_mi, abs=1e-10) and occ == want_occ


def test_independent_codes_and_int64_input():
    """Check that independent codes and int64 input."""
    rng = np.random.default_rng(2)
    x = rng.integers(0, 5, 3_000).astype(np.int64)
    y = rng.integers(0, 3, 3_000).astype(np.int64)
    mi, occ = K.marginal_mi_codes_auto(x, y, 7, 3, 1.0 / 3_000)
    want_mi, want_occ = _marginal_mi_codes(x, y, 7, 3, 1.0 / 3_000)
    assert mi == pytest.approx(want_mi, abs=1e-10) and occ == want_occ == 5


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
