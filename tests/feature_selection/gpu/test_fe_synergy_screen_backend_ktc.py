"""Combo MM-MI KTC entry: four placements, sweep runs in each, the call sites equal the njit host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_synergy_screen_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._fe_synergy_screen import _combo_mm_mi_njit, _marginal_mm_mi


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    codes, cards, target, kt, n_cells = K._sweep_inputs({"n_samples": 4_000})
    want = float(_combo_mm_mi_njit(codes, cards, target, kt, n_cells))
    assert K.combo_mm_mi_auto(codes, cards, target, kt, n_cells) == pytest.approx(want, abs=1e-10)


def test_marginal_wrapper_matches_njit_order_one():
    """Check that marginal wrapper matches njit order one."""
    rng = np.random.default_rng(1)
    x = rng.integers(0, 5, 3_000)
    y = ((x + rng.integers(0, 2, 3_000)) % 3).astype(np.int64)
    want = float(_combo_mm_mi_njit(x.reshape(-1, 1).astype(np.int64), np.array([5], dtype=np.int64), y, 3, 5))
    assert _marginal_mm_mi(x, y) == pytest.approx(want, abs=1e-10)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
