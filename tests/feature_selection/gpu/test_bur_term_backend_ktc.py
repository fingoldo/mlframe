"""Pairwise-MI KTC entry: four placements, sweep runs in each, the call site equals the host njit function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _bur_term_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._bur_term import _mi_pair_njit


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function_for_int32_and_int64_codes():
    """Check that call site equals host function for int32 and int64 codes."""
    x, y, kx, ky = K._sweep_inputs({"n_samples": 4_000})
    want = _mi_pair_njit(x, y, kx, ky)
    assert K.mi_pair_auto(x, y, kx, ky) == pytest.approx(want, abs=1e-10)
    assert K.mi_pair_auto(x.astype(np.int32), y.astype(np.uint8), kx, ky) == pytest.approx(want, abs=1e-10)


def test_independent_columns_and_empty_input():
    """Check that independent columns and empty input."""
    rng = np.random.default_rng(1)
    x = rng.integers(0, 4, 2_000)
    y = rng.integers(0, 3, 2_000)
    assert K.mi_pair_auto(x, y, 4, 3) == pytest.approx(_mi_pair_njit(x, y, 4, 3), abs=1e-10)
    assert K.mi_pair_auto(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), 4, 3) == 0.0


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
