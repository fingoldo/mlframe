"""Leak-score KTC entry: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _leak_suspects_ktc as K


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_binary_continuous_and_degenerate():
    """Check that call site equals host binary continuous and degenerate."""
    col, y = K._sweep_inputs({"n_samples": 4_000})
    assert K.leak_score_auto(col, y) == pytest.approx(K._host_fn(col, y), abs=1e-9)
    rng = np.random.default_rng(1)
    yc = col * 2 + rng.standard_normal(col.shape[0])
    assert K.leak_score_auto(col, yc) == pytest.approx(K._host_fn(col, yc), abs=1e-9)
    assert K.leak_score_auto(np.ones(500), np.arange(500) % 2) == 0.0
    assert K.leak_score_auto(col[:10], y[:10]) == 0.0


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
