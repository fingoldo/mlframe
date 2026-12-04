"""Expanding-statistic KTC entry: four placements, sweep runs in each, the call site equals a per-row python reference."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _temporal_agg_fe_ktc as K
from mlframe.feature_selection.filters._temporal_agg_fe import _expanding_stat_past_only


def _python_reference(vals: np.ndarray, codes: np.ndarray, stat: str) -> np.ndarray:
    """The statistic of each row's finite strict past within its entity, recomputed from scratch per row: the oracle of the tests."""
    out = np.full(vals.shape[0], np.nan)
    for i in range(vals.shape[0]):
        past = vals[:i][codes[:i] == codes[i]]
        past = past[np.isfinite(past)]
        if past.size == 0:
            continue
        out[i] = {"count": float(past.size), "mean": past.mean(), "std": past.std(ddof=1) if past.size > 1 else 0.0, "min": past.min(), "max": past.max()}[stat]
    return out


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("stat", ["count", "mean", "std", "min", "max"])
def test_call_site_equals_python_reference(stat):
    """Check that call site equals python reference."""
    vals, codes, _ = K._sweep_inputs({"n_samples": 400})
    np.testing.assert_allclose(_expanding_stat_past_only(vals, codes, stat), _python_reference(vals, codes, stat), rtol=1e-9, atol=1e-12, equal_nan=True)


def test_empty_input_returns_empty():
    """Check that empty input returns empty."""
    assert _expanding_stat_past_only(np.empty(0), np.empty(0, dtype=np.int64), "mean").shape == (0,)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
