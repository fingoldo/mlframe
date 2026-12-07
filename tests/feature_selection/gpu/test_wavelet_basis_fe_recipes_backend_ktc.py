"""Wavelet held-out R^2 KTC entry: four placements, sweep runs in each, the call site equals the numpy form."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _wavelet_basis_fe_recipes_ktc as K
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe.feature_selection.filters._wavelet_basis_fe_recipes import _heldout_r2


def _numpy_reference(v: np.ndarray, y: np.ndarray) -> float:
    """The mask-and-corrcoef form of the held-out squared correlation: the oracle of the tests."""
    ho = np.arange(v.shape[0]) % 3 == 0
    a = np.asarray(v[ho], dtype=_crit_np_dtype())
    b = np.asarray(y[ho], dtype=_crit_np_dtype())
    if a.size < 10 or float(a.std()) < 1e-12 or float(b.std()) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1] ** 2)


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_numpy_form():
    """Check that call site equals numpy form."""
    v, y = K._sweep_inputs({"n_samples": 6_000})
    np.testing.assert_allclose(_heldout_r2(v, y), _numpy_reference(v, y), rtol=1e-6)
    np.testing.assert_allclose(_heldout_r2(np.abs(v), y), _numpy_reference(np.abs(v), y), rtol=1e-6)


def test_degenerate_inputs_score_zero():
    """Check that degenerate inputs score zero."""
    v, y = K._sweep_inputs({"n_samples": 600})
    assert _heldout_r2(np.ones_like(v), y) == 0.0
    assert _heldout_r2(v[:20], y[:20]) == 0.0
    assert _heldout_r2(v, np.zeros_like(y)) == 0.0


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-7, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
