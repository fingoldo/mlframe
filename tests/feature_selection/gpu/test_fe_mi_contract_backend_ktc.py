"""MI tiebreak-grid KTC entry: four placements, sweep runs in each, the call site equals the scalar host function applied per value."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_mi_contract_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._fe_mi_contract import quantize_mi_tiebreak


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_scalar_loop_with_nonfinite_values():
    """Check that call site equals scalar loop with nonfinite values."""
    mi, _q = K._sweep_inputs({"n_samples": 5_000})
    mi[3] = np.inf
    mi[4] = -np.inf
    got = K.quantize_mi_tiebreak_auto(mi)
    want = np.asarray([quantize_mi_tiebreak(float(v)) for v in mi])
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-15, equal_nan=True)


def test_non_positive_quantum_returns_values_unchanged_and_empty_input_is_empty():
    """Check that non positive quantum returns values unchanged and empty input is empty."""
    mi = np.array([0.123456789, 0.5])
    np.testing.assert_array_equal(K.quantize_mi_tiebreak_auto(mi, 0.0), mi)
    assert K.quantize_mi_tiebreak_auto(np.zeros(0)).shape == (0,)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=1e-15, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
