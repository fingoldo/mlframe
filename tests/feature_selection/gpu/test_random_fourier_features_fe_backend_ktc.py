"""Random Fourier expansion KTC entry: four placements, sweep runs in each, the call site equals the numpy blocked form."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _random_fourier_features_fe_ktc as K
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe.feature_selection.filters._random_fourier_features_fe import _apply_rff_params


def _numpy_reference(X, W, b, bandwidth) -> np.ndarray:
    """The numpy form (double matmul, divide, add, cosine, scale, cast): the oracle of the tests."""
    dtype = _crit_np_dtype()
    Z = (np.asarray(X, dtype=dtype).astype(np.float64) @ np.asarray(W, dtype=np.float64)) / bandwidth + b  # Intentional float64: the projection runs in double
    return (np.sqrt(2.0 / W.shape[1]) * np.cos(Z)).astype(dtype)


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_numpy_form():
    """Check that call site equals numpy form."""
    X, W, b, bw = K._sweep_inputs({"n_samples": 3_000})
    got = _apply_rff_params(X, W, b, bw)
    assert got.dtype == _crit_np_dtype() and got.shape == (3_000, W.shape[1])
    np.testing.assert_allclose(got, _numpy_reference(X, W, b, bw), rtol=1e-5, atol=1e-6)


def test_one_dimensional_input_and_empty_block():
    """Check that one dimensional input and empty block."""
    X, W, b, bw = K._sweep_inputs({"n_samples": 50})
    col = _apply_rff_params(X[:, 0], W[:1], b, bw)
    np.testing.assert_allclose(col, _numpy_reference(X[:, :1], W[:1], b, bw), rtol=1e-5, atol=1e-6)
    assert _apply_rff_params(X[:0], W, b, bw).shape == (0, W.shape[1])


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-5, atol=1e-6, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
