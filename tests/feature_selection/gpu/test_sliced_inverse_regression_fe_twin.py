"""Parity of ``_sliced_inverse_regression_fe_twin_gpu.sir_fit_dev`` with the host ``_sir_fit`` (subspace parity, signs free; two seeds)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _sliced_inverse_regression_fe as host
from mlframe.feature_selection.filters import _sliced_inverse_regression_fe_twin_gpu as dev
from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _quantile_bin


def _cuda_ok() -> bool:
    """Return True when cupy reports at least one CUDA device, False when the query fails or finds none."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() >= 1
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_ok(), reason="no CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_sir_fit_device_matches_host_subspace(seed):
    """Device SIR fit on a nonlinear single-index model returns the same directions subspace as the host _sir_fit."""
    rng = np.random.default_rng(seed)
    n, p = 4000, 6
    X = rng.normal(size=(n, p))
    beta = rng.normal(size=p)
    y = np.tanh(X @ beta) + 0.1 * rng.normal(size=n)
    ref = host._sir_fit(X, y, n_slices=8, n_directions=2, caller="test")
    assert ref is not None
    slice_ids = _quantile_bin(y, nbins=8)
    got = dev.sir_fit_dev(X, slice_ids, n_directions=2)
    assert got is not None
    x_mean_d, V_d = got
    x_mean_h, V_h = ref
    err_mean = float(np.max(np.abs(x_mean_d.get() - x_mean_h)))
    assert err_mean < 1e-5, err_mean
    V_d = V_d.get()
    for k in range(V_h.shape[1]):
        cos = abs(float(np.dot(V_d[:, k], V_h[:, k]))) / (np.linalg.norm(V_d[:, k]) * np.linalg.norm(V_h[:, k]))
        assert cos > 1 - 1e-4, (k, cos)


def test_sir_fit_device_single_slice_returns_none():
    """sir_fit_dev returns None when all rows fall into a single slice."""
    X = np.random.default_rng(0).normal(size=(200, 3))
    assert dev.sir_fit_dev(X, np.zeros(200, dtype=np.int64), n_directions=1) is None
