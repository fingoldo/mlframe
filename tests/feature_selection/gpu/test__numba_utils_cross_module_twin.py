"""Device analytic p-value (one thread per candidate, incomplete gamma on the device) matches ``_analytic_p_value`` of the host for two seeds; the max abs error is printed."""

from __future__ import annotations

import numpy as np
import pytest
from numba import njit

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._numba_utils_cross_module import _analytic_p_value
from mlframe.feature_selection.filters._numba_utils_cross_module_twin_gpu import analytic_p_value_dev


@njit(cache=False)
def _host_p_values(mi, n, n_classes):
    """The host ``_analytic_p_value`` applied to every candidate."""
    out = np.empty(mi.shape[0], dtype=np.float64)
    for c in range(mi.shape[0]):
        out[c] = _analytic_p_value(mi[c], n, n_classes)
    return out


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _candidates(seed):
    """Candidate gains spanning both branches of the incomplete gamma (x below and above a + 1), with the zero and tiny gains of a permuted label."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(50, 20000))
    n_classes = int(rng.integers(2, 12))
    mi = rng.uniform(0.0, 0.4, 4000)
    mi[:8] = [0.0, -0.1, 1e-12, 1e-7, 5e-4, 0.05, 0.2, 0.9]
    return mi, n, n_classes


@pytest.mark.parametrize("seed", [0, 1])
def test_analytic_p_value_device_matches_host(seed):
    """Device analytic p-values match the host _analytic_p_value to 1e-9 and stay within [0, 1]."""
    _needs_gpu()
    mi, n, n_classes = _candidates(seed)
    host = _host_p_values(mi, n, n_classes)
    dev = analytic_p_value_dev(mi, n, n_classes)
    assert dev is not None
    err = float(np.max(np.abs(dev - host)))
    print(f"[analytic_p_value seed={seed}] n={n} K={n_classes} max abs error = {err:.3e}")
    assert err < 1e-9
    assert np.all((dev >= 0.0) & (dev <= 1.0))
