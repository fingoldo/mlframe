"""The njit and the device G-test tails equal ``scipy.stats.chi2.sf`` on both branches of the incomplete gamma.

The continued-fraction branch (``x >= a + 1``, every gain past a few nats of evidence) returned ``exp(-x + a ln x - lgamma a)`` without the fraction itself, so the p-value of a 2 x 2 table at
``2 n gain = 23`` was 1.6e-5 instead of 1.3e-6, and the honest null's analytic root test rejected splits the production binning (scipy) accepts. The host and device twins were only ever checked
against each other.
"""

from __future__ import annotations

import numpy as np
import pytest
from numba import njit
from scipy.stats import chi2

from tests.feature_selection.gpu._gpu_support import has_device


def _device_usable() -> bool:
    """True when cupy imports and a CUDA device answers."""
    try:
        import cupy as cp
    except Exception:
        return False
    return bool(has_device(cp))

from mlframe.feature_selection.filters._numba_utils_cross_module import _analytic_p_value


@njit(cache=False)
def _host_p_values(mi, n, n_classes):
    """The njit ``_analytic_p_value`` of every gain."""
    out = np.empty(mi.shape[0], dtype=np.float64)
    for c in range(mi.shape[0]):
        out[c] = _analytic_p_value(mi[c], n, n_classes)
    return out


def _grid():
    """Gains whose G statistics span both incomplete-gamma branches, for 2, 3 and 9 classes."""
    n = 30000
    mi = np.geomspace(1e-7, 2e-2, 400)
    return mi, n


@pytest.mark.parametrize("n_classes", [2, 3, 9])
def test_njit_analytic_p_value_matches_scipy(n_classes):
    """Relative error below 1e-10 against scipy wherever the p-value is above 1e-300."""
    mi, n = _grid()
    ref = chi2.sf(2.0 * n * mi, n_classes - 1)
    got = _host_p_values(mi, n, n_classes)
    keep = ref > 1e-300
    assert np.max(np.abs(got[keep] - ref[keep]) / ref[keep]) < 1e-10


@pytest.mark.skipif(not _device_usable(), reason="no usable CUDA device")
@pytest.mark.parametrize("n_classes", [2, 3, 9])
def test_device_analytic_p_value_matches_scipy(n_classes):
    """The device twin has the same fix: relative error below 1e-10 against scipy."""
    from mlframe.feature_selection.filters._numba_utils_cross_module_twin_gpu import analytic_p_value_dev

    mi, n = _grid()
    ref = chi2.sf(2.0 * n * mi, n_classes - 1)
    got = analytic_p_value_dev(mi, n, n_classes)
    assert got is not None
    keep = ref > 1e-300
    assert np.max(np.abs(got[keep] - ref[keep]) / ref[keep]) < 1e-10
