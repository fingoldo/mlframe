"""Parity of the GPU twins in ``_fe_gain_stats_twin_gpu`` against the host plug-in MI functions of ``_fe_gain_stats``."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fe_gain_stats import paired_gain_se, plugin_mi_of_codes, pointwise_mi
from mlframe.feature_selection.filters._fe_gain_stats_twin_gpu import (
    _cuda_available,
    paired_gain_se_dev,
    plugin_mi_of_codes_dev,
    pointwise_mi_dev,
)

pytestmark = pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")


@pytest.mark.parametrize("real,tol", [("double", 1e-9), ("float", 1e-5)])
@pytest.mark.parametrize("seed", [0, 1])
def test_pointwise_and_plugin_mi_match_host(seed, real, tol):
    """Device pointwise MI and plug-in MI of random codes match the host ``pointwise_mi`` and ``plugin_mi_of_codes`` within ``tol``."""
    rng = np.random.default_rng(seed)
    n, nc, ky = 30000, 10, 4
    codes = rng.integers(0, nc, n).astype(np.int64)
    y = rng.integers(0, ky, n).astype(np.int64)
    host = pointwise_mi(codes, nc, y, ky)
    dev = np.asarray(pointwise_mi_dev(codes, nc, y, ky, real).get()).astype(np.float64)
    max_abs = float(np.max(np.abs(dev - host)))
    plug_err = abs(plugin_mi_of_codes_dev(codes, nc, y, ky, real) - plugin_mi_of_codes(codes, nc, y, ky))
    print(f"pointwise_mi real={real} seed={seed} max_abs={max_abs:.3e} plugin_abs={plug_err:.3e}")
    assert max_abs < tol, max_abs
    assert plug_err < tol


@pytest.mark.parametrize("real,tol", [("double", 1e-9), ("float", 1e-5)])
@pytest.mark.parametrize("seed", [0, 1])
def test_paired_gain_se_matches_host(seed, real, tol):
    """The device paired gain standard error matches the host ``paired_gain_se`` on two candidate and base code columns."""
    rng = np.random.default_rng(seed)
    n, nc, ky = 30000, 10, 3
    cand = rng.integers(0, nc, n).astype(np.int64)
    base = rng.integers(0, nc, n).astype(np.int64)
    y = rng.integers(0, ky, n).astype(np.int64)
    host = paired_gain_se(cand, base, y, ky, nc)
    dev = paired_gain_se_dev(cand, base, y, ky, nc, real)
    err = abs(dev - host)
    print(f"paired_gain_se real={real} seed={seed} abs_err={err:.3e}")
    assert err < tol * max(1.0, host)


def test_out_of_range_code_raises():
    """The device pointwise MI raises ``ValueError`` when a code is outside the declared number of categories."""
    codes = np.array([0, 1, 99], dtype=np.int64)
    y = np.array([0, 1, 0], dtype=np.int64)
    with pytest.raises(ValueError):
        pointwise_mi_dev(codes, 3, y, 2)
