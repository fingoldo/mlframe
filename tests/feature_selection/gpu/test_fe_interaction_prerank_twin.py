"""Parity of ``_fe_interaction_prerank_twin_gpu.abs_col_corr_dev`` against the host ``_abs_col_corr``."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fe_interaction_prerank import _abs_col_corr
from mlframe.feature_selection.filters._fe_interaction_prerank_twin_gpu import _cuda_available, abs_col_corr_dev

pytestmark = pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")


@pytest.mark.parametrize("real,tol", [("double", 1e-10), ("float", 1e-5)])
@pytest.mark.parametrize("seed", [0, 1])
def test_device_matches_host(seed, real, tol):
    """The device absolute column correlations with a vector match the host ``_abs_col_corr``, including a constant and a perfectly linear column."""
    rng = np.random.default_rng(seed)
    n, p = 4000, 37
    M = rng.standard_normal((n, p))
    M[:, 5] = 3.0
    v = rng.standard_normal(n)
    M[:, 7] = v * 2 + 1
    host = _abs_col_corr(M, v)
    dev = np.asarray(abs_col_corr_dev(M, v, real).get())
    err = float(np.max(np.abs(dev - host)))
    print(f"abs_col_corr real={real} seed={seed} max_abs={err:.3e}")
    assert err < tol, err
