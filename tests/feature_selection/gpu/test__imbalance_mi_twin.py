"""Parity of ``_orthogonal_univariate_fe._imbalance_mi_twin_gpu.class_balanced_mi_batch_dev`` with the host ``_class_balanced_mi_batch_njit`` (two seeds, ties and an imbalanced target)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._orthogonal_univariate_fe import _imbalance_mi as host
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _imbalance_mi_twin_gpu as dev


def _cuda_ok() -> bool:
    """True when CuPy reports at least one CUDA device; False if the query raises."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() >= 1
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_ok(), reason="no CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_class_balanced_mi_device_matches_host(seed):
    """The device class-balanced MI batch matches the host njit batch within 1e-9 on an imbalanced 3-class target with tied and skewed columns."""
    rng = np.random.default_rng(seed)
    n, k, n_bins = 3001, 6, 12
    prior = np.array([0.90, 0.07, 0.03])
    y = rng.choice(3, size=n, p=prior).astype(np.int64)
    X = rng.standard_normal((n, k))
    X[:, 1] = np.round(X[:, 1])  # heavy ties
    X[:, 2] += 0.8 * (y == 2)  # signal on the rare class
    X[:, 4] = rng.exponential(size=n) ** 2
    class_w = (1.0 / (prior * 3.0)).astype(np.float64)
    ref = host._class_balanced_mi_batch_njit(np.ascontiguousarray(X), y, class_w, n_bins)
    got = dev.class_balanced_mi_batch_dev(X, y, class_w, n_bins=n_bins, real="double").get()
    err = float(np.max(np.abs(got - ref)))
    print(f"seed={seed} max_abs_err={err:.3e}")
    assert err < 1e-9, err
