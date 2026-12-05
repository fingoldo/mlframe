"""Parity of the class-array device twins against the host ``_class_mi_kernels`` functions, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters.info_theory._class_mi_kernels import (
    compute_mi_from_classes,
    compute_relevance_score,
    compute_su_from_classes,
    weighted_class_freqs,
)
from mlframe.feature_selection.filters.info_theory._class_mi_kernels_twin_gpu import (
    compute_mi_from_classes_dev,
    compute_relevance_score_dev,
    compute_su_from_classes_dev,
    weighted_class_freqs_dev,
)


def _make(seed):
    """Build a seeded pair of class-code arrays of 20000 rows, 6 x-classes and 4 y-classes where y partly follows x. Returns the codes and their class
    frequencies.
    """
    rng = np.random.default_rng(seed)
    n, kx, ky = 20000, 6, 4
    cx = rng.integers(0, kx, n).astype(np.int64)
    cy = np.where(rng.random(n) < 0.5, cx % ky, rng.integers(0, ky, n)).astype(np.int64)
    fx = np.bincount(cx, minlength=kx) / n
    fy = np.bincount(cy, minlength=ky) / n
    return cx, fx, cy, fy


@pytest.mark.parametrize("seed", [0, 1])
def test_compute_mi_from_classes_device_matches_host(seed):
    """Device mutual information from class codes matches the host value within a relative tolerance of 1e-9."""
    cx, fx, cy, fy = _make(seed)
    host = float(compute_mi_from_classes(cx, fx, cy, fy))
    dev = compute_mi_from_classes_dev(cx, fx, cy, fy)
    assert dev is not None
    err = abs(dev - host)
    print(f"compute_mi_from_classes seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-9 * max(1.0, abs(host))


@pytest.mark.parametrize("seed", [0, 1])
def test_compute_su_from_classes_device_matches_host(seed):
    """Device symmetric uncertainty from class codes matches the host value within a relative tolerance of 1e-9."""
    cx, fx, cy, fy = _make(seed)
    host = float(compute_su_from_classes(cx, fx, cy, fy))
    dev = compute_su_from_classes_dev(cx, fx, cy, fy)
    assert dev is not None
    err = abs(dev - host)
    print(f"compute_su_from_classes seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-9 * max(1.0, abs(host))


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("use_su", [False, True])
def test_compute_relevance_score_device_matches_host(seed, use_su):
    """Device relevance score matches the host score for both values of use_su within a relative tolerance of 1e-9."""
    cx, fx, cy, fy = _make(seed)
    host = float(compute_relevance_score(use_su, cx, fx, cy, fy))
    dev = compute_relevance_score_dev(use_su, cx, fx, cy, fy)
    assert dev is not None
    err = abs(dev - host)
    print(f"compute_relevance_score su={use_su} seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-9 * max(1.0, abs(host))


@pytest.mark.parametrize("seed", [0, 1])
def test_weighted_class_freqs_device_matches_host(seed):
    """Device weighted class frequencies match the host result element-wise on seeded weighted class labels."""
    rng = np.random.default_rng(seed)
    n, K = 30000, 17
    classes = rng.integers(0, K, n).astype(np.int64)
    weights = rng.uniform(0.1, 2.0, n)
    host = np.asarray(weighted_class_freqs(classes, weights, K), dtype=np.float64)
    dev = weighted_class_freqs_dev(classes, weights, K)
    assert dev is not None
    err = float(np.max(np.abs(dev - host)))
    print(f"weighted_class_freqs seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-12
