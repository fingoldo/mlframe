"""Device relevance (MI and SU) of a densified column matches the host ``_relevance_from_dense`` for two seeds; the max abs error is printed."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters.info_theory._dense_relevance import _relevance_from_dense
from mlframe.feature_selection.filters._dense_relevance_twin_gpu import relevance_from_dense_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _data(seed, n=4000, ncols=3, K_x=6, K_y=4):
    """A densified block of ``ncols`` integer columns, the labels, and the per-column and label frequencies."""
    rng = np.random.default_rng(seed)
    classes_dense = rng.integers(0, K_x, size=(n, ncols)).astype(np.int32)
    classes_y = ((classes_dense[:, 0] + rng.integers(0, K_y, n)) % K_y).astype(np.int32)
    freqs_dense = np.zeros((ncols, K_x), dtype=np.float64)  # Intentional float64: host reference frequencies
    for c in range(ncols):
        freqs_dense[c] = np.bincount(classes_dense[:, c], minlength=K_x) / n
    freqs_y = np.bincount(classes_y, minlength=K_y) / n
    return classes_dense, freqs_dense, classes_y, freqs_y.astype(np.float64)  # Intentional float64: host reference frequencies


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("use_su", [False, True])
def test_relevance_device_matches_host(seed, use_su):
    """``relevance_from_dense_dev`` matches the host ``_relevance_from_dense`` for every column, as MI or as symmetric uncertainty, within 1e-9."""
    _needs_gpu()
    cd, fd, cy, fy = _data(seed)
    K_x = fd.shape[1]
    errs = []
    for k in range(cd.shape[1]):
        host = float(_relevance_from_dense(use_su, cd, k, fd, K_x, cy, fy, np.float64))
        dev = relevance_from_dense_dev(use_su, cd, k, fd, K_x, cy, fy)
        assert dev is not None
        errs.append(abs(host - dev))
    max_err = max(errs)
    print(f"seed {seed} su {use_su} max abs error {max_err}")
    assert max_err < 1e-9
