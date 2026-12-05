"""Device per-candidate MI with a multi-column Y matches the host ``_mi_loop_parallel`` on two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._dynamic_cluster_discovery._dcd_member_rank_batch import _mi_loop_parallel
from mlframe.feature_selection.filters._dynamic_cluster_discovery._dcd_member_rank_batch_twin_gpu import mi_loop_parallel_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_mi_loop_parallel_device_matches_host(seed):
    """Device per-candidate MI with a two-column Y matches the host ``_mi_loop_parallel`` to within 1e-12."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    n = 4000
    nbins = np.array([5, 6, 4, 7, 5, 3, 4, 4], dtype=np.int64)
    fd = np.column_stack([rng.integers(0, int(b), n) for b in nbins]).astype(np.int32)
    fd[:, 4] = (fd[:, 0] + rng.integers(0, 2, n)) % nbins[4]
    cand = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    y = np.array([6, 7], dtype=np.int64)
    host = np.asarray(_mi_loop_parallel(fd, cand, y, nbins))
    dev = mi_loop_parallel_dev(fd, cand, y, nbins)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} max abs error {max_err}")
    assert max_err < 1e-12
