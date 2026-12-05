"""Parity of the _batch_pair_mi_cuda_kernels device twin ``mi_from_joint_counts`` against its host kernel, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._batch_pair_mi_cuda_kernels import _mi_from_joint_counts
from mlframe.feature_selection.filters._batch_pair_mi_cuda_kernels_twin_gpu import mi_from_joint_counts_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_mi_from_joint_counts_device_matches_host(seed):
    """The device ``mi_from_joint_counts_dev`` matches the host ``_mi_from_joint_counts`` over a batch of pair tables to an absolute 1e-9."""
    rng = np.random.default_rng(seed)
    P, mc, ncy, n = 20, 6, 4, 3000
    joint_cards = rng.integers(1, mc + 1, P).astype(np.int64)
    joint = rng.integers(0, 50, size=(P, mc, ncy)).astype(np.int64)
    fx = joint.sum(axis=2).astype(np.int64)
    freqs_y = rng.dirichlet(np.ones(ncy))
    host = np.asarray(_mi_from_joint_counts(joint, fx, freqs_y, n, joint_cards), dtype=np.float64)
    dev = mi_from_joint_counts_dev(joint, fx, freqs_y, n, joint_cards)
    assert dev is not None
    err = float(np.max(np.abs(dev - host)))
    print(f"mi_from_joint_counts seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-9
