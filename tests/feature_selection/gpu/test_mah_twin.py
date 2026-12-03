"""Parity of the joint-table MI device twin against the host `_mah._mi_from_joint`, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._mah import _mi_from_joint
from mlframe.feature_selection.filters._mah_twin_gpu import mi_from_joint_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_joint_mi_device_matches_host(seed):
    """The device mutual information of a random joint count table matches the host ``_mi_from_joint`` to a relative 1e-9."""
    rng = np.random.default_rng(seed)
    joint = rng.integers(0, 60, size=(7, 5)).astype(np.int64)
    n = int(joint.sum())
    host = float(_mi_from_joint(joint) if "_mah" == "_mah" else _mi_from_joint(joint, joint.shape[0], joint.shape[1], n))
    dev = mi_from_joint_dev(joint, n)
    assert dev is not None
    err = abs(dev - host)
    print(f"mah_plugin_mi seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-9 * max(1.0, abs(host))
