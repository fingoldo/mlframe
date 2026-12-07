"""Parity of the joint-table MI device twin against the host `_mdlp_honest_bycol_njit._mi_from_joint`, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._mdlp_honest_bycol_njit import _mi_from_joint
from mlframe.feature_selection.filters._mdlp_honest_bycol_njit_twin_gpu import mi_from_joint_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_joint_mi_device_matches_host(seed):
    """Device plug-in MI of a random joint table matches the host _mi_from_joint within a relative tolerance of 1e-9."""
    rng = np.random.default_rng(seed)
    joint = rng.integers(0, 60, size=(7, 5)).astype(np.int64)
    n = int(joint.sum())
    host = float(_mi_from_joint(joint) if "_mdlp_honest_bycol_njit" == "_mah" else _mi_from_joint(joint, joint.shape[0], joint.shape[1], n))
    dev = mi_from_joint_dev(joint, n)
    assert dev is not None
    err = abs(dev - host)
    print(f"mdlp_plugin_mi seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-9 * max(1.0, abs(host))
