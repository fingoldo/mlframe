"""Parity of the Chao-Shen MI device twin against the host njit kernel, on two seeds and sparse tables."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._chao_shen import _joint_chao_shen_mi_njit
from mlframe.feature_selection.filters._chao_shen_twin_gpu import chao_shen_mi_dev


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("shape", [(3, 4), (12, 9), (40, 2)])
def test_chao_shen_mi_device_matches_host(seed, shape):
    """``chao_shen_mi_dev`` matches the host ``_joint_chao_shen_mi_njit`` within 1e-9 on sparse Poisson contingency tables of several shapes."""
    rng = np.random.default_rng(seed)
    joint = rng.poisson(0.6, size=shape).astype(np.int64)
    joint[0, 0] += 5
    host = float(_joint_chao_shen_mi_njit(joint))
    dev = chao_shen_mi_dev(joint)
    assert dev is not None
    assert abs(dev - host) <= 1e-9 * max(1.0, abs(host)), (dev, host)
