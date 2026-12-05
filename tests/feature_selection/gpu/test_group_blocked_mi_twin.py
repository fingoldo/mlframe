"""Device group-blocked MI matches the host ``_group_blocked_mi`` on two seeds, with missing codes, small groups skipped, and Miller-Madow on and off."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters.info_theory._group_mi import _group_blocked_mi, prepare_group_segments
from mlframe.feature_selection.filters.info_theory._group_blocked_mi_twin_gpu import group_blocked_mi_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _data(seed, n=6000, K_x=6, K_y=3):
    """Group keys of uneven size, codes with a group-dependent dependence on y, and a few missing codes."""
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, 40, n)
    codes_x = rng.integers(0, K_x, n).astype(np.int64)
    codes_y = np.where(rng.random(n) < 0.5, codes_x % K_y, rng.integers(0, K_y, n)).astype(np.int64)
    codes_x[rng.random(n) < 0.02] = -1
    return codes_x, codes_y, groups


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("use_mm", [False, True])
def test_group_blocked_mi_device_matches_host(seed, use_mm):
    """``group_blocked_mi_dev`` matches the host ``_group_blocked_mi`` within 1e-12, with Miller-Madow on or off."""
    _needs_gpu()
    cx, cy, groups = _data(seed)
    sort_idx, offsets = prepare_group_segments(groups)
    host = float(_group_blocked_mi(cx, cy, sort_idx, offsets, 6, 3, 25, True, use_mm))
    dev = group_blocked_mi_dev(cx, cy, sort_idx, offsets, 6, 3, 25, True, use_mm)
    assert dev is not None
    assert math.isfinite(host) and math.isfinite(dev)
    max_err = abs(host - dev)
    print(f"seed {seed} use_mm {use_mm} host {host:.12f} dev {dev:.12f} max abs error {max_err}")
    assert max_err < 1e-12
