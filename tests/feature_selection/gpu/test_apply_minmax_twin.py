"""Device min-max replay equals the host ``_apply_minmax_njit``, for two seeds, with and without the clip."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


from mlframe.feature_selection.filters._apply_minmax_twin_gpu import apply_minmax_dev
from mlframe.feature_selection.filters.hermite_fe._minmax_replay import _apply_minmax_njit


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("has_clip", [False, True])
def test_minmax_device_matches_host(seed, has_clip):
    """Device min-max replay equals the host _apply_minmax_njit to 1e-12, with and without the clip."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(200_000) * 10.0
    lo, span, clip_val = float(x.min()), float(x.max() - x.min()), 0.9
    host = _apply_minmax_njit(x, lo, span, has_clip, clip_val)
    dev = apply_minmax_dev(x, lo, span, has_clip, clip_val)
    assert dev is not None
    err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} clip {has_clip} max abs error {err:.3e}")
    assert err <= 1e-12
