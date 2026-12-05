"""Device split scorer of the honest MDLP recursion matches ``_mdlp_best_split_inc_njit`` on two seeds, for 3 classes and for 2 (binary path); prints the max abs error."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters.supervised_binning import _mdlp_best_split_inc_njit
from mlframe.feature_selection.filters._mdlp_honest_split_twin_gpu import best_split_batch_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _segments(seed: int, n_classes: int):
    """Sorted segments with ties in ``x`` (rounded values) and label regimes, one of them tiny and one of them a constant label."""
    rng = np.random.default_rng(seed)
    segs = []
    for n in (4000, 1500, 37, 3):
        x = np.round(rng.normal(size=n) + rng.integers(0, n_classes, size=n), 1)
        y = np.clip(np.round(x).astype(np.int64) % n_classes, 0, n_classes - 1)
        flip = rng.random(n) < 0.15
        y = np.where(flip, rng.integers(0, n_classes, size=n), y).astype(np.int64)
        o = np.lexsort((y, x))
        segs.append((x[o].copy(), y[o].copy()))
    segs.append((np.linspace(0, 1, 50), np.zeros(50, dtype=np.int64)))
    return segs


@pytest.mark.parametrize("n_classes", [3, 2])
@pytest.mark.parametrize("seed", [11, 4242])
def test_split_scorer_device_matches_host(n_classes, seed):
    """Device split scorer matches the host _mdlp_best_split_inc_njit on split index, child counts and gains."""
    _needs_gpu()
    segs = _segments(seed, n_classes)
    min_split = 5
    got = best_split_batch_dev([s[0] for s in segs], [s[1] for s in segs], n_classes, min_split)
    assert got is not None
    max_gain_err = 0.0
    max_h_err = 0.0
    for (x, y), (idx, gain, h, nl, nr) in zip(segs, got):
        h_idx, h_gain, h_full, h_nl, h_nr = _mdlp_best_split_inc_njit(x, y, n_classes, min_split)
        assert idx == h_idx
        assert nl == h_nl and nr == h_nr
        if h_idx >= 0:
            max_gain_err = max(max_gain_err, abs(gain - h_gain))
        max_h_err = max(max_h_err, abs(h - h_full))
    print(f"[split scorer C={n_classes} seed={seed}] max abs gain err={max_gain_err:.3e} max abs h_full err={max_h_err:.3e}")
    assert max_gain_err <= 1e-9
    assert max_h_err <= 1e-9
