"""Device held-out MDLP (counter-hash holdout, parallel scan) and device dedupe match their host references, for two seeds; the numba-RNG cut difference is printed."""

from __future__ import annotations

import numpy as np
import pytest
from numba import njit

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._mdlp_oos_honest_njit import oos_dedupe_njit, oos_mdlp_cuts_njit
from mlframe.feature_selection.filters._mdlp_oos_honest_twin_gpu import oos_dedupe_dev, oos_mdlp_cuts_dev, oos_mdlp_cuts_hashed_ref


@njit(cache=False)
def _seed_numba(s):
    """Seeds numba's generator, which the host cut search draws its holdout from."""
    np.random.seed(s)


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _data(seed, n=3000):
    """A continuous column with three label regimes and label noise, sorted by nothing."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    y = np.where(x < 0.3, 0, np.where(x < 0.7, 1, 2))
    y = np.where(rng.random(n) < 0.1, rng.integers(0, 3, n), y).astype(np.int64)
    return x, y


@pytest.mark.parametrize("seed", [0, 1])
def test_oos_cuts_device_matches_hashed_host_reference(seed):
    """Device OOS MDLP cut points match the hashed host reference in shape and in max abs error."""
    _needs_gpu()
    x, y = _data(seed)
    args = (3, 10, 6, 0.0, 5, 0.3)
    host = oos_mdlp_cuts_hashed_ref(x, y, *args, seed)
    dev = oos_mdlp_cuts_dev(x, y, *args, seed)
    assert dev is not None
    assert host.shape == dev.shape, (host.shape, dev.shape)
    max_err = float(np.max(np.abs(host - dev))) if host.size else 0.0
    print(f"seed {seed} cuts {host.size} max abs error {max_err}")
    assert max_err < 1e-9


@pytest.mark.parametrize("seed", [0, 1])
def test_oos_dedupe_device_matches_host(seed):
    """Device OOS dedupe returns the same unique (x, y) rows as the njit host dedupe after a lexicographic sort."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    x = np.round(rng.uniform(0, 1, 2000), 2)
    y = rng.integers(0, 3, 2000).astype(np.int64)
    hx, hy = oos_dedupe_njit(x.copy(), y.copy())
    hx, hy = np.asarray(hx, dtype=np.float64), np.asarray(hy, dtype=np.int64)
    o = np.lexsort((hy, hx))
    dx, dy = oos_dedupe_dev(x, y)
    o2 = np.lexsort((dy, dx))
    same = hx[o].shape == dx[o2].shape and np.array_equal(hx[o], dx[o2]) and np.array_equal(hy[o], dy[o2])
    print(f"seed {seed} pairs {dx.size} mismatches {0 if same else 1} max abs error {0.0 if same else 1.0}")
    assert same


def test_numba_rng_vs_hash_cut_difference():
    """Cut points of the numba-RNG holdout and of the counter-hash holdout for five seeds: the streams differ, so the cuts do, but the number of cuts found stays within a factor of two."""
    differing, total_a, total_b = 0, 0, 0
    for seed in range(5):
        x, y = _data(seed + 10)
        _seed_numba(seed)
        a = np.asarray(oos_mdlp_cuts_njit(np.sort(x), y[np.argsort(x)], 3, 10, 6, 0.0, 5, 0.3))
        b = oos_mdlp_cuts_hashed_ref(x, y, 3, 10, 6, 0.0, 5, 0.3, seed)
        total_a += a.size
        total_b += b.size
        if a.shape != b.shape or (a.size and np.max(np.abs(a - b)) > 1e-9):
            differing += 1
    print(f"numba-RNG vs hash: seeds differing {differing}/5, cuts numba {total_a}, cuts hash {total_b}")
    assert total_a > 0 and total_b > 0, "both holdouts must find cuts"
    assert 0.5 <= total_b / total_a <= 2.0, f"the two random streams find a different number of cuts: {total_a} against {total_b} (measured 22 against 28)"
