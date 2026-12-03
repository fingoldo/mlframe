"""The device permutation-MI twin equals the host ``parallel_mi_prange`` loop: the same failure count and the same per-permutation statistic, for MI and SU, on two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import require_device

from mlframe.feature_selection.filters import _mi_prange_kernel_twin_gpu as twin
from mlframe.feature_selection.filters._gpu_host_permutations import host_permuted_y_batch
from mlframe.feature_selection.filters.info_theory._class_mi_kernels import compute_relevance_score


def _data(n: int, nx: int, ny: int, seed: int) -> tuple:
    """Class arrays with a weak dependence between x and y, and the marginal frequencies as probabilities."""
    rng = np.random.default_rng(seed)
    cx = rng.integers(0, nx, n).astype(np.int32)
    cy = np.where(rng.random(n) < 0.6, cx % ny, rng.integers(0, ny, n)).astype(np.int32)
    fx = np.bincount(cx, minlength=nx).astype(np.float64) / n
    fy = np.bincount(cy, minlength=ny).astype(np.float64) / n
    return cx, fx, cy, fy


@pytest.mark.parametrize("seed", [42, 1234])
@pytest.mark.parametrize("use_su", [False, True])
def test_device_matches_host_loop(seed: int, use_su: bool) -> None:
    """Device permutation MI matches the host loop: same failure count and per-permutation statistics to 1e-12, for MI and SU."""
    require_device()
    n, nx, ny, nperm = 3000, 6, 3, 200
    cx, fx, cy, fy = _data(n, nx, ny, seed)
    rows = host_permuted_y_batch(cy, np.uint64(seed), 0, nperm)
    host_stats = np.array([float(compute_relevance_score(use_su, cx, fx, rows[b], fy)) for b in range(nperm)])
    # The threshold sits inside the permutation distribution, so the failure count is non-trivial
    original = float(np.quantile(host_stats, 0.3))
    host_failed = int((host_stats >= original).sum())
    assert 0 < host_failed < nperm

    res = twin.parallel_mi_prange_dev(cx, fx, cy, fy, nperm, original, seed, use_su=use_su, return_stats=True)
    assert res is not None
    dev_failed, dev_checked, dev_stats = res
    err = float(np.max(np.abs(dev_stats - host_stats)))
    print(f"seed={seed} use_su={use_su} max abs error={err:.3e} failed device={dev_failed} host={host_failed}")
    assert dev_checked == nperm
    assert dev_failed == host_failed
    assert err < 1e-12


@pytest.mark.parametrize("seed", [7, 99])
def test_device_failure_count_on_second_shape(seed: int) -> None:
    """Device failure count and per-permutation statistics match the host on a second data shape."""
    require_device()
    n, nx, ny, nperm = 1500, 10, 4, 64
    cx, fx, cy, fy = _data(n, nx, ny, seed)
    rows = host_permuted_y_batch(cy, np.uint64(seed), 0, nperm)
    host_stats = np.array([float(compute_relevance_score(False, cx, fx, rows[b], fy)) for b in range(nperm)])
    original = float(np.quantile(host_stats, 0.3))
    assert 0 < int((host_stats >= original).sum()) < nperm
    res = twin.parallel_mi_prange_dev(cx, fx, cy, fy, nperm, original, seed, return_stats=True)
    assert res is not None
    dev_failed, _, dev_stats = res
    err = float(np.max(np.abs(dev_stats - host_stats)))
    print(f"seed={seed} shape=({n},{nx},{ny}) max abs error={err:.3e} failed device={dev_failed} host={int((host_stats >= original).sum())}")
    assert dev_failed == int((host_stats >= original).sum())
    assert err < 1e-12
