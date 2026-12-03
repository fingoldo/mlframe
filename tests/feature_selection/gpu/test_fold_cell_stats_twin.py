"""Parity of the GPU twin ``_fold_cell_stats_twin_gpu.fold_cell_sum_cnt_dev`` against the host ``fold_cell_sum_cnt``."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fold_cell_stats import fold_cell_sum_cnt
from mlframe.feature_selection.filters._fold_cell_stats_twin_gpu import _cuda_available, fold_cell_sum_cnt_dev

pytestmark = pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")


@pytest.mark.parametrize("real,tol", [("double", 1e-9), ("float", 1e-4)])
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("use_valid", [False, True])
def test_device_matches_host(seed, use_valid, real, tol):
    """Device fold-cell sums and counts match the host ``fold_cell_sum_cnt`` in both precisions, with and without a validity mask."""
    rng = np.random.default_rng(seed)
    n, n_cells = 20000, 37
    codes = rng.integers(0, n_cells, n).astype(np.int64)
    y = rng.standard_normal(n)
    fold = rng.integers(0, 5, n).astype(np.int64)
    valid = rng.random(n) > 0.3 if use_valid else None
    host_s, host_c = fold_cell_sum_cnt(codes, y, fold, 2, n_cells, valid)
    out = fold_cell_sum_cnt_dev(codes, y, fold, 2, n_cells, valid, real=real)
    assert out is not None
    dev_s, dev_c = (np.asarray(a.get()) for a in out)
    assert np.array_equal(dev_c, host_c)
    max_abs = float(np.max(np.abs(dev_s.astype(np.float64) - host_s)))
    print(f"fold real={real} seed={seed} valid={use_valid} max_abs={max_abs:.3e}")
    assert max_abs < tol, max_abs


def test_skip_all_rows_gives_zeros():
    """All rows sit in fold 0 and ``skip_fold=0`` excludes that fold, so no row contributes and the device returns all-zero sums and counts."""
    codes = np.zeros(100, dtype=np.int64)
    y = np.ones(100)
    fold = np.zeros(100, dtype=np.int64)
    s, c = (np.asarray(a.get()) for a in fold_cell_sum_cnt_dev(codes, y, fold, 0, 3))
    assert not s.any() and not c.any()
