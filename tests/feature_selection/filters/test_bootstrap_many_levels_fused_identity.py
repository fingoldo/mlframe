"""The fused many-level count kernel gives exactly the count tables of the cupy chain ``_many_level_hists`` (the host walk's tie rule)."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._bootstrap_many_levels_gpu import many_level_hists_fused
from mlframe.feature_selection.filters._bootstrap_rank_mi_tied_gpu import _many_level_hists


def _case(seed: int, n: int, k: int, n_rep: int, n_bins: int, n_classes: int, levels: "list[int]"):
    """Dense ranks with the given level counts, resamples of unequal length with repeats, their padded tables and the label of every draw."""
    rng = np.random.default_rng(seed)
    rk = np.stack([rng.integers(0, lv, n).astype(np.int32) for lv in levels[:k]])
    for j, lv in enumerate(levels[:k]):
        rk[j, :lv] = np.arange(lv, dtype=np.int32)  # every level present, so the dense rank count is exact
    rep_rows = [rng.integers(0, n, n - int(rng.integers(0, n // 10))) for _ in range(n_rep)]
    lens = np.array([len(r) for r in rep_rows], dtype=np.int32)
    m_max = int(lens.max())
    idx = np.zeros((n_rep, m_max), dtype=np.int32)
    binpos = np.zeros((n_rep, m_max), dtype=np.int16)
    for b, rows in enumerate(rep_rows):
        m = len(rows)
        idx[b, :m] = rows
        base, rem = divmod(m, n_bins)
        binpos[b, :m] = np.repeat(np.arange(n_bins, dtype=np.int16), [base + (1 if t < rem else 0) for t in range(n_bins)])
    y = rng.integers(0, n_classes, n).astype(np.int32)
    return rk, np.array(levels[:k]), cp.asarray(idx), cp.asarray(binpos), cp.asarray(y)[cp.asarray(idx)], cp.asarray(lens)


@pytest.mark.parametrize("on_device", [True, False])
@pytest.mark.parametrize("n,n_bins,n_classes,levels", [(30000, 10, 2, [7000, 12000, 29000, 6500, 20000]), (5000, 32, 16, [4999, 3000, 4000]), (1000, 3, 5, [999, 7, 1])])
def test_fused_tables_equal_the_cupy_chain(on_device, n, n_bins, n_classes, levels):
    """Every (column, resample, bin, class) count matches, for device and host ranks, a subset of the rank rows, and unequal resample lengths."""
    rk, n_levels, idx, binpos, y_draws, lens = _case(3, n, len(levels), 7, n_bins, n_classes, levels)
    local = np.arange(len(levels))[::-1].copy() if len(levels) > 1 else np.arange(1)
    src = cp.asarray(rk) if on_device else rk
    want = _many_level_hists(cp, src, local, on_device, n_levels[local], idx, binpos, y_draws, lens, n_bins, n_classes)
    got = many_level_hists_fused(cp, src, local, on_device, n_levels[local], idx, binpos, y_draws, lens, n_bins, n_classes)
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_array_equal(got, want)
