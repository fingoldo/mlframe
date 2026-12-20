"""The host kernels of the device honest null that read the row-major raw matrix a tile of rows or a column group at a time give the outputs of their column-at-a-time versions.

``_fallback_codes_tiled`` replaces ``_fallback_codes`` (one strided walk per column over the raw values and twice over the NaN mask); ``_redo_accepted_by_column`` replaces ``_redo_accepted``
(the column and its sorted values gathered once per column instead of once per accepted pair, the cut search on a table of logs).
"""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._analytic_mi_null import _min_expected_cell, analytic_null_min_n
from mlframe.feature_selection.filters._honest_null_device import _fallback_codes, _fallback_codes_tiled, _pair_groups, _redo_accepted, _redo_accepted_by_column
from mlframe.feature_selection.filters._mdlp_honest_bycol_njit import permuted_labels
from mlframe.feature_selection.filters._mdlp_weighted_groups import log_table


def _pool(n: int, seed: int, with_nan: bool, dtype=np.float32):
    """Continuous columns (one tied, one informative), fixed-code columns, a NaN mask, the fallback cuts and a row subsample."""
    rng = np.random.default_rng(seed)
    k_cont, k_fixed = 7, 3
    raw = rng.normal(size=(n, k_cont)).astype(dtype)
    raw[:, 0] = np.round(raw[:, 0] * 3)
    y = rng.integers(0, 2, n).astype(np.int64)
    raw[:, 1] += (0.6 * (y == 1)).astype(dtype)
    k = k_cont + k_fixed
    fixed = rng.integers(0, 5, (n, k_fixed)).astype(np.int8)
    is_cont = np.array([True] * k_cont + [False] * k_fixed)
    slot = np.array(list(range(k_cont)) + list(range(k_fixed)), dtype=np.int64)
    qf = np.zeros((k, 4))
    qf_len = np.full(k, 3, dtype=np.int64)
    qf[:k_cont, :3] = np.quantile(raw, [0.25, 0.5, 0.75], axis=0).T
    qf_len[2] = 1  # a column with a shorter fallback
    nan_cont = np.zeros((n, k_cont), dtype=np.bool_)
    if with_nan:
        nan_cont[rng.random(n) < 0.03, 3] = True
        nan_cont[rng.random(n) < 0.001, 5] = True
    ev = np.sort(rng.choice(n, n * 3 // 5, replace=False)).astype(np.int64)
    return raw, y, is_cont, fixed, np.full(k, 5, dtype=np.int64), slot, qf, qf_len, ev, nan_cont


@pytest.mark.parametrize("with_nan", [False, True])
@pytest.mark.parametrize("n", [1000, 20011])
def test_tiled_fallback_codes_equal_the_column_walk(n, with_nan):
    """Same codes, bin counts and occupied-bin counts, NaN rows and fixed columns included, at a row count that does not fill the last tile."""
    raw, _y, is_cont, fixed, fixed_nb, slot, qf, qf_len, ev, nan_cont = _pool(n, 3, with_nan)
    args = (raw, is_cont, fixed, fixed_nb, slot, qf, qf_len, ev, nan_cont)
    for want, got in zip(_fallback_codes(*args), _fallback_codes_tiled(*args)):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("with_nan", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_grouped_redo_equals_the_pair_kernel(with_nan, dtype):
    """Plain and corrected MI of every listed pair equal the per-pair kernel's; a column listed under many permutations is split across groups."""
    n, n_perm = 16000, 40
    raw, y, is_cont, _fixed, _fixed_nb, slot, qf, qf_len, ev, nan_cont = _pool(n, 7, with_nan, dtype)
    rng = np.random.default_rng(11)
    y_raw_perm, y_codes_perm = permuted_labels(y, y, (rng.permutation(n) for _ in range(n_perm)), n_perm)
    kc = int(is_cont.sum())
    order = np.argsort(raw, axis=0, kind="stable").T.astype(np.int32).copy()
    tie_free = np.array([np.unique(raw[:, s]).size == n for s in range(kc)], dtype=np.bool_)
    pairs = [(b, j) for b in range(n_perm) for j in range(kc) if rng.random() < 0.15]
    pairs += [(b, 1) for b in range(n_perm) if (b, 1) not in pairs]  # one column under every permutation
    items_b = np.array([p[0] for p in pairs], dtype=np.int64)
    items_j = np.array([p[1] for p in pairs], dtype=np.int64)
    k = is_cont.shape[0]
    common = (2, 20, 8, 0.05, 100, 0, int(analytic_null_min_n()), float(_min_expected_cell()), qf, qf_len, qf.copy(), qf_len.copy(), ev)
    want_p = np.zeros((n_perm, k))
    want_c = np.zeros((n_perm, k))
    _redo_accepted(raw, order, tie_free, y_raw_perm, y_codes_perm, items_b, items_j, slot, *common, want_p, want_c, nan_cont)
    group_j, group_ptr, group_b = _pair_groups(items_b, items_j)
    assert np.sum(group_j == 1) > 1, "the busy column should be split into several groups"
    got_p = np.zeros((n_perm, k))
    got_c = np.zeros((n_perm, k))
    _redo_accepted_by_column(raw, order, y_raw_perm, y_codes_perm, group_j, group_ptr, group_b, slot, *common, got_p, got_c, nan_cont, log_table(n))
    np.testing.assert_array_equal(got_p, want_p)
    np.testing.assert_array_equal(got_c, want_c)
    assert np.count_nonzero(want_p) > len(pairs) // 2


def test_pair_groups_cover_every_pair_once():
    """Every (permutation, column) pair is in exactly one group, under its own column."""
    rng = np.random.default_rng(2)
    items_b = rng.integers(0, 50, 400)
    items_j = rng.integers(0, 6, 400)
    group_j, group_ptr, group_b = _pair_groups(items_b, items_j)
    seen = sorted((int(group_b[t]), int(group_j[g])) for g in range(group_j.size) for t in range(group_ptr[g], group_ptr[g + 1]))
    assert seen == sorted(zip(items_b.tolist(), items_j.tolist()))
    assert group_ptr[0] == 0 and group_ptr[-1] == 400 and np.all(np.diff(group_ptr) > 0)
