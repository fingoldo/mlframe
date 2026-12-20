"""``exact_weighted_bincount``: the order-independent weighted count the device warp scan sums its fold tables with.

The double atomics of ``cupy.bincount`` round each addition in whatever order the atomics land, so the cell sums changed in their last bits from run to run and with the column
blocking; the warp scan turned those bits into moved edges and flipped held-out codes (a gain jitter near 1e-5 between two identical calls). The fixed-point sums are exact.
"""

from fractions import Fraction

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._resident_bincount import exact_weighted_bincount


def _keys(rng, groups, rows, folds=5, bins=20):
    """Keys of a blocked fold table: row r of group g goes to cell ``(g * folds + fold[r]) * bins + bin``, or to the dump slot ``groups * folds * bins`` when its bin is -1."""
    fold = rng.integers(0, folds, rows)
    b = rng.integers(-1, bins, (groups, rows))
    per = folds * bins
    return np.where(b >= 0, (np.arange(groups)[:, None] * folds + fold[None, :]) * bins + b, groups * per).astype(np.int32), per


def _exact(keys, w, n_cells):
    """The exact cell sums (rational arithmetic), rounded once to double."""
    acc = [Fraction(0)] * n_cells
    for k, v in zip(keys.ravel().tolist(), w.ravel().tolist()):
        if 0 <= k < n_cells:
            acc[k] += Fraction(v)
    return np.array([float(a) for a in acc])


def test_sums_are_the_exact_sums_rounded_once_for_every_scale():
    """Groups on very different scales (1, 1e6, 1e-9, a few 1e8 outliers among unit values): every cell equals the exact rational sum rounded to double."""
    rng = np.random.default_rng(1)
    groups, rows = 4, 3000
    keys, per = _keys(rng, groups, rows)
    x = rng.standard_normal((groups, rows)).astype(np.float32)
    x[1] *= 1e6
    x[2] *= 1e-9
    x[3, :7] = 1e8
    n_cells = groups * per
    got = exact_weighted_bincount(cp, cp.asarray(keys.ravel()), cp.asarray(x), n_cells, per, rows).get()
    np.testing.assert_array_equal(got, _exact(keys, x.astype(np.float64), n_cells))


def test_shared_weights_are_summed_exactly_per_group():
    """One ``(rows,)`` weight vector shared by all groups (the warp target) gives the exact sums of the broadcast weights."""
    rng = np.random.default_rng(2)
    groups, rows = 3, 2000
    keys, per = _keys(rng, groups, rows)
    t = rng.standard_normal(rows)
    n_cells = groups * per
    got = exact_weighted_bincount(cp, cp.asarray(keys.ravel()), cp.asarray(t), n_cells, per, rows).get()
    np.testing.assert_array_equal(got, _exact(keys, np.broadcast_to(t, (groups, rows)), n_cells))


def test_sums_do_not_depend_on_the_order_or_the_group_split():
    """Repeated calls are bit-identical, and summing each group on its own gives the bits of the whole call (the property the blocked scan relies on)."""
    rng = np.random.default_rng(3)
    groups, rows = 6, 50000
    keys, per = _keys(rng, groups, rows)
    w = cp.asarray(rng.standard_normal((groups, rows)))
    kd = cp.asarray(keys.ravel())
    n_cells = groups * per
    whole = exact_weighted_bincount(cp, kd, w, n_cells, per, rows)
    assert bool((whole == exact_weighted_bincount(cp, kd, w, n_cells, per, rows)).all())
    for g in range(groups):
        k_g = cp.asarray(np.where(keys[g] < n_cells, keys[g] - g * per, per).astype(np.int32))
        part = exact_weighted_bincount(cp, k_g, w[g], per, per, rows)
        assert bool((part == whole[g * per : (g + 1) * per]).all()), g


def test_dump_slot_and_zero_groups():
    """Keys at or past ``n_cells`` are skipped, and an all-zero group sums to zeros."""
    keys = cp.asarray(np.array([0, 1, 2, 2, 3, 3], dtype=np.int32))
    w = cp.asarray(np.array([1.5, 0.0, 0.0, 0.0, 9.0, 9.0]))
    got = exact_weighted_bincount(cp, keys, w, 3, 3, 6).get()
    np.testing.assert_array_equal(got, [1.5, 0.0, 0.0])
