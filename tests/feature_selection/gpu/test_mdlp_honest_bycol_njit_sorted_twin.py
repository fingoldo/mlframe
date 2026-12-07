"""Device twins of the sorted-value steps of the honest bycol null against their own host njit functions, on two seeds.

Each test prints the max abs error; integer outputs must match exactly.
"""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters import _mdlp_honest_bycol_njit as H
from mlframe.feature_selection.filters._mdlp_honest_bycol_njit_sorted_twin_gpu import (
    codes_at_rows_nan_dev,
    joint_from_bits_dev,
    joint_from_sorted_dev,
    occupied_rows_dev,
    supervised_edges_sorted_dev,
)

SEEDS = [0, 1]
REALS = [np.float64, np.float32]


def _sorted_matrix(rng, C, n, real):
    """A ``(C, n)`` matrix of normal draws rounded to one decimal (so ties occur), each row sorted, in dtype ``real``."""
    x = np.round(rng.normal(size=(C, n)), 1).astype(real)  # rounding makes ties
    return np.sort(x, axis=1)


def _cut_set(rng, x_row, k):
    """A sorted cut vector drawn from the column's own values (so cuts sit on ties too)."""
    if k == 0:
        return np.empty(0, dtype=np.float64)
    return np.unique(np.sort(rng.choice(x_row.astype(np.float64), size=k, replace=False)))


@pytest.mark.parametrize("real", REALS)
@pytest.mark.parametrize("seed", SEEDS)
def test_supervised_edges_device_matches_host(real, seed):
    """``supervised_edges_sorted_dev`` matches the host ``_supervised_edges_sorted`` per column with exact equality.

    The columns cover cut-free, tiny-first-bin and refinement-equal-to-cut cases.
    """
    rng = np.random.default_rng(seed)
    C, n = 9, 400
    xs = _sorted_matrix(rng, C, n, real)
    cuts, qf, qr = [], [], []
    for c in range(C):
        # columns 0,3,6 cut off a tiny low bin (large last bin: the refinement is merged in); column 1 has no cut (fallback)
        if c == 1:
            k = 0
        elif c % 3 == 0:
            k = 1
        else:
            k = int(rng.integers(1, 5))
        cu = _cut_set(rng, xs[c], k)
        if c % 3 == 0:
            cu = np.array([np.float64(xs[c][n // 50])])
        cuts.append(cu)
        qf.append(np.unique(rng.choice(xs[c].astype(np.float64), size=3)))
        refine = rng.choice(xs[c].astype(np.float64), size=4)
        if c == 3 and cu.size:
            refine = np.concatenate([refine, cu[:1]])  # a refinement value equal to a cut: the dedup path
        qr.append(np.sort(refine))
    dev = supervised_edges_sorted_dev(xs, cuts, qf, qr)
    assert dev is not None
    err = 0.0
    for c in range(C):
        host = H._supervised_edges_sorted(xs[c], cuts[c], qf[c], qr[c])
        assert host.shape == dev[c].shape, (c, host.shape, dev[c].shape)
        err = max(err, float(np.max(np.abs(host - dev[c]))) if host.size else 0.0)
    print(f"supervised_edges real={np.dtype(real).name} seed={seed} max_abs_err={err:.3e}")
    assert err == 0.0


@pytest.mark.parametrize("real", REALS)
@pytest.mark.parametrize("seed", SEEDS)
def test_joint_from_sorted_device_matches_host(real, seed):
    """``joint_from_sorted_dev`` gives the same integer joint count table as the host ``_joint_from_sorted`` for each row of the block."""
    rng = np.random.default_rng(seed)
    B, n, n_y = 6, 300, 3
    xs = _sorted_matrix(rng, B, n, real)
    ys = rng.integers(0, n_y, size=(B, n)).astype(np.int32)
    edges = [np.unique(np.sort(rng.choice(xs[b].astype(np.float64), size=int(rng.integers(0, 6))))) for b in range(B)]
    dev = joint_from_sorted_dev(xs, ys, edges, n_y)
    assert dev is not None
    err = 0
    for b in range(B):
        n_x = len(edges[b]) + 1
        host = np.zeros((n_x, n_y), dtype=np.int64)
        H._joint_from_sorted(xs[b], ys[b].astype(np.int64), edges[b], n_x, n_y, host)
        err = max(err, int(np.max(np.abs(host - dev[b]))))
        assert dev[b].shape == host.shape
    print(f"joint_from_sorted real={np.dtype(real).name} seed={seed} max_abs_err={err} (integer, exact)")
    assert err == 0


@pytest.mark.parametrize("real", REALS)
@pytest.mark.parametrize("seed", SEEDS)
def test_joint_from_bits_device_matches_host(real, seed):
    """``joint_from_bits_dev`` gives the same integer two-class joint tables, read from packed label bits, as the host ``_joint_from_bits``."""
    rng = np.random.default_rng(seed)
    B, n = 6, 300
    xs = _sorted_matrix(rng, B, n, real)
    words = (n + 63) >> 6
    labels = rng.integers(0, 2, size=(B, n)).astype(np.uint64)
    bits = np.zeros((B, words), dtype=np.uint64)
    for b in range(B):
        for p in range(n):
            bits[b, p >> 6] |= labels[b, p] << np.uint64(p & 63)
    edges = [np.unique(np.sort(rng.choice(xs[b].astype(np.float64), size=int(rng.integers(0, 6))))) for b in range(B)]
    dev = joint_from_bits_dev(xs, bits, edges, 2)
    assert dev is not None
    err = 0
    for b in range(B):
        n_x = len(edges[b]) + 1
        host = np.zeros((n_x, 2), dtype=np.int64)
        H._joint_from_bits(xs[b], bits[b], edges[b], n_x, 2, host)
        err = max(err, int(np.max(np.abs(host - dev[b]))))
    print(f"joint_from_bits real={np.dtype(real).name} seed={seed} max_abs_err={err} (integer, exact)")
    assert err == 0


@pytest.mark.parametrize("seed", SEEDS)
def test_occupied_rows_device_matches_host(seed):
    """``occupied_rows_dev`` gives the same count of non-empty rows as the host ``_occupied_rows`` for each block row, with random empty rows."""
    rng = np.random.default_rng(seed)
    B, NX, NY = 7, 9, 3
    n_x = rng.integers(1, NX + 1, size=B).astype(np.int32)
    joint = rng.integers(0, 4, size=(B, NX, NY)).astype(np.int64)
    for b in range(B):
        joint[b, : n_x[b]][rng.random(n_x[b]) < 0.4] = 0  # empty rows
    dev = occupied_rows_dev(joint, n_x)
    assert dev is not None
    err = 0
    for b in range(B):
        host = H._occupied_rows(joint[b, : n_x[b]].copy(), int(n_x[b]))
        err = max(err, abs(int(host) - int(dev[b])))
    print(f"occupied_rows seed={seed} max_abs_err={err} (integer, exact)")
    assert err == 0


@pytest.mark.parametrize("real", REALS)
@pytest.mark.parametrize("seed", SEEDS)
def test_codes_at_rows_nan_device_matches_host(real, seed):
    """``codes_at_rows_nan_dev`` gives the same integer bin codes at the sampled rows as the host ``_codes_at_rows_nan``, with NaN rows included."""
    rng = np.random.default_rng(seed)
    B, n, m = 5, 350, 120
    col = rng.normal(size=(B, n)).astype(real)
    nan_rows = rng.random((B, n)) < 0.05
    rows = rng.choice(n, size=m, replace=False).astype(np.int64)
    cuts = [np.sort(rng.normal(size=int(rng.integers(0, 6)))) for _ in range(B)]
    nb_reg = np.asarray([len(c) + 2 for c in cuts], dtype=np.int64)
    dev = codes_at_rows_nan_dev(col, nan_rows, rows, cuts, nb_reg)
    assert dev is not None
    err = 0
    for b in range(B):
        host = np.empty(m, dtype=np.int64)
        H._codes_at_rows_nan(col[b], nan_rows[b], rows, cuts[b].astype(np.float64), int(nb_reg[b]), host)
        err = max(err, int(np.max(np.abs(host - dev[b]))))
    print(f"codes_at_rows_nan real={np.dtype(real).name} seed={seed} max_abs_err={err} (integer, exact)")
    assert err == 0
