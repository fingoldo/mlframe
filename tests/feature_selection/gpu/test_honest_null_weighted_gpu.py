"""The device weighted-cell root scan gives the host kernel's verdicts on columns with tied values.

``weighted_root_accepts`` decided every column with a tied value on the host, one serial pass over the rows per (permutation, column); on a 100000-row float32 frame
every column has ties, and the screen's FDR floor ran for more than 16 minutes there. The device twin must return the same verdicts: binary and multi-class labels,
long and short tie runs, several size floors, with and without the analytic test.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._honest_null_weighted_gpu import weighted_root_accepts_device, weighted_root_scan_device
from mlframe.feature_selection.filters._numba_utils_mdlp_weighted import _class_totals, weighted_root_accepts


def _device_ok() -> bool:
    """Whether a CUDA device is visible."""
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _device_ok(), reason="no CUDA device")


def _columns(rng, n: int, k: int) -> "tuple[np.ndarray, np.ndarray]":
    """``(order, tie)`` of ``k`` columns with ties: few distinct values (long runs), rounded normals (short runs) and float32 normals (a handful of ties)."""
    cols = []
    for j in range(k):
        kind = j % 3
        if kind == 0:
            cols.append(rng.integers(0, 7, n).astype(np.float64))
        elif kind == 1:
            cols.append(np.round(rng.standard_normal(n), 2))
        else:
            cols.append(rng.standard_normal(n).astype(np.float32).astype(np.float64))
    order = np.empty((k, n), dtype=np.int32)
    tie = np.zeros((k, n), dtype=np.uint8)
    for j, x in enumerate(cols):
        o = np.argsort(x, kind="stable")
        order[j] = o
        tie[j, : n - 1] = (x[o][:-1] == x[o][1:]).astype(np.uint8)
    return order, tie


def _labels(rng, n: int, n_perm: int, n_classes: int, order: np.ndarray) -> np.ndarray:
    """Permutations of one label vector that follows the first column a little, so some columns are accepted."""
    base = (rng.random(n) < 0.3).astype(np.int64) if n_classes == 2 else rng.integers(0, n_classes, n)
    signal = np.zeros(n, dtype=np.int64)
    signal[order[0][: n // 3]] = 1
    y = np.where(rng.random(n) < 0.5, signal % n_classes, base)
    perms = [y] + [rng.permutation(y) for _ in range(n_perm - 1)]
    return np.ascontiguousarray(np.stack(perms).astype(np.int8))


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("min_split", [1, 25])
@pytest.mark.parametrize("analytic", [True, False])
def test_device_verdicts_equal_the_host(n_classes, min_split, analytic):
    """Same ``(permutations, columns)`` verdicts as ``weighted_root_accepts`` over a subset of the columns."""
    rng = np.random.default_rng(10 * n_classes + min_split)
    n, k, n_perm = 3000, 9, 40
    order, tie = _columns(rng, n, k)
    y_perm = _labels(rng, n, n_perm, n_classes, order)
    slots = np.array([0, 2, 3, 5, 7, 8], dtype=np.int64)
    analytic_min_n, analytic_min_cell = (0, 0.0) if analytic else (10**9, 0.0)
    want = weighted_root_accepts(order, tie, y_perm, slots, n_classes, min_split, 0.05, analytic_min_n, analytic_min_cell)
    got = weighted_root_accepts_device(order, tie, y_perm, slots, n_classes, min_split, 0.05, analytic_min_n, analytic_min_cell)
    assert got is not None and got.shape == want.shape
    np.testing.assert_array_equal(got, want)
    if analytic:  # without the analytic test every column with a candidate is True (the caller runs the full search): one value by design
        assert want.any() and not want.all(), "the verdicts are all one value; the comparison lost its subject"


def test_device_gain_and_candidates_equal_a_direct_cell_search():
    """The best gain and candidate count of each (permutation, column) equal a plain Python weighted-cell search."""
    rng = np.random.default_rng(3)
    n, k, n_perm, min_split = 600, 4, 6, 5
    order, tie = _columns(rng, n, k)
    y_perm = _labels(rng, n, n_perm, 3, order)
    total = np.bincount(y_perm[0].astype(np.int64), minlength=3)
    _, n_total, s_full = _class_totals(total)
    h_full = np.log(n_total) - s_full / n_total
    gain, ncand = weighted_root_scan_device(cp, order, tie, y_perm, np.arange(k, dtype=np.int64), total, min_split, float(h_full))

    def xlx(v):
        """``v ln v`` with ``0 ln 0 = 0``."""
        return v * np.log(v) if v > 0 else 0.0

    for b in range(n_perm):
        for t in range(k):
            cells, cur = [], np.zeros(3, dtype=np.int64)
            for i in range(n):
                cur[y_perm[b, order[t, i]]] += 1
                if i == n - 1 or tie[t, i] == 0:
                    cells.append(cur)
                    cur = np.zeros(3, dtype=np.int64)
            left = np.zeros(3)
            best, cand = -1e300, 0
            for c in range(1, len(cells)):
                left += cells[c - 1]
                nl, nr = left.sum(), n_total - left.sum()
                hi_prev = np.flatnonzero(cells[c - 1]).max()
                lo = np.flatnonzero(cells[c]).min()
                if nl >= min_split and nr >= min_split and hi_prev != lo:
                    cand += 1
                    sl = sum(xlx(v) for v in left)
                    sr = sum(xlx(float(total[q]) - left[q]) for q in range(3))
                    g = h_full - (nl * (np.log(nl) - sl / nl) + nr * (np.log(nr) - sr / nr)) / n_total
                    best = max(best, g)
            assert ncand[b, t] == cand
            assert gain[b, t] == pytest.approx(best, rel=1e-12, abs=1e-15)


def test_a_constant_target_accepts_nothing_without_a_launch():
    """One class present: every verdict is False, as on the host."""
    rng = np.random.default_rng(1)
    order, tie = _columns(rng, 200, 3)
    y_perm = np.zeros((5, 200), dtype=np.int8)
    got = weighted_root_accepts_device(order, tie, y_perm, np.arange(3, dtype=np.int64), 2, 1, 0.05, 0, 0.0)
    assert got is not None and not got.any() and got.shape == (5, 3)


def test_the_tied_verdict_stage_runs_on_the_device_and_matches_the_host(monkeypatch):
    """``_weighted_tied_verdicts`` over its device threshold takes the device scan and writes the host kernel's verdicts into the tied columns only."""
    from mlframe.feature_selection.filters import _honest_null_accept as A
    from mlframe.feature_selection.filters import _honest_null_weighted_gpu as W

    rng = np.random.default_rng(12)
    n, k, n_perm = 2000, 6, 30
    order, tie = _columns(rng, n, k)
    tie[4] = 0  # a column without ties: its device verdict is kept
    y_perm = _labels(rng, n, n_perm, 2, order)
    seen = []
    real = W.weighted_root_accepts_device

    def spy(*args):
        """Record the columns handed to the device scan."""
        seen.append(args[3].copy())
        return real(*args)

    monkeypatch.setattr(W, "DEVICE_MIN_STEPS", 0)
    monkeypatch.setattr(W, "weighted_root_accepts_device", spy)
    sentinel = np.full((n_perm, k), True)
    got = sentinel.copy()
    A._weighted_tied_verdicts(got, order, tie, y_perm, 2, 10, 0.05, 0, 0.0)
    tied = np.flatnonzero(tie.any(axis=1))
    assert 4 not in tied and tied.size >= 2
    assert len(seen) == 1 and np.array_equal(seen[0], tied)
    want = weighted_root_accepts(order, tie, y_perm, tied, 2, 10, 0.05, 0, 0.0)
    np.testing.assert_array_equal(got[:, tied], want)
    untied = np.setdiff1d(np.arange(k), tied)
    assert got[:, untied].all()  # the device verdicts of the columns without ties are left as they were
