"""The radix-select order statistics of the device quantile edges (``_quantile_select_gpu``) against the sort path they replace.

The edges are numpy's linear quantiles of the sorted column, so the values at the wanted ranks must be the sorted column's bit for bit; the distinct count must be exact up to the low-card cap
(every plain / host decision is the sort path's); and the fused codes of the plain columns follow from the same edges.
"""

import numpy as np
import pytest

from tests.conftest import _need_cuda

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]


def _frame(n: int, seed: int = 0) -> np.ndarray:
    """float32 columns of assorted shapes: continuous, integer-valued, point masses, signed zeros, heavy tails, and value sets that share a 16-bit key prefix around the low-card cap."""
    rng = np.random.default_rng(seed)
    cols = [
        rng.standard_normal(n),
        rng.random(n),
        rng.integers(1000, 2000, n).astype(float),
        np.where(rng.random(n) < 0.3, 0.0, rng.standard_normal(n)),
        rng.integers(0, 10, n).astype(float),
        -np.abs(rng.standard_normal(n)),
        np.where(rng.random(n) < 0.5, -0.0, 0.0) + rng.integers(0, 3, n),
        rng.standard_cauchy(n),
        1.0 + rng.integers(0, 50, n) * 1e-6,
        np.exp(rng.standard_normal(n) * 5),
        1.0 + rng.integers(0, 5000, n) * 1e-7,
        1.0 + rng.integers(0, 33, n) * 1e-6,
        1.0 + rng.integers(0, 32, n) * 1e-6,
        np.full(n, 3.5),
    ]
    while len(cols) < 40:
        cols.append(rng.standard_normal(n) * rng.random() * 100 + rng.random())
    return np.ascontiguousarray(np.stack(cols, axis=1).astype(np.float32))


def _run(monkeypatch, arr: np.ndarray, n_bins: int, select: str, fused: bool):
    """``quantile_order_stats_device`` with the select on or off; with ``fused`` the codes dict too."""
    from mlframe.feature_selection.filters.discretization._partition_edges_gpu import quantile_order_stats_device

    monkeypatch.setenv("MLFRAME_QUANTILE_SELECT", select)
    box = {"codes": np.zeros(arr.shape, dtype=np.int8), "done": np.zeros(arr.shape[1], dtype=bool)} if fused else None
    got = quantile_order_stats_device(arr, n_bins, box, 32)
    assert got is not None
    return got[0], got[1], box


@pytest.mark.parametrize("n,n_bins", [(20000, 18), (30001, 48), (777, 10), (4096, 2)])
def test_select_matches_sort_path(monkeypatch, n, n_bins):
    """Same edges bit for bit, the same plain columns, distinct exact up to the cap and a lower bound above it, the same fused codes."""
    arr = _frame(n)
    full_s, dist_s, box_s = _run(monkeypatch, arr, n_bins, "0", True)
    full_q, dist_q, box_q = _run(monkeypatch, arr, n_bins, "1", True)
    assert np.array_equal(full_q, full_s)
    low = dist_s <= 32
    assert np.array_equal(dist_q[low], dist_s[low])
    assert (dist_q[~low] > 32).all() and (dist_q <= dist_s).all()
    plain_s = (dist_s > 32) & (np.diff(full_s, axis=1) > 0).all(axis=1)
    plain_q = (dist_q > 32) & (np.diff(full_q, axis=1) > 0).all(axis=1)
    assert np.array_equal(plain_q, plain_s)
    assert np.array_equal(box_q["done"], box_s["done"])
    assert np.array_equal(box_q["codes"][:, box_q["done"]], box_s["codes"][:, box_s["done"]])


def test_select_runs_and_sort_does_not(monkeypatch):
    """With the select on, its kernel answers every block and the sort is never called; off, the sort runs."""
    import mlframe.feature_selection.filters._device_sort_safe as DS
    import mlframe.feature_selection.filters.discretization._quantile_select_gpu as QS

    calls = {"select": 0, "sort": 0}
    real_select, real_sort = QS.order_stats_select, DS.device_sort

    def select_spy(*a, **k):
        """Count select calls."""
        calls["select"] += 1
        return real_select(*a, **k)

    def sort_spy(*a, **k):
        """Count sort calls."""
        calls["sort"] += 1
        return real_sort(*a, **k)

    monkeypatch.setattr(QS, "order_stats_select", select_spy)
    monkeypatch.setattr(DS, "device_sort", sort_spy)
    arr = _frame(5000, seed=1)
    _run(monkeypatch, arr, 18, "1", False)
    assert calls["select"] >= 1 and calls["sort"] == 0
    _run(monkeypatch, arr, 18, "0", False)
    assert calls["sort"] >= 1


def test_select_declines_what_one_launch_cannot_answer():
    """More wanted ranks than a launch holds, or a low-card cap the hash set cannot count to, are left to the sort path."""
    from mlframe.feature_selection.filters.discretization._quantile_select_gpu import MAX_LOW_CARD_CAP, MAX_RANKS, select_applies

    assert select_applies(100000, 38, 32)
    assert not select_applies(100000, MAX_RANKS + 1, 32)
    assert not select_applies(100000, 38, MAX_LOW_CARD_CAP + 1)
    assert not select_applies(0, 38, 32)
