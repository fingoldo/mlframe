"""The batched device pair states of the binned-agg linear-usability check equal the host form, pair by pair: the same per-fold tables, cell sums, observed gains
and kept candidates, in task order, across chunks, with host pairs and device faults falling back to the host form."""

import numpy as np
import polars as pl
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _binned_agg_linear_usability as B
from mlframe.feature_selection.filters import _binned_agg_linear_usability_batch_gpu as BG
from mlframe.feature_selection.filters._cuda_probe import cuda_ok

pytestmark = pytest.mark.skipif(not cuda_ok(cp), reason="no usable CUDA device")


def _case(n=6000, seed=0, n_classes=2, n_pairs=3):
    """Pairs of (group, agg) columns whose cell spread predicts ``y`` for the first group, with the spread, a random per-cell column and a constant as each pair's
    candidates; with ``n_classes > 2`` the class 1 is absent, so the class indicators of the whole target include a zero column."""
    r = np.random.default_rng(seed)
    groups = [r.integers(0, 12 + 3 * i, n) for i in range(n_pairs)]
    sig = (groups[0] % 4).astype(float)
    y = np.clip((sig + r.normal(0, 0.5, n)).astype(np.int64), 0, n_classes - 1)
    if n_classes > 2:
        y[y == 1] = 2
    cols, tasks = {}, []
    for i, g in enumerate(groups):
        a = r.normal(0.0, 1.0 + (g % 4), n)
        a[r.random(n) < 0.02] = np.nan
        cols[f"g{i}"], cols[f"a{i}"] = g, a
        spread = np.array([np.nanstd(a[g == c]) for c in range(int(g.max()) + 1)])[g]
        cands = {f"s{i}": spread, f"noise{i}": r.normal(size=int(g.max()) + 1)[g], f"c{i}": np.ones(n)}
        tasks.append((list(cands), [f"g{i}", f"a{i}"], cands, g, f"g{i}|a{i}"))
    return pl.DataFrame(cols), y, tasks


def _on_device(tasks):
    """The tasks with their candidates moved to the device."""
    return [(t[0], t[1], {k: cp.asarray(v) for k, v in t[2].items()}, t[3], t[4]) for t in tasks]


def _assert_matches_host(X, y, host_task, dev):
    """The batched device state and gains of one pair equal the host pass over its rows, and keep the same candidates."""
    host = B._pair_state(X, host_task[1], y, host_task[3], host_task[4])
    assert dev is not None and dev["state"] is not None
    for key in ("gram", "rhs", "yy", "sst", "sse_base", "a_inv_b"):
        np.testing.assert_allclose(dev["state"]["prep"][key], host["prep"][key], rtol=1e-9, atol=1e-7)
    for key in ("count", "base", "Y"):
        np.testing.assert_allclose(dev["state"]["sums"][key], host["sums"][key], rtol=1e-9, atol=1e-7)
    order, cells_s, rows = host["prep"]["order"], host["cells_s"], host["rows"]
    counts = np.maximum(np.bincount(cells_s, minlength=host["n_cells"]), 1)
    assert dev["names"] == [nm for nm in host_task[0] if not nm.startswith("c")]  # the constant candidate is dropped, as on the host
    for i, name in enumerate(dev["names"]):
        cand_s = B._standardised(host_task[2][name].astype(B._crit_np_dtype())[rows])[order]
        np.testing.assert_allclose(dev["per_fold"][i], B._gain(host["prep"], cand_s), rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(dev["means"][i], np.bincount(cells_s, weights=cand_s, minlength=host["n_cells"]) / counts, rtol=1e-9, atol=1e-9)
    level = 0.01
    assert B.keeps_from_observed(dev, level, host_task[4]) == B.linear_usability_keeps(X, host_task[1], host_task[2], y, host_task[3], level, host_task[4])


@pytest.mark.parametrize("n_classes", [2, 4])
def test_batch_matches_host_per_pair(n_classes):
    """Every pair of one batch has the host form's tables, gains and keeps, also with a class absent from the target."""
    X, y, tasks = _case(n_classes=n_classes)
    res = list(BG.observed_gains_batches(X, iter(_on_device(tasks)), y))
    assert [t[4] for t, _ in res] == [t[4] for t in tasks]
    for (_, dev), host_task in zip(res, tasks):
        _assert_matches_host(X, y, host_task, dev)
    assert "s0" in B.keeps_from_observed(res[0][1], 0.01, tasks[0][4])


def test_batch_matches_host_with_row_subsample(monkeypatch):
    """With more rows than ``_MAX_ROWS`` each pair draws its own row subsample, as the host form does."""
    monkeypatch.setattr(B, "_MAX_ROWS", 2500)
    monkeypatch.setattr(BG, "_MAX_ROWS", 2500)
    X, y, tasks = _case(n=6000, n_classes=3)
    for (_, dev), host_task in zip(BG.observed_gains_batches(X, iter(_on_device(tasks)), y), tasks):
        assert dev["state"]["rows"].size == 2500
        _assert_matches_host(X, y, host_task, dev)


def test_chunks_give_the_same_results(monkeypatch):
    """A chunk budget below one pair puts every pair in its own chunk: the results are those of one chunk."""
    X, y, tasks = _case(seed=2)
    dev_tasks = _on_device(tasks)
    one = list(BG.observed_gains_batches(X, iter(dev_tasks), y))
    calls = []
    real = BG._chunk_tables
    monkeypatch.setattr(BG, "_chunk_tables", lambda *a, **k: calls.append(len(a[3])) or real(*a, **k))
    monkeypatch.setattr(BG, "_CHUNK_BYTES", 1)
    many = list(BG.observed_gains_batches(X, iter(dev_tasks), y))
    assert calls == [1, 1, 1]
    for (_, d1), (_, d2) in zip(one, many):
        assert d1["names"] == d2["names"]
        np.testing.assert_allclose(d1["per_fold"], d2["per_fold"], rtol=1e-12, atol=1e-14)


def test_host_pairs_unfit_pairs_and_device_faults(monkeypatch):
    """A pair with host candidates yields ``None`` (host form) in its place, a pair of two cells yields ``{"state": None}``, and a device fault turns its chunk
    to the host form."""
    X, y, tasks = _case(seed=3)
    dev_tasks = _on_device(tasks)
    two_cells = (dev_tasks[2][0], dev_tasks[2][1], dev_tasks[2][2], dev_tasks[2][3] % 2, "two")
    mixed = [dev_tasks[0], tasks[1], two_cells]
    res = list(BG.observed_gains_batches(X, iter(mixed), y))
    assert [t[4] for t, _ in res] == [t[4] for t in mixed]
    assert res[0][1]["state"] is not None and res[1][1] is None and res[2][1] == {"state": None}

    def boom(*a, **k):
        """A device fault."""
        raise RuntimeError("device fault")

    monkeypatch.setattr(BG, "_chunk_tables", boom)
    assert [d for _, d in BG.observed_gains_batches(X, iter(dev_tasks), y)] == [None, None, None]


def test_a_chunk_that_runs_out_of_memory_runs_as_halves_with_the_same_results(monkeypatch):
    """A chunk whose tables run out of device memory is split in halves down to single pairs instead of turning to the host form, and its results are those of one chunk."""
    X, y, tasks = _case(seed=4)
    dev_tasks = _on_device(tasks)
    one = list(BG.observed_gains_batches(X, iter(dev_tasks), y))
    calls = []
    real = BG._chunk_tables

    def tight(*a, **k):
        """Run out of memory on any set of more than one pair, as a full stage slot pool does."""
        calls.append(len(a[3]))
        if len(a[3]) > 1:
            raise cp.cuda.memory.OutOfMemoryError(1 << 30, 0, 0)
        return real(*a, **k)

    monkeypatch.setattr(BG, "_chunk_tables", tight)
    halves = list(BG.observed_gains_batches(X, iter(dev_tasks), y))
    assert calls == [3, 1, 2, 1, 1]
    for (_, d1), (_, d2) in zip(one, halves):
        assert d2 is not None and d1["names"] == d2["names"]
        np.testing.assert_allclose(d1["per_fold"], d2["per_fold"], rtol=1e-12, atol=1e-14)


def test_the_chunk_budget_is_the_room_of_the_calling_thread(monkeypatch):
    """With room for less than one pair (a small stage slot) every pair gets its own chunk, as with a fixed budget below one pair."""
    from mlframe.feature_selection.filters import _device_budget

    X, y, tasks = _case(seed=5)
    calls = []
    real = BG._chunk_tables
    monkeypatch.setattr(BG, "_chunk_tables", lambda *a, **k: calls.append(len(a[3])) or real(*a, **k))
    monkeypatch.setattr(_device_budget, "room_bytes", lambda cp_: 6 << 20)
    list(BG.observed_gains_batches(X, iter(_on_device(tasks)), y))
    assert calls == [1, 1, 1]
