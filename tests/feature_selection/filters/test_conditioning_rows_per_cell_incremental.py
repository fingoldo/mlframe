"""The conditioning-set fold of ``_conditioning_rows_per_cell`` extends the cached encoding of a shorter set instead of folding every column again, with the same result."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from mlframe.feature_selection.filters._confirm_predictor_engineered import _conditioning_rows_per_cell


def _context(selected: list, data: np.ndarray, nbins: np.ndarray) -> SimpleNamespace:
    """A stand-in of the screen context with the fields the diagnostic reads."""
    return SimpleNamespace(factors_data=data, factors_nbins=nbins, y=[data.shape[1] - 1], selected_vars=selected, _z_merge_cache=None)


def test_incremental_fold_equals_full_fold_in_every_round():
    """One context walks the greedy rounds (the selection grows by one column each time), a fresh context folds the whole set each time: the rows per cell are equal."""
    rng = np.random.default_rng(0)
    n, p = 3000, 12
    nbins = rng.integers(2, 9, p + 1).astype(np.int64)
    data = np.stack([rng.integers(0, int(b), n) for b in nbins], axis=1).astype(np.int32)
    walking = _context([], data, nbins)
    for size in range(1, 8):
        walking.selected_vars = list(range(size))
        for cand in ((8,), (9, 10)):
            got = _conditioning_rows_per_cell(walking, cand)
            want = _conditioning_rows_per_cell(_context(list(range(size)), data, nbins), cand)
            assert got == want
    assert walking._z_merge_cache is not None and walking._z_merge_cache[0] == tuple(range(7))


def test_a_different_set_is_folded_from_scratch():
    """A selection that does not extend the cached one (a column replaced) is folded in full, not on top of the stale prefix."""
    rng = np.random.default_rng(1)
    n, p = 2000, 8
    nbins = rng.integers(2, 7, p + 1).astype(np.int64)
    data = np.stack([rng.integers(0, int(b), n) for b in nbins], axis=1).astype(np.int32)
    ctx = _context([0, 1, 2], data, nbins)
    _conditioning_rows_per_cell(ctx, (5,))
    ctx.selected_vars = [0, 3, 2, 4]
    assert _conditioning_rows_per_cell(ctx, (5,)) == _conditioning_rows_per_cell(_context([0, 3, 2, 4], data, nbins), (5,))


def test_a_growing_selection_folds_only_the_new_columns(monkeypatch):
    """The second round folds the one column the selection gained, not the whole set."""
    import mlframe.feature_selection.filters._confirm_predictor_engineered as engineered

    rng = np.random.default_rng(2)
    n, p = 2000, 8
    nbins = rng.integers(2, 7, p + 1).astype(np.int64)
    data = np.stack([rng.integers(0, int(b), n) for b in nbins], axis=1).astype(np.int32)
    widths: list = []
    real = engineered.merge_vars

    def spy(*_args, **kwargs):
        """Record how many columns each fold covers."""
        widths.append(len(kwargs["vars_indices"]))
        return real(*_args, **kwargs)

    monkeypatch.setattr(engineered, "merge_vars", spy)
    ctx = _context([0, 1, 2], data, nbins)
    _conditioning_rows_per_cell(ctx, (5,))
    ctx.selected_vars = [0, 1, 2, 4]
    _conditioning_rows_per_cell(ctx, (5,))
    assert widths[0] == 3
    assert 4 not in widths


def test_a_saturated_set_is_not_folded_further_and_gives_the_full_fold_value(monkeypatch):
    """Once the set puts every row in a class of its own, a longer set folds no column and its rows per cell equal those of a fresh full fold (1.0)."""
    import mlframe.feature_selection.filters._confirm_predictor_engineered as engineered

    rng = np.random.default_rng(3)
    n = 500
    nbins = np.array([n, 4, 5, 3, 6], dtype=np.int64)
    data = np.stack([rng.permutation(n)] + [rng.integers(0, int(b), n) for b in nbins[1:]], axis=1).astype(np.int32)
    ctx = _context([0], data, nbins)
    assert _conditioning_rows_per_cell(ctx, (2,)) == 1.0
    widths: list = []
    real = engineered.merge_vars

    def spy(*_args, **kwargs):
        """Record how many columns each fold covers."""
        widths.append(len(kwargs["vars_indices"]))
        return real(*_args, **kwargs)

    monkeypatch.setattr(engineered, "merge_vars", spy)
    for size in (2, 3):
        ctx.selected_vars = list(range(size))
        got = _conditioning_rows_per_cell(ctx, (3,))
        monkeypatch.setattr(engineered, "merge_vars", real)
        want = _conditioning_rows_per_cell(_context(list(range(size)), data, nbins), (3,))
        monkeypatch.setattr(engineered, "merge_vars", spy)
        assert got == want == 1.0
    assert widths == []


def test_threads_of_one_context_fold_a_new_set_once(monkeypatch):
    """Confirm threads that share a context and meet a new set together fold it once; the others read the folded set and get the same rows per cell."""
    import threading

    import mlframe.feature_selection.filters._confirm_predictor_engineered as engineered

    rng = np.random.default_rng(4)
    n, p = 2000, 8
    nbins = rng.integers(2, 7, p + 1).astype(np.int64)
    data = np.stack([rng.integers(0, int(b), n) for b in nbins], axis=1).astype(np.int32)
    ctx = _context([0, 1, 2], data, nbins)
    folds: list = []
    real = engineered.merge_vars
    lock = threading.Lock()
    entered: list = []
    all_arrived = threading.Event()

    class _CountingLock:
        """The context's fold lock, counting the threads that ask for it before they wait on it."""

        def __enter__(self):
            entered.append(1)
            if len(entered) == 4:
                all_arrived.set()
            return lock.__enter__()

        def __exit__(self, *exc):
            return lock.__exit__(*exc)

    def slow(*_args, **kwargs):
        """The fold, held until every other thread has asked for the lock (so they all meet the new set while it is folded)."""
        folds.append(len(kwargs["vars_indices"]))
        assert all_arrived.wait(30.0)
        return real(*_args, **kwargs)

    monkeypatch.setattr(engineered, "_fold_lock", lambda _ctx: _CountingLock())
    monkeypatch.setattr(engineered, "merge_vars", slow)
    start = threading.Barrier(4)
    out: list = []

    def confirm(cand):
        """One confirm thread: wait for the others, then ask for the rows per cell."""
        start.wait()
        out.append(_conditioning_rows_per_cell(ctx, cand))

    threads = [threading.Thread(target=confirm, args=((5,),)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    monkeypatch.setattr(engineered, "merge_vars", real)
    want = _conditioning_rows_per_cell(_context([0, 1, 2], data, nbins), (5,))
    assert len(out) == 4 and set(out) == {want}
    assert folds.count(3) == 1
