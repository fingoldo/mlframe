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

    def spy(**kwargs):
        """Record how many columns each fold covers."""
        widths.append(len(kwargs["vars_indices"]))
        return real(**kwargs)

    monkeypatch.setattr(engineered, "merge_vars", spy)
    ctx = _context([0, 1, 2], data, nbins)
    _conditioning_rows_per_cell(ctx, (5,))
    ctx.selected_vars = [0, 1, 2, 4]
    _conditioning_rows_per_cell(ctx, (5,))
    assert widths[0] == 3
    assert 4 not in widths
