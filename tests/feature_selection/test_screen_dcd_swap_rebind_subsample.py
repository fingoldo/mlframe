"""A DCD swap that extended the full-row matrix is published on the screen context at the screen's own (subsample) rows."""

from types import SimpleNamespace

import numpy as np

from mlframe.feature_selection.filters._screen_dcd_swap import _rebind_swapped_refs


def test_swapped_matrix_is_cut_to_the_screen_rows():
    """The appended aggregate column reaches the context only on the subsample rows; the target keeps matching."""
    rng = np.random.default_rng(0)
    full = rng.integers(0, 5, (1000, 4)).astype(np.int8)
    rows = np.sort(rng.choice(1000, 120, replace=False))
    sub = np.ascontiguousarray(full[rows])
    agg = rng.integers(0, 5, 1000).astype(np.int8)
    extended = np.column_stack([full, agg])
    ctx = SimpleNamespace(honest_eval_rows=rows)
    got, _nb, _names, copy = _rebind_swapped_refs(ctx, {"data": extended, "nbins": np.full(5, 5), "cols": list("abcde")}, sub, np.full(4, 5), list("abcd"))
    assert got.shape == (120, 5) and np.array_equal(got[:, :4], sub) and np.array_equal(got[:, 4], agg[rows])
    assert ctx.factors_data is got and copy is got


def test_matching_rows_pass_through_untouched():
    """Without a subsample the swapped matrix is adopted as is."""
    base = np.zeros((50, 3), dtype=np.int8)
    ext = np.zeros((50, 4), dtype=np.int8)
    ctx = SimpleNamespace(honest_eval_rows=None)
    got, *_ = _rebind_swapped_refs(ctx, {"data": ext}, base, np.zeros(3), list("abc"))
    assert got is ext
