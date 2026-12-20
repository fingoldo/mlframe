"""The fit-entry non-finite masks find the finite columns of a frame matrix in one pass (``finite_frame_columns``) and mask only the others; the recorded masks equal the per-column loop's."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._fit_entry_finite_device import finite_frame_columns


def _frame(n: int = 2000, k: int = 30, seed: int = 0, copy: bool = False) -> pd.DataFrame:
    """A float32 frame from one 2-D array with NaN, +inf and -inf in three columns, plus a separate float64 column. ``copy=False`` keeps the columns strided views of the
    C-ordered array (the layout the 100000 x 10000 benchmark hands in); pandas 3 copies by default into a column-major block, where every column is contiguous."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, k)).astype(np.float32)
    A[::7, 3] = np.nan
    A[5, 11] = np.inf
    A[9, 29] = -np.inf
    X = pd.DataFrame(A, columns=[f"c{j}" for j in range(k)], copy=copy)
    X["d"] = rng.standard_normal(n)
    return X


def test_the_finite_columns_of_the_frame_matrix_are_found_in_one_pass():
    """Every finite float32 view is in the set; the columns with a non-finite cell and the float64 column (another dtype, left to the loop) are not."""
    X = _frame()
    got = finite_frame_columns(X, list(X.columns), np.float32)
    assert got == {f"c{j}" for j in range(30)} - {"c3", "c11", "c29"}


def test_a_column_major_frame_is_found_in_one_pass_too():
    """A copied frame (pandas' own column-major block) and a frame over an F-ordered array (the 100000 x 10000 benchmark's) give the same set as the row-major one."""
    want = {f"c{j}" for j in range(30)} - {"c3", "c11", "c29"}
    X = _frame(copy=True)
    assert finite_frame_columns(X, list(X.columns), np.float32) == want
    A = np.asfortranarray(_frame()[[f"c{j}" for j in range(30)]].to_numpy())
    F = pd.DataFrame(A, columns=[f"c{j}" for j in range(30)], copy=False)
    assert F["c4"].to_numpy().base is A or F["c4"].to_numpy().base.base is A  # the layout under test: columns are views of the F-ordered array
    assert finite_frame_columns(F, list(F.columns), np.float32) == want


def test_a_column_major_frame_never_reaches_the_per_column_loop_when_finite(monkeypatch):
    """The prelude on a finite column-major frame hands no column to the per-column loop."""
    from mlframe.feature_selection.filters import _edge_pool
    from mlframe.feature_selection.filters import _fit_entry_finite_device as F
    from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages._prelude import _record_fit_entry_nan_mask

    monkeypatch.setattr(F, "nonfinite_masks_device", lambda *a, **k: None)
    seen: list = []
    real = _edge_pool.map_on_edge_pool
    monkeypatch.setattr(_edge_pool, "map_on_edge_pool", lambda fn, items, **k: (seen.extend(items), real(fn, items, **k))[1])
    A = np.asfortranarray(np.random.default_rng(1).standard_normal((3000, 40)).astype(np.float32))
    X = pd.DataFrame(A, columns=[f"c{j}" for j in range(40)], copy=False)
    cols: set = set()
    masks: dict = {}
    _record_fit_entry_nan_mask(X, True, False, cols, masks)
    assert not seen and not cols and not masks


def test_the_recorded_masks_equal_the_per_column_loop(monkeypatch):
    """The prelude records the same columns and masks as the loop over every column did."""
    from mlframe.feature_selection.filters import _fit_entry_finite_device as F
    from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages._prelude import _record_fit_entry_nan_mask

    monkeypatch.setattr(F, "nonfinite_masks_device", lambda *a, **k: None)  # the host route
    X = _frame()
    X.loc[3, "d"] = np.nan
    cols: set = set()
    masks: dict = {}
    _record_fit_entry_nan_mask(X, True, False, cols, masks)
    expect = {c: ~np.isfinite(X[c].to_numpy(dtype=np.float32)) for c in X.columns}
    expect = {c: m for c, m in expect.items() if m.any()}
    assert cols == set(expect) == {"c3", "c11", "c29", "d"}
    assert bool(expect) and all(np.array_equal(masks[c], expect[c]) for c in expect)


def test_one_flag_pass_per_frame_matrix_in_every_layout(monkeypatch):
    """Outside a fit each frame matrix is read by one flag pass: pandas' own block (a frame built from a dict), a row-major and an F-ordered array. Grouping the columns by the transposed
    view object made per column read pandas' block once a column (300 passes over the matrix for 300 columns)."""
    from mlframe.feature_selection.filters import _fast_host_ops

    rng = np.random.default_rng(7)
    A = rng.standard_normal((2000, 300)).astype(np.float32)
    A[::5, 17] = np.nan
    A[3, 222] = np.inf
    want = {f"c{j}" for j in range(300)} - {"c17", "c222"}
    frames = {
        "dict": pd.DataFrame({f"c{j}": A[:, j].copy() for j in range(300)}),
        "row_major": pd.DataFrame(A, columns=[f"c{j}" for j in range(300)], copy=False),
        "f_ordered": pd.DataFrame(np.asfortranarray(A), columns=[f"c{j}" for j in range(300)], copy=False),
    }
    for name, X in frames.items():
        calls: list = []
        real = _fast_host_ops.finite_columns
        monkeypatch.setattr(_fast_host_ops, "finite_columns", lambda M, _r=real, _c=calls: (_c.append(M.shape), _r(M))[1])
        assert finite_frame_columns(X, list(X.columns), np.float32) == want, name
        assert calls == [(2000, 300)], (name, calls[:3], len(calls))
        monkeypatch.undo()


def test_a_strided_block_and_repeated_names_give_the_per_column_answer():
    """A column slice of a wider row-major matrix (a strided block the block path hands to the per-column grouping) and a frame with repeated names (read column by column) find the
    same finite columns as ``np.isfinite`` per column; a name absent from the frame is left out."""
    rng = np.random.default_rng(3)
    A = rng.standard_normal((1500, 40)).astype(np.float32)
    A[::9, 12] = np.nan
    A[4, 30] = -np.inf
    X = pd.DataFrame(A, columns=[f"c{j}" for j in range(40)], copy=False).iloc[:, 5:35]
    names = [*X.columns, "absent"]
    want = {c for c in X.columns if np.isfinite(X[c].to_numpy()).all()}
    assert "c12" not in want and "c30" not in want and len(want) == 28
    assert finite_frame_columns(X, names, np.float32) == want
    R = pd.DataFrame(A[:, :6], columns=["a", "b", "a", "c", "d", "e"], copy=False)
    assert finite_frame_columns(R, ["b", "c", "d", "e"], np.float32) == {"b", "c", "d", "e"}
