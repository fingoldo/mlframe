"""``frame_rows_at`` gathers picked rows of named columns from a pandas frame's numpy blocks with the values of the per-column stacks, in both output layouts, and declines the frames it
cannot read by blocks."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _frame_block_gather as G
from mlframe.feature_selection.filters._frame_block_gather import frame_rows_at


def _reference(X: pd.DataFrame, names: list, rows: np.ndarray, dtype) -> np.ndarray:
    """``np.column_stack`` of each column cast to ``dtype`` and picked at ``rows``."""
    return np.column_stack([np.asarray(X[c].to_numpy(), dtype=dtype)[rows] for c in names])


def _frames() -> dict:
    """The frame layouts the block gather reads: a row-major array, a column slice of a wider one, an F-ordered array, pandas' own blocks from a dict, and mixed dtypes."""
    rng = np.random.default_rng(11)
    A = rng.standard_normal((3000, 24)).astype(np.float32)
    A[::13, 4] = np.nan
    A[7, 9] = np.inf
    cols = [f"c{j}" for j in range(24)]
    mixed = pd.DataFrame({f"c{j}": A[:, j].copy() for j in range(24)})
    mixed["d64"] = rng.standard_normal(3000)
    mixed["i8"] = rng.integers(-5, 5, 3000).astype(np.int8)
    mixed["b"] = rng.random(3000) > 0.5
    return {
        "row_major": pd.DataFrame(A, columns=cols, copy=False),
        "row_slice": pd.DataFrame(A, columns=cols, copy=False).iloc[:, 3:20],
        "f_ordered": pd.DataFrame(np.asfortranarray(A), columns=cols, copy=False),
        "dict": pd.DataFrame({c: A[:, j].copy() for j, c in enumerate(cols)}),
        "mixed": mixed,
    }


@pytest.mark.parametrize("layout", ["row_major", "row_slice", "f_ordered", "dict", "mixed"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])  # Intentional float64: the criterion dtype the gate may ask for
def test_values_equal_the_per_column_stack_in_both_layouts(layout, dtype):
    """Shuffled names (several blocks, out of block order), sorted and unsorted rows, both output layouts: equal to the per-column stack, C-contiguous, of ``dtype``."""
    X = _frames()[layout]
    rng = np.random.default_rng(5)
    names = list(rng.permutation(list(X.columns)))
    for rows in (np.sort(rng.choice(len(X), 700, replace=False)), rng.integers(0, len(X), 500), np.arange(len(X))):
        want = _reference(X, names, rows, dtype)
        got = frame_rows_at(X, names, rows, dtype)
        assert got.dtype == np.dtype(dtype) and got.flags.c_contiguous
        np.testing.assert_array_equal(got, want)
        got_t = frame_rows_at(X, names, rows, dtype, transposed=True)
        assert got_t.flags.c_contiguous
        np.testing.assert_array_equal(got_t, want.T)


def test_declines_frames_it_cannot_read_by_blocks():
    """A frame with repeated names, a name absent from the frame, a categorical or object column and a non-frame give ``None`` (the caller's per-column path)."""
    X = _frames()["row_major"]
    rows = np.arange(10)
    R = X.set_axis(["a"] * 2 + [f"c{j}" for j in range(2, 24)], axis=1)
    assert frame_rows_at(R, ["c3"], rows, np.float32) is None
    assert frame_rows_at(X, ["c1", "nope"], rows, np.float32) is None
    C = X.assign(cat=pd.Categorical(np.where(np.arange(len(X)) % 2, "x", "y")), obj=np.array(["s"] * len(X), dtype=object))
    assert frame_rows_at(C, ["c1", "cat"], rows, np.float32) is None
    assert frame_rows_at(C, ["c1", "obj"], rows, np.float32) is None
    assert frame_rows_at(X.to_numpy(), [0, 1], rows, np.float32) is None
    assert frame_rows_at(X, [], rows, np.float32) is None


def test_a_row_out_of_range_raises():
    """The row check of the per-column path: an index past the end raises ``IndexError``."""
    X = _frames()["dict"]
    with pytest.raises(IndexError):
        frame_rows_at(X, ["c1"], np.array([0, len(X)]), np.float32)


def test_the_block_kernels_run_with_one_address_read_per_block(monkeypatch):
    """A row-major frame is gathered after one address read for its one block: by the contiguous row copy when the names are in frame order, by the indexed gather when shuffled;
    pandas' own blocks by the column-major kernel without any address read; no column is gathered one at a time."""
    from mlframe.feature_selection.filters import _fast_host_ops as H

    reads: list = []
    real_read = H._column_in_matrix
    monkeypatch.setattr(H, "_column_in_matrix", lambda c, _r=real_read: (reads.append(1), _r(c))[1])
    ran: list = []
    for mod, name, tag in ((H, "_gather_rows_columns_into", "rows"), (G, "_gather_row_run_into", "run"), (G, "_gather_colmajor_rows_into", "col")):
        real = getattr(mod, name)
        monkeypatch.setattr(mod, name, lambda *a, _r=real, _t=tag: (ran.append(_t), _r(*a))[1])
    frames = _frames()
    rows = np.arange(0, 3000, 3)
    X = frames["row_major"]
    for names, kernel in ((list(X.columns), "run"), (list(X.columns)[::-1], "rows")):
        reads.clear()
        ran.clear()
        np.testing.assert_array_equal(frame_rows_at(X, names, rows, np.float32), _reference(X, names, rows, np.float32))
        assert reads == [1] and ran == [kernel], (kernel, ran)
    reads.clear()
    ran.clear()
    D = frames["dict"]
    np.testing.assert_array_equal(frame_rows_at(D, list(D.columns), rows, np.float32), _reference(D, list(D.columns), rows, np.float32))
    assert ran and set(ran) == {"col"} and reads == []


def test_a_given_output_buffer_is_filled_and_returned():
    """An ``out`` of the right shape, dtype and layout is the array returned; a mismatched one is ignored for a new array."""
    X = _frames()["row_major"]
    rows = np.arange(0, 3000, 7)
    names = list(X.columns)[2:9]
    buf = np.full((len(rows), len(names)), -1.0, dtype=np.float32)
    got = frame_rows_at(X, names, rows, np.float32, out=buf)
    assert got is buf
    np.testing.assert_array_equal(buf, _reference(X, names, rows, np.float32))
    other = np.empty((len(rows), len(names) + 1), dtype=np.float32)
    got = frame_rows_at(X, names, rows, np.float32, out=other)
    assert got is not other and got.shape == (len(rows), len(names))


def _spy_gather(monkeypatch) -> list:
    """Record the results of ``frame_rows_at`` (the callers import it from its module)."""
    seen: list = []
    real = G.frame_rows_at

    def spy(*a, **k):
        """``frame_rows_at`` with its result recorded."""
        got = real(*a, **k)
        seen.append(got is not None)
        return got

    monkeypatch.setattr(G, "frame_rows_at", spy)
    return seen


def test_the_callers_read_the_blocks_with_the_per_column_results(monkeypatch):
    """The dominant-candidate screen, the candidate pre-screen and the linear-fit gate sample from the blocks (the gather ran and answered) and give what their per-column paths give."""
    from mlframe.feature_selection.filters import _fe_dominant_candidate as D
    from mlframe.feature_selection.filters import _fe_pure_form_retention as P
    from mlframe.feature_selection.filters._mrmr_fit_impl import _candidate_pool as C

    X = _frames()["mixed"]
    names = [c for c in X.columns if c != "b"]
    rng = np.random.default_rng(2)
    codes = (X["c0"].to_numpy() > 0).astype(np.int64) + (X["c5"].to_numpy() > 1).astype(np.int64)
    rows = np.sort(rng.choice(len(X), 1200, replace=False)).astype(np.int64)
    monkeypatch.setattr(D, "frame_rows_at", G.frame_rows_at)
    results = {}
    for mode in ("blocks", "per_column"):
        if mode == "per_column":
            monkeypatch.setattr(G, "frame_rows_at", lambda *a, **k: None)
            monkeypatch.setattr(D, "frame_rows_at", lambda *a, **k: None)
            seen = []
        else:
            seen = _spy_gather(monkeypatch)
            monkeypatch.setattr(D, "frame_rows_at", G.frame_rows_at)
        monkeypatch.setattr(C, "_PRESCREEN_MEMO", {})  # a fresh pre-screen memo: each mode codes its own blocks
        mis = D._column_mis(X, names, codes[rows], rows=rows)
        pre = C._prescreen(X, codes, rows, names, 8)
        gate = P._gate_sample_matrix(X, names, rows)
        results[mode] = (mis, pre, gate)
        if mode == "blocks":
            assert len(seen) >= 3 and all(seen), seen  # the screen (its module's import patched to the spy), the pre-screen and the gate each answered from the blocks
    np.testing.assert_array_equal(results["blocks"][0], results["per_column"][0])
    assert results["blocks"][1][0] == results["per_column"][1][0]
    assert results["blocks"][1][1] == results["per_column"][1][1] and results["blocks"][1][2] == results["per_column"][1][2]
    np.testing.assert_array_equal(results["blocks"][2], results["per_column"][2])
