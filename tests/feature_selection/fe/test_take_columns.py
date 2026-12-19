"""``take_columns`` equals the contiguous fancy index for every index kind."""
import numpy as np
import pytest

from mlframe.feature_selection.filters._fast_host_ops import take_columns


def test_take_columns_equals_fancy_index() -> None:
    """Integer arrays and lists, masks and slices on C and Fortran inputs give the bytes of ``arr[:, idx]``."""
    rng = np.random.default_rng(3)
    base = rng.normal(size=(200, 9)).astype(np.float32)
    for arr in (base, np.asfortranarray(base)):
        for idx in (np.array([4, 0, 8]), [1, 1, 2], np.arange(9) > 3, slice(1, 6), np.array([], dtype=np.int64)):
            got = take_columns(arr, idx)
            want = np.ascontiguousarray(arr[:, idx])
            assert got.shape == want.shape and np.array_equal(got, want)


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_parallel_gather_equals_numpy_for_large_blocks(order, dtype):
    """Above the size where the parallel gather runs, the bytes equal ``np.ascontiguousarray(a[:, idx])`` for both memory orders, repeated and negative indices included."""
    from mlframe.feature_selection.filters._fast_host_ops import take_columns

    rng = np.random.default_rng(4)
    a = np.asarray(rng.integers(-1000, 1000, (5000, 300)), dtype=dtype, order=order)
    idx = np.concatenate([rng.choice(300, 250, replace=False), [-1, -300, 7, 7]]).astype(np.int64)
    got = take_columns(a, idx)
    want = np.ascontiguousarray(a[:, idx])
    assert got.flags.c_contiguous and got.dtype == a.dtype and np.array_equal(got, want)


def test_parallel_gather_out_of_range_index_raises_like_numpy():
    """An index outside the columns still raises ``IndexError`` on the large-block path."""
    from mlframe.feature_selection.filters._fast_host_ops import take_columns

    a = np.zeros((5000, 300), dtype=np.float32)
    with pytest.raises(IndexError):
        take_columns(a, np.arange(250, 350))


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint16])
def test_narrow_integer_codes_take_the_parallel_gather(monkeypatch, order, dtype):
    """Code matrices of one and two byte integers (the binned codes are int8) go through the parallel gather, not ``np.take``, with the bytes of the fancy index."""
    from mlframe.feature_selection.filters import _fast_host_ops as F

    ran: list = []
    for name in ("_gather_columns_rowmajor", "_gather_columns_colmajor"):
        real = getattr(F, name)
        monkeypatch.setattr(F, name, lambda a, i, o, _r=real, _n=name: (ran.append(_n), _r(a, i, o))[1])
    rng = np.random.default_rng(6)
    a = np.asarray(rng.integers(0, 100, (5000, 300)), dtype=dtype, order=order)
    idx = rng.choice(300, 250, replace=False).astype(np.int64)
    got = F.take_columns(a, idx)
    assert ran, "the parallel gather did not run"
    assert got.flags.c_contiguous and got.dtype == a.dtype and np.array_equal(got, np.ascontiguousarray(a[:, idx]))


def test_half_precision_keeps_the_numpy_path():
    """float16 has no host numba type: it is gathered by numpy, with the same bytes."""
    a = np.random.default_rng(7).normal(size=(5000, 300)).astype(np.float16)
    idx = np.arange(0, 300, 2)
    assert np.array_equal(take_columns(a, idx), np.ascontiguousarray(a[:, idx]))


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.float32, np.int8, np.int64])
def test_rows_are_gathered_with_the_columns(order, dtype):
    """``rows``: the bytes of ``np.ascontiguousarray(a[rows][:, idx])`` for both memory orders, sorted, unsorted, repeated and negative rows included, through the parallel gather."""
    rng = np.random.default_rng(6)
    a = np.asarray(rng.integers(-100, 100, (4000, 120)), dtype=dtype, order=order)
    idx = np.concatenate([rng.choice(120, 90, replace=False), [-1, 5, 5]]).astype(np.int64)
    for rows in (np.sort(rng.choice(4000, 1500, replace=False)), rng.choice(4000, 700), np.array([-1, 0, 3999, 2, 2])):
        got = take_columns(a, idx, rows=rows)
        want = np.ascontiguousarray(a[rows][:, idx])
        assert got.flags.c_contiguous and got.dtype == a.dtype and np.array_equal(got, want)


def test_rows_of_other_index_kinds_keep_numpy():
    """A row mask, a column mask or slice, or an out-of-range row give numpy's own result or error."""
    rng = np.random.default_rng(7)
    a = rng.normal(size=(300, 12)).astype(np.float32)
    mask = rng.random(300) > 0.5
    for rows, idx in ((mask, np.array([3, 1])), (np.array([5, 9]), slice(2, 7)), (np.array([5, 9]), np.arange(12) > 4)):
        assert np.array_equal(take_columns(a, idx, rows=rows), np.ascontiguousarray(a[rows][:, idx]))
    with pytest.raises(IndexError):
        take_columns(a, np.array([0, 1]), rows=np.array([0, 300]))
    with pytest.raises(IndexError):
        take_columns(a, np.array([0, 12]), rows=np.array([0, 1]))


def test_rows_take_the_parallel_gather(monkeypatch):
    """An integer row and column index on a gather dtype runs the row-picking kernel, not numpy."""
    from mlframe.feature_selection.filters import _fast_host_ops as H

    calls = []
    real = H._gather_rows_columns_colmajor
    monkeypatch.setattr(H, "_gather_rows_columns_colmajor", lambda *a: (calls.append(1), real(*a))[1])
    a = np.asfortranarray(np.arange(60, dtype=np.float32).reshape(10, 6))
    got = take_columns(a, np.array([4, 1]), rows=np.array([7, 2, 9]))
    assert calls and np.array_equal(got, a[[7, 2, 9]][:, [4, 1]])


def test_columns_at_rows_equals_the_stack_of_the_gathered_columns():
    """``columns_at_rows``: the bytes of ``np.column_stack`` of each column cast and taken at the rows, for views of a C-ordered frame matrix (one parallel pass), contiguous columns, another dtype
    and a mix in one call; unsorted and repeated rows; an out-of-range row raises."""
    from mlframe.feature_selection.filters import _fast_host_ops as H

    rng = np.random.default_rng(11)
    base = rng.normal(size=(3000, 40)).astype(np.float32)  # C order: its columns are strided views, as in a frame built from a 2-D array
    own = [np.ascontiguousarray(base[:, 3]), rng.integers(0, 9, 3000).astype(np.int8), rng.normal(size=3000)]
    columns = [base[:, j] for j in (5, 0, 39, 17)] + own + [base[:, 2]]
    rows = np.concatenate([rng.choice(3000, 900, replace=False), [0, 2999, 7, 7]])
    calls = []
    real = H._gather_rows_columns_into
    try:
        H._gather_rows_columns_into = lambda *a: (calls.append(1), real(*a))[1]
        got = H.columns_at_rows(columns, rows, np.float32)
    finally:
        H._gather_rows_columns_into = real
    want = np.column_stack([np.asarray(c, dtype=np.float32)[rows] for c in columns])
    assert calls == [1] and got.flags.c_contiguous and got.dtype == np.float32 and np.array_equal(got, want)
    with pytest.raises(IndexError):
        H.columns_at_rows([base[:, 0], base[:, 1]], np.array([0, 3000]), np.float32)


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("bounds", [(3, 40), (0, 64), (60, 64), (10, 10), (-20, None)], ids=["middle", "all", "tail", "empty", "negative"])
def test_take_columns_slice_equals_ascontiguousarray(order, bounds):
    """A unit-step slice gives the bytes of ``np.ascontiguousarray(arr[:, a:b])``; a strided C-ordered block takes the parallel run copy, and a view that is already C-contiguous comes back
    without a copy."""
    from mlframe.feature_selection.filters import _fast_host_ops as H

    rng = np.random.default_rng(5)
    arr = np.asarray(rng.normal(size=(40000, 64)).astype(np.float32), order=order)  # 37 middle columns: above the 1 << 20 cells of the parallel run copy
    sl = slice(*bounds)
    want = np.ascontiguousarray(arr[:, sl])
    calls = []
    real = H._copy_column_run_njit
    try:
        H._copy_column_run_njit = lambda *a: (calls.append(1), real(*a))[1]
        got = take_columns(arr, sl)
    finally:
        H._copy_column_run_njit = real
    assert got.flags.c_contiguous and got.dtype == arr.dtype and np.array_equal(got, want)
    if arr[:, sl].flags.c_contiguous:
        assert np.shares_memory(got, arr) or got.size == 0
    elif order == "C" and want.size >= 1 << 20:
        assert calls == [1]
    if order == "C" and bounds == (3, 40):
        assert calls == [1]  # the case that must take the parallel run copy does
