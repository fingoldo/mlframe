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
