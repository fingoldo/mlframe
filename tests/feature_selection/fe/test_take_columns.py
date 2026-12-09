"""``take_columns`` equals the contiguous fancy index for every index kind."""
import numpy as np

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
