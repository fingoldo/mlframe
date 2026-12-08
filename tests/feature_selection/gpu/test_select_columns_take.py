"""``select_columns`` returns the same contiguous copy as the fancy index for every index kind."""
import numpy as np

from mlframe.feature_selection.filters._fe_frame_device_store import select_columns


def test_select_columns_equals_fancy_index() -> None:
    """An integer array, a boolean mask, a slice and an unsorted index all match ``host[:, idx]``."""
    rng = np.random.default_rng(0)
    host = rng.normal(size=(300, 12)).astype(np.float32)
    for idx in (np.array([5, 1, 7]), np.arange(12) % 2 == 0, slice(2, 9), np.array([], dtype=np.int64), [3, 3, 0]):
        got = select_columns(host, idx)
        want = np.ascontiguousarray(host[:, idx])
        assert got.flags.c_contiguous and got.dtype == want.dtype
        assert np.array_equal(got, want)
