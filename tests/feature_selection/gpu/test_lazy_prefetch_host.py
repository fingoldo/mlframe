"""``prefetch_host`` reads many lazy device columns in one transfer and leaves exactly the host arrays the per-column path gives."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _lazies(count=5, n=300, dev_dtype=np.float64):
    """``count`` lazy one-column device arrays of ``n`` float values."""
    from mlframe.feature_selection.filters._lazy_host_codes import LazyHostCodes

    rng = np.random.default_rng(0)
    cols = [rng.standard_normal(n).astype(dev_dtype) for _ in range(count)]
    return cols, [LazyHostCodes(cp.asarray(c[:, None]), np.float64) for c in cols]


def test_prefetched_columns_equal_the_per_column_reads_with_one_transfer():
    """The values after the prefetch are those ``np.asarray(lazy, dtype=float32)`` gives column by column, and no further device read is needed."""
    from mlframe.feature_selection.filters._lazy_host_codes import LazyHostCodes, prefetch_host

    _, fresh = _lazies()
    _, reference = _lazies()
    assert prefetch_host(fresh, np.float32) == len(fresh)
    for got, ref in zip(fresh, reference):
        np.testing.assert_array_equal(np.asarray(got, dtype=np.float32), np.asarray(ref, dtype=np.float32))
        assert got._cast is not None and np.dtype(np.float32) in got._cast
        assert got._host is None  # only the narrow copy was read
    assert isinstance(fresh[0], LazyHostCodes)


def test_what_does_not_qualify_is_left_alone():
    """Host arrays, an array that already has the copy, a lone column and a wider dtype than the device one are not prefetched."""
    from mlframe.feature_selection.filters._lazy_host_codes import prefetch_host

    _, fresh = _lazies(3, dev_dtype=np.float32)
    assert prefetch_host(fresh, np.float64) == 0  # wider than the device dtype
    _, one = _lazies(1)
    assert prefetch_host(one, np.float32) == 0  # a single column: no gain
    _, many = _lazies(3)
    assert prefetch_host([np.zeros(300), *many], np.float32) == 3  # the host array is skipped
    assert prefetch_host(many, np.float32) == 0  # already cached
    assert prefetch_host(many, np.int32) == 0  # not a float dtype
