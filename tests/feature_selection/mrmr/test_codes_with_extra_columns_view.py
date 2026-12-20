"""The post-retention raw-redundancy drop reads the code matrix with its appended survivor columns through a view instead of a copy of the whole matrix.

The copy of a 100000 x 10010 int8 code matrix (955 MB) failed to allocate beside a wide fit and the drop was skipped; the view must give every column, the dtype and the materialised
matrix of the copy.
"""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._mrmr_fit_impl._assign_support_tail import _codes_with_extra_columns, _CodesWithExtraColumns


@pytest.mark.parametrize(
    "dtype,extra_max",
    [(np.int8, 9), (np.int8, 300), (np.int16, 9), (np.float32, 9)],
    ids=["int8", "int8-overflow-promotes", "int16", "float32"],
)
def test_view_columns_equal_the_copy(dtype, extra_max):
    """Every ``[:, j]`` (negative indices included), the shape, the dtype and ``np.asarray`` of the view equal the copy's."""
    rng = np.random.default_rng(0)
    data = rng.integers(0, 10, (500, 7)).astype(dtype)
    extra = [rng.integers(0, extra_max + 1, 500).astype(np.int64), rng.integers(0, 5, 500).astype(np.int64)]
    full = _codes_with_extra_columns(data, extra)
    view = _CodesWithExtraColumns(data, extra)
    assert view.shape == full.shape and view.dtype == full.dtype and len(view) == 500
    for j in range(-full.shape[1], full.shape[1]):
        col = view[:, j]
        assert col.dtype == full.dtype
        np.testing.assert_array_equal(col, full[:, j])
    np.testing.assert_array_equal(np.asarray(view), full)
    np.testing.assert_array_equal(view[3:9, 2:8], full[3:9, 2:8])  # any other key reads the materialised copy
    with pytest.raises(IndexError):
        view[:, full.shape[1]]


def test_single_column_reads_make_no_copy(monkeypatch):
    """Column reads do not build the full matrix; only a non-column access does, once."""
    import mlframe.feature_selection.filters._mrmr_fit_impl._assign_support_tail as tail

    calls = []
    real = tail._codes_with_extra_columns

    def _spy(data, extra):
        """Counts materialisations."""
        calls.append(1)
        return real(data, extra)

    monkeypatch.setattr(tail, "_codes_with_extra_columns", _spy)
    data = np.zeros((50, 4), dtype=np.int8)
    view = tail._CodesWithExtraColumns(data, [np.ones(50, dtype=np.int64)])
    assert view[:, 4].sum() == 50 and view[:, 0].sum() == 0
    assert calls == []
    np.asarray(view)
    np.asarray(view)
    assert calls == [1]
