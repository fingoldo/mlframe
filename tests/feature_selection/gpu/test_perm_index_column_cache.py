"""The permutation index column ``0..nperm-1`` is built once per (device, nperm, dtype), is the arange the flat shuffle used to rebuild per candidate, and the table stays bounded."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters import _fe_cmi_perm_null_gpu as m


@pytest.fixture(autouse=True)
def _reset_perm_index_columns():
    """Each test starts and ends with an empty table of index columns."""
    m._PERM_INDEX_COLUMNS.clear()
    yield
    m._PERM_INDEX_COLUMNS.clear()


def _needs_gpu():
    """cupy with a usable CUDA device, else skip."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")
    return cp


def test_column_is_the_arange_and_is_reused():
    """Two asks for the same key return the same device array, equal to ``arange(nperm)[:, None]`` of the dtype."""
    cp = _needs_gpu()
    a = m._permutation_index_column(cp, 37, np.int32)
    b = m._permutation_index_column(cp, 37, np.int32)
    assert a is b
    assert a.shape == (37, 1) and a.dtype == np.int32
    np.testing.assert_array_equal(cp.asnumpy(a)[:, 0], np.arange(37, dtype=np.int32))


def test_table_stays_bounded():
    """More distinct keys than the cap never grow the table past it."""
    cp = _needs_gpu()
    for nperm in range(1, 40):
        m._permutation_index_column(cp, nperm, np.int64)
    assert len(m._PERM_INDEX_COLUMNS) <= 16
