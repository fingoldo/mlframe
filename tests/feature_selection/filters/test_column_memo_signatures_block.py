"""The MI column-memo keys: float columns are keyed by the 128-bit column hash read from the matrix in place, integer columns by the byte signature of each column, for row- and column-major matrices."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fe_resident_operands import operand_signature
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_mi_backends as B


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", ["C", "F"])
def test_float_signatures_are_the_column_hashes_of_each_column(dtype, order):
    """600 columns: every signature is the dtype, the length and the 128-bit hash of the contiguous copy of its column, whatever the layout."""
    from mlframe.feature_selection.filters._column_content_hash import _row_hashes_njit

    X = np.asarray(np.random.default_rng(0).standard_normal((513, 600)).astype(dtype), order=order)
    X[7, 300] = np.nan
    want = []
    for j in range(X.shape[1]):
        h = np.empty((1, 2), dtype=np.uint64)
        _row_hashes_njit(np.ascontiguousarray(X[:, j])[None, :], h)
        want.append((X.dtype.str, (513,), *h[0].tolist()))
    assert B._column_signatures(X) == want


@pytest.mark.parametrize("order", ["C", "F"])
def test_integer_signatures_equal_the_per_column_ones(order):
    """600 integer columns across three transposed blocks: every signature is the byte signature of the contiguous copy of its column."""
    X = np.asarray(np.random.default_rng(1).integers(0, 1 << 60, (257, 600)), order=order)
    want = [operand_signature(np.ascontiguousarray(X[:, j])) for j in range(X.shape[1])]
    assert B._column_signatures(X) == want


def test_a_changed_value_changes_only_its_column_signature():
    """One edited cell changes the signature of its column and of no other."""
    X = np.random.default_rng(2).standard_normal((400, 50)).astype(np.float32)
    before = B._column_signatures(X)
    X[123, 17] += 1.0
    after = B._column_signatures(X)
    assert [j for j in range(50) if before[j] != after[j]] == [17]
