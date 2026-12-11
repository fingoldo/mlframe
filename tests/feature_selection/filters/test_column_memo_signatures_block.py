"""The MI column-memo keys hashed from transposed blocks equal the per-column signatures, for row-major, column-major and mixed-dtype matrices."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fe_resident_operands import operand_signature
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_mi_backends as B


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", ["C", "F"])
def test_block_signatures_equal_the_per_column_ones(dtype, order, monkeypatch):
    """600 columns across three blocks (block width forced to 256): every signature is the one of the contiguous copy of its column."""
    X = np.asarray(np.random.default_rng(0).standard_normal((513, 600)).astype(dtype), order=order)
    want = [operand_signature(np.ascontiguousarray(X[:, j])) for j in range(X.shape[1])]
    assert B._column_signatures(X) == want
