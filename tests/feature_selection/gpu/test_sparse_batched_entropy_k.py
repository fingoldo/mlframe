"""``_sparse_batched_entropy_k`` gives the plug-in entropy and occupied-cell count of every column (it used ``maximum.accumulate``, which cupy 13.6 does not implement)."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._fe_cmi_perm_null_gpu import _sparse_batched_entropy_k


def test_entropy_and_cells_equal_numpy():
    """Columns with different numbers of occupied cells, one constant column and one all-distinct column."""
    rng = np.random.default_rng(0)
    n = 4000
    keys = np.column_stack([rng.integers(0, 40, n) * 3, rng.integers(0, 3, n), np.zeros(n, dtype=np.int64), np.arange(n)]).astype(np.int64)
    h, k = _sparse_batched_entropy_k(cp, cp.asarray(keys), 1.0 / n)
    for j in range(keys.shape[1]):
        _, c = np.unique(keys[:, j], return_counts=True)
        p = c / n
        assert abs(float(h[j]) + float((p * np.log(p)).sum())) < 1e-9
        assert int(k[j]) == len(c)
