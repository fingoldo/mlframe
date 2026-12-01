"""Code matrices holding a negative (missing-sentinel) code are not grouped, because numba would wrap the index."""

import numpy as np

from mlframe.feature_selection.filters._family_columns_dedupe import unique_columns


def test_negative_code_disables_grouping() -> None:
    """Rows that would alias through -1 are left alone (``None``), while the same rows with non-negative codes still group."""
    base = np.array([[0, 1, 2, 3, 0, 1], [0, 1, 2, 3, 0, 1], [0, 0, 1, 1, 2, 2]], dtype=np.int8)
    assert unique_columns(base) is not None
    bad = base.copy()
    bad[2, 0] = -1
    assert unique_columns(bad) is None
