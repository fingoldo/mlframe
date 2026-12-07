"""``select_keys`` (one device sort) returns the same order-statistic keys as the reference bisection, ties included."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.skipif(not cp.cuda.is_available(), reason="no usable CUDA device")

from mlframe.feature_selection.filters import _target_encoding_order_stats_twin_gpu as D


@pytest.mark.parametrize("values", ["continuous", "ties"])
def test_sort_selection_equals_bisection(values):
    """Check that sort selection equals bisection."""
    rng = np.random.default_rng(3)
    n = 4096
    y = rng.standard_normal(n) if values == "continuous" else rng.integers(0, 5, n).astype(np.float64)
    yd = cp.asarray(y)
    _, keys = D.keys_of(cp, yd, "double")
    ranks = [0, 1, n // 10, n // 2, n - 2, n - 1]
    assert D.select_keys(cp, keys, n, ranks) == D._select_keys_bisect(cp, keys, n, ranks)
