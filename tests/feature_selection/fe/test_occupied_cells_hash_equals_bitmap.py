"""The occupied-cell count of the confirm stage equals ``np.unique`` of the folded keys on both of its paths (bit map under eight words per row, hash set above), and signals a code outside its bins."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._confirm_predictor_engineered import _occupied_cells_over


def _case(n: int, base_classes: int, bins: int, seed: int):
    """Rows of coded columns, base classes, the folded variables and the number of possible cells."""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, bins, (n, 6)).astype(np.int32)
    base = rng.integers(0, base_classes, n).astype(np.int32)
    nbins = np.full(6, bins, dtype=np.int64)
    xy = np.array([1, 4], dtype=np.int64)
    return base, data, xy, nbins, base_classes * bins * bins


def _reference(base, data, xy, bins) -> int:
    """Distinct tuples by np.unique of the folded key."""
    key = base.astype(np.int64)
    for v in xy:
        key = key * bins + data[:, v]
    return int(np.unique(key).size)


@pytest.mark.parametrize("base_classes", [3, 400, 9_000, 60_000, 400_000])
@pytest.mark.parametrize("n", [500, 4_000])
def test_count_equals_unique_on_both_paths(n, base_classes):
    """Small spaces take the bit map, large ones the hash set; the count is the same as ``np.unique`` of the keys."""
    base, data, xy, nbins, span = _case(n, base_classes, 12, seed=n + base_classes)
    assert _occupied_cells_over(base, data, xy, nbins, span) == _reference(base, data, xy, 12)


@pytest.mark.parametrize("base_classes", [3, 400_000])
def test_a_code_outside_its_bins_returns_minus_one(base_classes):
    """The caller keeps ``merge_vars`` when a code is out of range (both paths)."""
    base, data, xy, nbins, span = _case(2_000, base_classes, 12, seed=1)
    data[10, 4] = 99
    assert _occupied_cells_over(base, data, xy, nbins, span) == -1
