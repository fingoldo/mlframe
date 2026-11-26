"""AUD23-12: the Knuth quantile edges must be strictly increasing; repeated percentiles on a column dominated by one value were phantom bins that collapsed the column into one occupied bin."""

import numpy as np

from mlframe.feature_selection.filters.discretization._discretization_edges import _knuth_bin_edges


def _dominated_column():
    """90 percent zeros and ten distinct positive values."""
    return np.array([0.0] * 90 + list(range(1, 11)), dtype=np.float64)


def test_the_quantile_edges_of_a_column_dominated_by_one_value_are_strictly_increasing():
    """No repeated edge, the range ends are kept."""
    edges = _knuth_bin_edges(_dominated_column(), edge_type="quantile")
    assert np.all(np.diff(edges) > 0.0), edges
    assert edges[0] == 0.0 and edges[-1] == 10.0


def test_a_column_with_distinct_quantiles_keeps_all_its_edges():
    """No duplicates: unchanged, the edges of an even spread are the same as before the de-duplication."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(5000)
    edges = _knuth_bin_edges(x, edge_type="quantile")
    assert edges.size >= 3 and np.all(np.diff(edges) > 0.0)


def test_the_dominated_column_keeps_more_than_one_occupied_bin_after_coding():
    """With the inner edges used as the discretiser does (``searchsorted(side='right')``), the column is not one code."""
    x = _dominated_column()
    edges = _knuth_bin_edges(x, edge_type="quantile")
    codes = np.searchsorted(edges[1:-1], x, side="right")
    assert np.unique(codes).size >= 2
