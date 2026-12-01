"""Degenerate-input behaviour of the quantile / tree-path / stacked transformers."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.model_selection import KFold

pytest.importorskip("lightgbm")

from mlframe.feature_engineering.transformer.quantile_neighbours import compute_quantile_neighbours
from mlframe.feature_engineering.transformer.stacked_qnn import compute_stacked_quantile_neighbours
from mlframe.feature_engineering.transformer.tree_path_boolean import compute_tree_path_boolean_features


def _data(n: int = 120):
    """Small random regression frame."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    return X, rng.normal(size=n).astype(np.float32)


def test_quantile_names_distinct_for_close_grid_points():
    """Grid points that round to the same integer percent still get distinct column names."""
    X, y = _data()
    out = compute_quantile_neighbours(X, y, X[:10], seed=0, k=8, quantile_grid=(0.12, 0.125, 0.975, 0.98))
    assert len(set(out.columns)) == 4
    assert "qnn_q12p5" in out.columns


def test_quantile_names_default_grid_unchanged():
    """The default grid keeps the integer-percent names."""
    X, y = _data()
    out = compute_quantile_neighbours(X, y, X[:10], seed=0, k=8)
    assert out.columns == ["qnn_q10", "qnn_q25", "qnn_q50", "qnn_q75", "qnn_q90"]


def test_stacked_qnn_requires_splitter_in_query_mode():
    """Mode B without a splitter raises a clear error naming the splitter."""
    X, y = _data()
    with pytest.raises(ValueError, match="splitter"):
        compute_stacked_quantile_neighbours(X, y, X[:5], seed=0)


def test_tree_path_padding_is_nan_not_matched():
    """A constant target gives a stump with a single real path; the padded path columns must be NaN, not 1.0."""
    X, _ = _data()
    y = np.zeros(len(X), dtype=np.float32)
    out = compute_tree_path_boolean_features(X, y, X[:10], seed=0, n_paths=4)
    path_cols = [c for c in out.columns if "_path" in c]
    assert len(path_cols) == 4
    vals = out.select(path_cols).to_numpy()
    assert np.isnan(vals[:, 1:]).all()


def test_stacked_qnn_mode_a_still_runs():
    """Mode A with a splitter is unaffected by the up-front splitter check."""
    X, y = _data()
    out = compute_stacked_quantile_neighbours(X, y, None, KFold(3), seed=0, k=8)
    assert out.shape[0] == len(X)
