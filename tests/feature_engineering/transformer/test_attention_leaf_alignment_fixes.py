"""Regression tests for the 2026-11-30 audit findings 06-F1, 06-F2, 06-F3 and 07-F1 (transformer feature engineering)."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold, TimeSeriesSplit

from mlframe.feature_engineering.transformer.anchor_attention import compute_anchor_attention
from mlframe.feature_engineering.transformer.boosted_attention import compute_boosted_attention
from mlframe.feature_engineering.transformer.boosting_leaf import compute_boosting_leaf_features
from mlframe.feature_engineering.transformer.stacked_qnn import compute_stacked_quantile_neighbours


def _data(n: int = 120, d: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Tiny deterministic regression-like dataset."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (X[:, 0] + 0.1 * rng.normal(size=n)).astype(np.float32)
    return X, y


def test_06_f1_boosted_attention_later_layers_finite_on_timeseries() -> None:
    """Layer-1 columns must not be all NaN when the splitter leaves uncovered rows."""
    X, y = _data()
    df = compute_boosted_attention(
        X, y, None, TimeSeriesSplit(3), seed=1, n_boost_layers=2, n_heads=2, head_dim=4, k=8, projection="random", return_all_layers=True
    )
    l1 = df.select([c for c in df.columns if "_L1_" in c]).to_numpy()
    layer0_nan = np.isnan(df.select([c for c in df.columns if "_L0_" in c]).to_numpy()).mean()
    assert np.isnan(l1).mean() <= layer0_nan + 0.02


def test_07_f1_stacked_qnn_uncovered_rows_are_nan() -> None:
    """Rows no outer fold validates are NaN, not uninitialised memory."""
    X, y = _data()
    df = compute_stacked_quantile_neighbours(X, y, None, TimeSeriesSplit(3), seed=1, k=8)
    arr = df.to_numpy()
    assert np.isnan(arr[:10]).all()
    assert np.isfinite(arr[-10:]).all()


def test_06_f2_anchor_columns_consistent_across_folds_and_mode_b() -> None:
    """Mode A per-anchor columns follow the Mode B (full-train) anchor order."""
    rng = np.random.default_rng(3)
    centres = np.array([[0, 0], [8, 0], [0, 8], [8, 8]], dtype=np.float32)
    X = (centres[rng.integers(0, 4, 200)] + 0.3 * rng.normal(size=(200, 2))).astype(np.float32)
    y = rng.normal(size=200).astype(np.float32)
    kw = dict(seed=5, n_anchors=4, softmax_temp=0.5, aggregate=("y_mean",), standardize=False)
    oof = compute_anchor_attention(X, y, None, KFold(4, shuffle=True, random_state=0), **kw).to_numpy()[:, :4]
    modeb = compute_anchor_attention(X, y, X, None, **kw).to_numpy()[:, :4]
    assert (oof.argmax(axis=1) == modeb.argmax(axis=1)).mean() > 0.95


def test_06_f3_onehot_columns_identical_between_modes() -> None:
    """One-hot leaf columns are fixed by the model, so Mode A and Mode B frames match."""
    X, y = _data(80)
    kw = dict(seed=2, task="regression", n_estimators=3, max_depth=2, encoding="onehot", n_splits=3)
    a = compute_boosting_leaf_features(X, y, None, **kw)
    b = compute_boosting_leaf_features(X, y, X[:5], **kw)
    assert a.columns == b.columns


def test_ordinal_columns_hold_leaf_output_values() -> None:
    """Ordinal columns carry each row's leaf output value per tree, not the leaf index."""
    from mlframe.feature_engineering.transformer.boosting_leaf import _leaf_values_for_rows

    X, y = _data(80)
    kw = dict(seed=2, task="regression", n_estimators=3, max_depth=2, n_splits=3)
    ordinal = compute_boosting_leaf_features(X, y, X[:5], **kw).to_numpy()
    onehot = compute_boosting_leaf_features(X, y, X[:5], encoding="onehot", **kw).to_numpy()
    assert ordinal.shape == (5, 3)
    leaf_ids = np.stack([np.argmax(onehot[:, t * 4 : (t + 1) * 4], axis=1) for t in range(3)], axis=1)
    assert not np.allclose(ordinal, leaf_ids)
    assert np.isfinite(ordinal).all()
    table = np.arange(12, dtype=np.float64).reshape(3, 4)
    assert np.array_equal(_leaf_values_for_rows(table, leaf_ids), table[np.arange(3)[None, :], leaf_ids])
