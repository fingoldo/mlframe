"""Cluster 09 regression: stacked row-attention Mode A is nested, like stacked_qnn (audit 2026-11-20, finding 09-F7 follow-up)."""

import numpy as np
from sklearn.model_selection import KFold

from mlframe.feature_engineering.transformer.stacked_attention import compute_stacked_row_attention


def _run(X, y, n_layers=2):
    """Mode A stacked attention with a fixed splitter and seed."""
    splitter = KFold(n_splits=3, shuffle=True, random_state=0)
    return compute_stacked_row_attention(X, y, None, splitter, seed=0, n_layers=n_layers, n_heads=2, head_dim=3, k=5).to_numpy()


def test_flipping_a_row_label_leaves_its_own_stacked_feature_unchanged():
    """Row 7's layer-1 and layer-2 features do not depend on row 7's own label."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 4))
    y = rng.normal(size=60)
    base = _run(X, y)
    y2 = y.copy()
    y2[7] += 100.0
    np.testing.assert_allclose(_run(X, y2)[7], base[7], rtol=1e-6, atol=1e-6)


def test_output_shape_and_columns_unchanged():
    """Control: one row per input row, n_layers * n_heads finite columns."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 4))
    y = rng.normal(size=60)
    out = _run(X, y)
    assert out.shape == (60, 4)
    assert np.all(np.isfinite(out))


def test_single_layer_keeps_the_plain_oof_path():
    """n_layers=1 is plain OOF (no nesting needed) and still works."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 4))
    y = rng.normal(size=60)
    assert _run(X, y, n_layers=1).shape == (60, 2)
