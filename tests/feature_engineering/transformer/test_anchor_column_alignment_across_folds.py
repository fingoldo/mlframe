"""Class-conditional and band-conditional anchor columns keep one meaning across OOF folds and match the Mode B (full-train) columns."""

import numpy as np
from sklearn.model_selection import KFold

from mlframe.feature_engineering.transformer._anchor_alignment import align_anchors
from mlframe.feature_engineering.transformer.band_conditional_anchor import compute_band_conditional_anchor_features
from mlframe.feature_engineering.transformer.class_conditional_anchor import compute_class_conditional_anchor_attention


def _min_column_correlation(oof, full, prefix: str) -> float:
    """Smallest correlation between an OOF column and the same-named full-train column over the columns starting with ``prefix``."""
    names = [c for c in oof.columns if c.startswith(prefix)]
    assert names
    return min(float(np.corrcoef(oof[c].to_numpy(), full[c].to_numpy())[0, 1]) for c in names)


def test_align_anchors_recovers_a_permutation() -> None:
    """A shuffled copy of the reference anchors is mapped back to the reference order."""
    ref = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float32)
    shuffled = ref[[2, 0, 1]] + 0.1
    np.testing.assert_allclose(align_anchors(shuffled, ref), ref + 0.1, atol=1e-6)


def test_class_conditional_columns_are_stable_across_folds() -> None:
    """Three well-separated blobs per class: every OOF similarity column tracks the same Mode B column despite per-fold K-means reseeding."""
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [20, 0], [0, 20]], dtype=np.float64)
    pos = np.concatenate([c + rng.normal(0, 0.3, (60, 2)) for c in centres + 50.0])
    neg = np.concatenate([c + rng.normal(0, 0.3, (60, 2)) for c in centres - 50.0])
    X = np.vstack([pos, neg]).astype(np.float32)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.float32)
    kw = dict(seed=3, n_anchors_per_class=3, softmax_temp=0.05, standardize=True)
    full = compute_class_conditional_anchor_attention(X, y, X, **kw)
    oof = compute_class_conditional_anchor_attention(X, y, None, KFold(4, shuffle=True, random_state=0), **kw)
    assert _min_column_correlation(oof, full, "ccanchor_pos_a") > 0.8
    assert _min_column_correlation(oof, full, "ccanchor_neg_a") > 0.8


def test_band_conditional_columns_are_stable_across_folds() -> None:
    """Binary task, three blobs per class band: every OOF band-anchor weight column tracks its Mode B column."""
    rng = np.random.default_rng(1)
    X = np.concatenate([np.array([10.0 * k, 30.0 * (k % 2)]) + rng.normal(0, 0.2, (50, 2)) for k in range(6)]).astype(np.float32)
    y = (np.arange(len(X)) < 150).astype(np.float32)
    kw = dict(seed=5, task="binary", anchors_per_band=3, temp=0.05, standardize=True)
    full = compute_band_conditional_anchor_features(X, y, X, **kw)
    oof = compute_band_conditional_anchor_features(X, y, None, KFold(4, shuffle=True, random_state=0), **kw)
    assert _min_column_correlation(oof, full, "bcanc_w_pos") > 0.8
    assert _min_column_correlation(oof, full, "bcanc_w_neg") > 0.8
