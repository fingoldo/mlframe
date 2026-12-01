"""Regression tests for the 2026-11-30 audit batch p2-batch-05 (06-F4 .. 06-F12) in the transformer feature package."""

import numpy as np
from sklearn.model_selection import TimeSeriesSplit

from mlframe.feature_engineering.transformer import _utils
from mlframe.feature_engineering.transformer.conformal_locally_adaptive import local_mad_sigma
from mlframe.feature_engineering.transformer.distributional_moments import bounded_upper_asymmetry
from mlframe.feature_engineering.transformer.fca_closed_concepts import enumerate_closed_concepts


def _xy(n=120, d=4, seed=0):
    """Small binary dataset."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    y = (X[:, 0] + 0.3 * rng.standard_normal(n) > 0).astype(np.float32)
    return X, y


def test_f4_unvalidated_rows_are_nan_in_zero_initialised_modules():
    """06-F4: TimeSeriesSplit's first block must be NaN, not 0.0, in a formerly zero-initialised module."""
    from mlframe.feature_engineering.transformer.local_lift import compute_local_lift_features

    X, y = _xy()
    df = compute_local_lift_features(X, y, None, TimeSeriesSplit(n_splits=3), seed=1)
    assert np.isnan(df.to_numpy()[:20]).all()


def test_f5_degenerate_class_returns_far_sentinel_not_zero():
    """06-F5: a fold with a single positive yields the FAR distance sentinel, never pos_d == 0."""
    from mlframe.feature_engineering.transformer.borderline_smote import compute_borderline_smote_features

    X, _ = _xy(60)
    y = np.zeros(60, dtype=np.float32)
    y[0] = 1.0
    df = compute_borderline_smote_features(X, y, X[:5], seed=1, task="binary")
    arr = df.to_numpy()
    assert arr.shape[0] == 5 and float(arr.min()) >= 0.0 and float(arr.max()) >= 1e5


def test_f6_local_sigma_excludes_self():
    """06-F6: with exclude_self the sigma of each calibration row equals a brute-force leave-one-out kNN MAD."""
    rng = np.random.default_rng(3)
    X = rng.standard_normal((30, 2)).astype(np.float32)
    r = np.abs(rng.standard_normal(30)).astype(np.float32)
    k = 5
    got = local_mad_sigma(X, r, X, k, exclude_self=True)
    exp = []
    for i in range(30):
        dist = ((X - X[i]) ** 2).sum(1)
        dist[i] = np.inf
        nb = r[np.argsort(dist)[:k]]
        exp.append(np.median(np.abs(nb - np.median(nb))) + 1e-6)
    assert np.allclose(got, exp, atol=1e-5)
    assert not np.allclose(got, local_mad_sigma(X, r, X, k), atol=1e-5)


def test_f7_curvature_falls_back_to_diagonal_hessian():
    """06-F7: default k=40 with d=12 gives finite curvature (diagonal-Hessian model) instead of all-NaN."""
    from mlframe.feature_engineering.transformer.local_curvature import compute_local_curvature_features

    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 12)).astype(np.float32)
    y = (X[:, 0] ** 2 + X[:, 1]).astype(np.float32)
    out = compute_local_curvature_features(X, y, X[:5], seed=1, k_neighbors=40).to_numpy()
    assert np.isfinite(out).all()


def test_f8_nca_fit_subsample_is_capped_stratified_and_seeded():
    """06-F8: the NCA fit subsample is capped, keeps both classes, and is deterministic."""
    y = np.r_[np.ones(300), np.zeros(9700)]
    idx = _utils.stratified_fit_subsample(y, 1000, seed=1)
    assert 900 <= idx.size <= 1100 and y[idx].sum() >= 2
    assert np.array_equal(idx, _utils.stratified_fit_subsample(y, 1000, seed=1))
    assert _utils.stratified_fit_subsample(y[:500], 1000, seed=1).size == 500


def test_f9_concept_enumeration_is_bounded_and_correct():
    """06-F9: NextClosure finds all closed concepts of a tiny context and stops at the cap."""
    ctx = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1]], dtype=bool)
    concepts, truncated = enumerate_closed_concepts(ctx, 100)
    assert not truncated
    assert {(n, i) for n, i in concepts} == {(3, (0,)), (2, (0, 1)), (2, (0, 2)), (1, (0, 1, 2))}
    rng = np.random.default_rng(0)
    big = rng.random((60, 25)) > 0.5
    capped, trunc = enumerate_closed_concepts(big, 50)
    assert trunc and len(capped) == 50


def test_f10_upper_asymmetry_is_bounded_for_tied_quantiles():
    """06-F10: q05 == q50 must not blow the asymmetry up to ~1e8."""
    q05 = np.array([3.0, 3.0])
    q50 = np.array([3.0, 3.0])
    q95 = np.array([3.2, 3.0])
    out = bounded_upper_asymmetry(q05, q50, q95)
    assert np.all(np.abs(out) <= 1.0) and float(out[1]) == 0.0


def test_f11_baseline_disagreement_copies_use_the_shared_single_class_guard():
    """06-F11: the former copy now goes through three_member_predictions, whose single-class guard returns the prior."""
    from mlframe.feature_engineering.transformer.baseline_disagreement import _fit_3baselines_predict_on_query

    X, _ = _xy(40)
    p1, _p2, p3 = _fit_3baselines_predict_on_query(X, np.ones(40, dtype=np.float32), X[:3], "binary", 1)
    assert np.allclose(p1, 1.0) and np.allclose(p3, 1.0)


def test_f12_density_gradient_blocking_is_bit_identical(monkeypatch):
    """06-F12: a tiny per-block byte budget gives the same output as the default single block."""
    from mlframe.feature_engineering.transformer import local_density_gradient as m

    X, y = _xy(80, 3)
    ref = m.compute_local_density_gradient_features(X, y, X[:30], seed=1).to_numpy()
    monkeypatch.setattr(m, "_LOCAL_DENSITY_GRADIENT_BLOCK_BYTES", 1)
    blocked = m.compute_local_density_gradient_features(X, y, X[:30], seed=1).to_numpy()
    assert np.array_equal(ref, blocked)
