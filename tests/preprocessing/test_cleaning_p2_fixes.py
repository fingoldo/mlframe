"""Regression tests for audit 2026-11-30 findings 36-F2..36-F9 (preprocessing)."""

import numpy as np
import pandas as pd
import pytest


def test_temporal_drift_keeps_nan_feature_nan():
    """36-F2: a truncated row whose feature is NaN stays NaN instead of being imputed to 0.0."""
    from mlframe.preprocessing.temporal_drift_augment import augment_temporal_drift

    df = pd.DataFrame({"e": [1, 1, 1, 1], "t": [1, 2, 3, 4], "x": [1.0, 2.0, np.nan, 5.0]})
    out = augment_temporal_drift(df, "e", "t", feature_cols=["x"], n_drop_options=(1,))
    synth = out[out["_temporal_drift_augmented"]]
    assert synth["x"].isna().all()


def test_polars_integer_cat_feature_is_cast_not_crash():
    """36-F3: an integer column listed in cat_features is converted via String instead of aborting the call."""
    pl = pytest.importorskip("polars")
    from mlframe.preprocessing.transforms import prepare_df_for_catboost

    out = prepare_df_for_catboost(pl.DataFrame({"i": [1, 2, 3]}), cat_features=["i"])
    assert out["i"].dtype in (pl.Categorical, pl.String, pl.Enum)
    assert out["i"].to_list() == ["1", "2", "3"]


def test_smoothed_target_encode_oof_handles_duplicate_index():
    """36-F4: a non-unique index gives the same OOF encoding as the unique-index frame."""
    from mlframe.preprocessing.category_support import smoothed_target_encode_column

    rng = np.random.default_rng(0)
    keys = pd.Series(rng.choice(list("abcde"), 60))
    y = pd.Series(rng.random(60))
    test = pd.Series(["a", "b"])
    ref, _ = smoothed_target_encode_column(keys, test, y, n_splits=3)
    dup_idx = list(range(30)) * 2
    got, _ = smoothed_target_encode_column(keys.set_axis(dup_idx), test, y.set_axis(dup_idx), n_splits=3)
    np.testing.assert_allclose(got.to_numpy(), ref.to_numpy())


def test_clusterize_accepts_estimator_without_core_samples():
    """36-F5: KMeans has no core_sample_indices_; clusterize must still return labels."""
    from sklearn.cluster import KMeans

    from mlframe.preprocessing.cluster import clusterize

    X = np.vstack([np.zeros((10, 2)), np.ones((10, 2)) * 5]) + np.random.default_rng(0).normal(0, 0.1, (20, 2))
    labels = clusterize(X, clusterizer=KMeans(2, n_init=1, random_state=0), show_plot=False, show_metrics=False, list_members=False)
    assert len(labels) == 20


def test_rare_collapse_keeps_fit_time_category_domain():
    """36-F6: applying the mapping to a one-row frame keeps every non-collapsed category in the dtype."""
    from mlframe.preprocessing.rare_count_pruning import apply_rare_category_collapse

    cats = ["a", "b", "c", "rare"]
    df = pd.DataFrame({"c": pd.Categorical(["a"], categories=cats)})
    out = apply_rare_category_collapse(df, {"c": frozenset({"rare"})})
    assert set(out["c"].cat.categories) >= {"a", "b", "c", "__other__"}
    df2 = pd.DataFrame({"c": pd.Categorical(["a", "rare"], categories=cats)})
    out2 = apply_rare_category_collapse(df2, {"c": frozenset({"rare"})})
    assert "rare" not in out2["c"].cat.categories and "b" in out2["c"].cat.categories


def test_degradation_keeps_untouched_int_column_exact():
    """36-F7: an int64 id above 2**53 keeps dtype and value when nothing is injected; a missing test column raises clearly."""
    from mlframe.preprocessing.degradation_augment import match_missingness_rate, match_noise_level

    big = 2**60 + 1
    X = pd.DataFrame({"id": np.full(10, big, dtype=np.int64), "f": np.arange(10, dtype=np.float32)})
    T = pd.DataFrame({"id": np.zeros(10, dtype=np.int64), "f": np.r_[np.full(5, np.nan), np.arange(5.0)].astype(np.float32)})
    rng = np.random.default_rng(0)
    out = match_missingness_rate(X, T, rng)
    assert out["id"].dtype == np.int64 and int(out["id"].iloc[0]) == big
    assert out["f"].dtype == np.float32 and out["f"].isna().sum() > 0
    out2 = match_noise_level(X, T, rng)
    assert out2["id"].dtype == np.int64
    with pytest.raises(ValueError):
        match_noise_level(X, T[["f"]], rng)


def test_reject_outliers_is_reproducible():
    """36-F8: the default IsolationForest is seeded, so two calls keep the same rows."""
    pytest.importorskip("imblearn")
    from mlframe.preprocessing.outliers import reject_outliers

    X = np.random.default_rng(0).normal(size=(200, 3))
    y = np.arange(200)
    a = reject_outliers(X, y, verbose=False)[1]
    b = reject_outliers(X, y, verbose=False)[1]
    np.testing.assert_array_equal(a, b)


def test_cpx18_bench_new_arm_uses_kernel():
    """36-F9: the CPX18 bench's guard confirms the NEW arm reaches the njit kernel."""
    from mlframe.preprocessing._benchmarks.bench_cleaning_cpx18_cpx19 import _assert_fast_path_runs

    _assert_fast_path_runs(np.random.default_rng(0).random(1000))
