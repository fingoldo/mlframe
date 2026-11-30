"""Regression tests for audit 2026-11-30 findings 07-F2..07-F13 (p2-batch-06): feature-engineering transformer and windowed-shape fixes."""

import warnings

import numpy as np
import pytest
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit


def _xy(n=120, d=4, seed=0):
    """Small regression frame."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    y = (X[:, 0] + 0.1 * rng.standard_normal(n)).astype(np.float32)
    return X, y


def test_f2_mode_a_unvalidated_rows_are_nan_not_zero():
    """07-F2: rows no fold validates are NaN (not a fake 0.0 value) in Mode A of quantile_neighbours and rf_proximity."""
    pytest.importorskip("lightgbm")
    from mlframe.feature_engineering.transformer.quantile_neighbours import compute_quantile_neighbours
    from mlframe.feature_engineering.transformer.rf_proximity import compute_rf_proximity_attention

    X, y = _xy()
    df = compute_quantile_neighbours(X, y, None, TimeSeriesSplit(n_splits=3), seed=0, k=5)
    arr = df.to_numpy()
    assert np.isnan(arr[:30]).all()
    assert np.isfinite(arr[-20:]).all()
    df2 = compute_rf_proximity_attention(X, y, None, TimeSeriesSplit(n_splits=3), seed=0, n_aux_trees=5, aux_max_depth=2, k=5)
    assert np.isnan(df2.to_numpy()[:30]).all()


def test_f3_per_class_spectral_query_embedding_is_batch_independent():
    """07-F3: a query row's embedding no longer depends on which other rows are scored with it."""
    from mlframe.feature_engineering.transformer.per_class_spectral import _compute_spectral_for_subset

    rng = np.random.default_rng(0)
    Xs = rng.standard_normal((60, 3)).astype(np.float32)
    Xq = np.vstack([rng.standard_normal((1, 3)), rng.standard_normal((9, 3)) * 8.0]).astype(np.float32)
    alone = _compute_spectral_for_subset(Xs, Xq[:1], n_eigvecs=3, k_graph=6)
    batch = _compute_spectral_for_subset(Xs, Xq, n_eigvecs=3, k_graph=6)
    np.testing.assert_allclose(alone[0], batch[0], rtol=1e-4, atol=1e-5)


def test_f4_nn_oof_target_mean_passes_fold_groups_to_inner_split(monkeypatch):
    """07-F4: Mode A hands the outer fold's train groups to the inner baseline KFold."""
    pytest.importorskip("lightgbm")
    from mlframe.feature_engineering.transformer import ib_baseline_codes, nn_oof_target_mean
    from mlframe.feature_engineering.transformer._utils import BoundSplitter

    seen = []
    orig = ib_baseline_codes._fit_3baselines_two

    def spy(Xt, y_t, Xq, task, seed, groups=None):
        """Record the groups argument and delegate."""
        seen.append(groups)
        return orig(Xt, y_t, Xq, task, seed, groups)

    monkeypatch.setattr(ib_baseline_codes, "_fit_3baselines_two", spy)
    X, y = _xy(90)
    g = np.repeat(np.arange(30), 3)
    nn_oof_target_mean.compute_nn_oof_target_mean_features(X, y, None, BoundSplitter(GroupKFold(3), groups=g), seed=0, k_values=(5,))
    assert seen and all(s is not None and len(s) == 60 for s in seen)


def test_f5_binary_quantile_spread_is_sorted_and_weights_floored(monkeypatch):
    """07-F5: the binary fan is sorted so spread >= 0, and reweighting weights never fall below 1e-3."""
    lgb = pytest.importorskip("lightgbm")
    from mlframe.feature_engineering.transformer.quantile_spread_fan import compute_quantile_spread_fan_features

    state = {"i": 0, "w": []}

    class Fake:
        """Classifier whose probability falls with the call index (gamma=5 model predicts below gamma=0)."""

        def __init__(self, **kw):
            """Take the call index."""
            self.p = 0.9 - 0.3 * state["i"]
            state["i"] += 1

        def fit(self, X, y, sample_weight=None):
            """Record the sample weight."""
            state["w"].append(sample_weight)
            return self

        def predict_proba(self, X):
            """Constant probability."""
            return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])

    monkeypatch.setattr(lgb, "LGBMClassifier", Fake)
    X, _ = _xy(100)
    y = np.zeros(100, dtype=np.float32)
    y[:2] = 1.0
    df = compute_quantile_spread_fan_features(X, y, X[:5], None, seed=0, task="binary")
    assert float(df["qfan_spread"].min()) >= 0.0
    assert float(df["qfan_skew_proxy"].abs().max()) < 1e3
    assert min(float(np.min(w)) for w in state["w"] if w is not None) >= 1e-3 - 1e-9


def test_f6_kmeans_codebook_cluster_id_is_ordered_by_cluster_y_mean():
    """07-F6: cluster ids are canonical ranks by cluster y-mean, so they are comparable across fits."""
    pytest.importorskip("lightgbm")
    from mlframe.feature_engineering.transformer.target_kmeans_codebook import compute_target_kmeans_codebook_features

    X, y = _xy(300, 3, seed=2)
    df = compute_target_kmeans_codebook_features(X, y, X, None, seed=1, n_clusters=6)
    ids = df["tkmc_cluster_id"].to_numpy()
    ym = df["tkmc_cluster_y_mean"].to_numpy()
    order = np.argsort(ids, kind="stable")
    assert (np.diff(ym[order]) >= -1e-6).all()


def test_f7_rff_float_sigma_is_a_bandwidth():
    """07-F7: a float sigma is the kernel bandwidth, so W has std 1/sigma (same meaning as the 'median' path)."""
    from mlframe.feature_engineering.transformer.random_features import _rff_fit_state

    X = np.random.default_rng(0).standard_normal((50, 40))
    st = _rff_fit_state(X, seed=0, n_features=2000, sigma=4.0, standardize=False, column_prefix="r", dtype=np.float32)
    assert abs(float(st.W.std()) - 0.25) < 0.03


def test_f8_zero_crossings_nan_window_is_nan():
    """07-F8: a window containing NaN yields NaN crossings (not a confident 0) for center='mean'."""
    from mlframe.feature_engineering.windowed_shape import rolling_zero_crossings

    v = np.sin(np.arange(40) * 1.3)
    v[20] = np.nan
    out = rolling_zero_crossings(v, np.zeros(40, dtype=np.int64), window_K=5, center="mean")
    assert np.isnan(out[20])
    assert np.isnan(out[24])
    assert np.isfinite(out[30])


def test_f9_integral_above_baseline_default_is_causal_and_group_scope_warns():
    """07-F9: the default baseline never looks at later rows; the whole-group baseline is opt-in and warns."""
    from mlframe.feature_engineering.windowed_shape import rolling_integral_above_baseline

    rng = np.random.default_rng(0)
    v = rng.standard_normal(60)
    g = np.zeros(60, dtype=np.int64)
    base = rolling_integral_above_baseline(v, g, window_K=5)
    v2 = v.copy()
    v2[40:] += 100.0
    changed = rolling_integral_above_baseline(v2, g, window_K=5)
    np.testing.assert_allclose(base[:40], changed[:40])
    with pytest.warns(UserWarning, match="look-ahead"):
        rolling_integral_above_baseline(v, g, window_K=5, baseline_scope="group")


def test_f10_wavelet_denoise_keeps_signal_length():
    """07-F10: denoising an odd-length signal returns the same length."""
    from mlframe.feature_engineering.wavelet_dwt import wavelet_denoise

    x = np.sin(np.linspace(0, 6, 101)) + 0.1 * np.random.default_rng(0).standard_normal(101)
    assert wavelet_denoise(x, "db4", level=2).shape == x.shape


def test_f11_swap_noise_default_rng_is_documented_deterministic():
    """07-F11: without rng the corruption is identical per call, a Generator varies it, and the docstring says so."""
    from mlframe.feature_engineering.transformer.swap_noise import swap_noise_augment

    X = np.random.default_rng(0).standard_normal((50, 4))
    np.testing.assert_array_equal(swap_noise_augment(X), swap_noise_augment(X))
    rng = np.random.default_rng(1)
    assert not np.array_equal(swap_noise_augment(X, rng=rng), swap_noise_augment(X, rng=rng))
    assert "DETERMINISTIC" in (swap_noise_augment.__doc__ or "")


def test_f12_topk_proximity_blocked_matches_single_block(monkeypatch):
    """07-F12: query row blocking gives the same top-k as one dense block, with a bounded block size."""
    import scipy.sparse as sp

    from mlframe.feature_engineering.transformer import rf_proximity as rp

    rng = np.random.default_rng(0)
    bank = sp.csr_matrix((rng.random((40, 30)) > 0.7).astype(np.float32))
    query = sp.csr_matrix((rng.random((17, 30)) > 0.7).astype(np.float32))
    ids_full, sims_full = rp._topk_proximity(query, bank, k=5)
    monkeypatch.setattr(rp, "_TOPK_BLOCK_BYTES", 4 * 40 * 3)  # 3 query rows per block
    ids_blk, sims_blk = rp._topk_proximity(query, bank, k=5)
    np.testing.assert_array_equal(ids_full, ids_blk)
    np.testing.assert_allclose(sims_full, sims_blk)


def test_f13_stacked_attention_mode_b_skips_last_layer_train_oof(monkeypatch):
    """07-F13: in Mode B the last layer's unused train OOF pass is not run."""
    from mlframe.feature_engineering.transformer import stacked_attention as sa

    calls = []
    real = sa.compute_row_attention

    def spy(*a, **kw):
        """Record whether the call is a train OOF (X_query None) and delegate."""
        calls.append(kw.get("X_query") is None)
        return real(*a, **kw)

    monkeypatch.setattr(sa, "compute_row_attention", spy)
    X, y = _xy(80)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = sa.compute_stacked_row_attention(X, y, X[:10], KFold(3), seed=0, n_layers=2, n_heads=2, head_dim=2, k=5)
    assert calls.count(True) == 1
    assert df.shape[0] == 10
