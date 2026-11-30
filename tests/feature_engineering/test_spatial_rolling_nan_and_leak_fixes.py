"""Regression tests for audit 2026-11-30 batch p2-batch-04 (feature_engineering findings 05-F3 .. 05-F25)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_engineering import spatial


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F3 radius_aggregate self exclusion
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f3_radius_aggregate_excludes_self_when_query_is_ref() -> None:
    """With q is ref, a row's own label/count must not enter its ball."""
    coords = np.zeros((3, 2))
    labels = np.array([10.0, 20.0, 30.0])
    res = spatial.radius_aggregate(coords, coords, labels, radius=1.0, min_count=1)
    assert res["n_within_r"].tolist() == [2.0, 2.0, 2.0]
    np.testing.assert_allclose(res["mean_within_r"], [25.0, 20.0, 15.0])
    other = spatial.radius_aggregate(coords.copy(), coords, labels, radius=1.0, min_count=1)
    assert other["n_within_r"].tolist() == [3.0, 3.0, 3.0]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F4 group filter must not let same-group rows fill the ring
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _dense_group_panel() -> tuple:
    """Rows 0..39 in one dense group A, 5 other-group rows B; queries are group-A rows."""
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(45, 2))
    labels = np.concatenate([np.full(40, 100.0), np.arange(5, dtype=float)])
    groups = np.array(["A"] * 40 + ["B"] * 5)
    return ref, labels, groups


def test_f4_group_filtered_features_never_use_same_group_labels() -> None:
    """k=3 asks for 3 different-group neighbours; the window k*4+1=13 holds only same-group rows for some queries -> NaN, not label 100."""
    ref, labels, groups = _dense_group_panel()
    q, qg = ref[:40], groups[:40]
    kw = dict(k=3, q_group_ids=qg, ref_group_ids=groups)
    idw = spatial.inverse_distance_weighted_aggregate(q, ref, labels, **kw)["idw"]
    assert np.all(np.isnan(idw) | (idw < 100.0))
    disp = spatial.knn_label_dispersion_features(q, ref, labels, **kw)
    assert np.isnan(disp["local_label_entropy"]).any()
    grad = spatial.knn_gradient_features(q, ref, labels, k=3, q_group_ids=qg, ref_group_ids=groups)
    assert np.isnan(grad["grad_norm"]).any()
    dens = spatial.local_density_features(q, ref, k=3, q_group_ids=qg, ref_group_ids=groups)
    assert np.isnan(dens["dist_to_kth"]).any()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F5 / 05-F6 rolling mean with non-finite values
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f5_per_group_rolling_mean_nan_window_is_nan() -> None:
    """A window holding a NaN is NaN for mean (like std), not a biased zero-filled mean; clean windows are exact."""
    from mlframe.feature_engineering.grouped import per_group_rolling_reduce

    vals = np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0])
    g = np.zeros(6, dtype=int)
    res = per_group_rolling_reduce(vals, g, 3, "mean")
    assert np.isnan(res[:4]).all()
    np.testing.assert_allclose(res[4:], [4.0, 5.0])


@pytest.mark.parametrize("compensated", [True, False])
def test_f6_rolling_moving_average_recovers_after_nan(compensated: bool) -> None:
    """One NaN poisons only the windows that contain it."""
    from mlframe.feature_engineering.numerical import rolling_moving_average

    res = rolling_moving_average(np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0]), 2, compensated=compensated)
    assert np.isnan(res[1:3]).all()
    np.testing.assert_allclose([res[0], res[3], res[4], res[5]], [1.5, 4.5, 5.5, 6.5])


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F7 causal adaptive alpha / 05-F8 non-finite handling
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f7_adaptive_ewma_is_causal() -> None:
    """Appending future rows (a regime change) must not change earlier adaptive EWMA values."""
    from mlframe.feature_engineering.ewma_multi_alpha_features import ewma_multi_alpha_features

    rng = np.random.default_rng(1)
    head = rng.normal(size=60)
    tail = 50.0 + rng.normal(size=60)
    grid = [0.05, 0.9]
    short = ewma_multi_alpha_features(head, np.zeros(60, dtype=int), alphas=[0.5], adaptive_alpha_grid=grid)
    full = ewma_multi_alpha_features(np.concatenate([head, tail]), np.zeros(120, dtype=int), alphas=[0.5], adaptive_alpha_grid=grid)
    np.testing.assert_array_equal(short["ewma_adaptive"], full["ewma_adaptive"][:60])
    np.testing.assert_array_equal(short["ewma_adaptive_alpha"], full["ewma_adaptive_alpha"][:60])


def test_f8_ewma_carries_previous_value_through_nan() -> None:
    """A missing observation in a constant series must not drag the EWMA toward 0 (stationarity and multi-alpha)."""
    from mlframe.feature_engineering.ewma_multi_alpha_features import ewma_multi_alpha_features
    from mlframe.feature_engineering.stationarity import ewma_residual

    x = np.full(10, 100.0)
    x[4] = np.nan
    res = ewma_residual(x, half_life=2.0)
    assert np.isnan(res[4])
    np.testing.assert_allclose(np.delete(res, 4), 0.0, atol=1e-9)
    feat = ewma_multi_alpha_features(x, np.zeros(10, dtype=int), alphas=[0.5])["ewma_alpha_0.5"]
    np.testing.assert_allclose(feat, 100.0)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F9 causal min_dwell
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f9_min_dwell_is_causal() -> None:
    """Whether a run is flicker must not change earlier rows' features when later rows arrive."""
    from mlframe.feature_engineering.state_history import last_k_distinct_states_with_durations

    codes = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 2])
    g = np.zeros(len(codes), dtype=int)
    full = last_k_distinct_states_with_durations(codes, g, k=3, min_dwell_duration=2)
    for cut in range(3, len(codes)):
        part = last_k_distinct_states_with_durations(codes[:cut], g[:cut], k=3, min_dwell_duration=2)
        for key in full:
            np.testing.assert_array_equal(part[key], full[key][:cut])
    c2 = np.array([0, 0, 0, 1, 1, 0, 0, 0])
    g2 = np.zeros(8, dtype=int)
    legacy_full = last_k_distinct_states_with_durations(c2, g2, k=3, min_dwell_duration=2, causal_dwell=False)
    legacy_part = last_k_distinct_states_with_durations(c2[:4], g2[:4], k=3, min_dwell_duration=2, causal_dwell=False)
    assert any(not np.array_equal(legacy_part[k], legacy_full[k][:4], equal_nan=True) for k in legacy_full)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F10 / 05-F11 multi_window_aggregate
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f10_empty_window_is_not_flagged_for_repair() -> None:
    """upper == lower exactly (empty window) must stay on the fast path."""
    import importlib

    mwa = importlib.import_module("mlframe.feature_engineering.multi_window_aggregate")

    upper = np.array([5.0, 5.0, 100.0])
    lower = np.array([5.0, 5.0, 99.0])
    calls: list = []
    orig = mwa._direct_window_agg

    def spy(*a, **k):  # type: ignore[no-untyped-def]
        """Record the rows asked to be repaired."""
        calls.append(np.asarray(k["rows"]).copy())
        return orig(*a, **k)

    mwa._direct_window_agg = spy  # type: ignore[assignment]
    try:
        hist = pd.DataFrame({"e": [1], "t": [0.0], "v": [1.0]})
        q = pd.DataFrame({"e": [1, 1, 1], "t": [1.0, 1.0, 1.0]})
        mwa._cancellation_safe_diff(upper, lower, hist, "e", "t", q, "t", 1.0, "v", "sum", known_empty=np.array([True, True, False]))
    finally:
        mwa._direct_window_agg = orig  # type: ignore[assignment]
    assert not calls or not calls[0][:2].any()


def test_f11_direct_window_reductions_skip_nan() -> None:
    """The repair path's reductions agree with the NaN-skipping additive path."""
    from mlframe.feature_engineering.multi_window_aggregate import _DIRECT_AGG_REDUCTIONS as R

    w = np.array([1.0, np.nan, 3.0])
    assert R["sum"](w) == 4.0 and R["count"](w) == 2.0 and R["min"](w) == 1.0 and R["mean"](w) == 2.0
    assert R["count"](np.array([np.nan])) == 0.0 and np.isnan(R["min"](np.array([np.nan])))
    assert np.isnan(R["std"](np.array([1.0, np.nan])))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F12 magnitude weights
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f12_robust_weight_one_nan_does_not_poison_column() -> None:
    """One NaN in a column must not turn every row's weight NaN in robust mode."""
    from mlframe.feature_engineering.magnitude_sample_weight import magnitude_sample_weight

    y = np.arange(20, dtype=float).reshape(10, 2)
    y[3, 1] = np.nan
    w = magnitude_sample_weight(y, robust=True)
    assert np.isnan(w).sum() == 1 and np.isnan(w[3])


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F13 splitting stats with <= 1 finite value
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f13_compute_splitting_stats_nan_position_does_not_crash() -> None:
    """A NaN minr/maxr position (window with <=1 finite value) yields NaN split features, not ValueError."""
    from mlframe.feature_engineering.timeseries import compute_splitting_stats

    window = pd.DataFrame({"a": [1.0], "b": [2.0]})
    row: list = []
    names: list = []
    compute_splitting_stats(window, "ds", {"a": ["b"]}, "a", ["minr", "maxr"], [np.nan, np.nan], row, names, True)
    assert len(row) == 2 and np.isnan(row).all() and len(names) == 2


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F14 gaussian fuzzy partition far outliers
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f14_gaussian_partition_rows_sum_to_one_for_outliers() -> None:
    """Far outliers keep sum_j mu_j = 1 (nearest centre weight 1)."""
    from mlframe.feature_engineering.fuzzy_features import fuzzy_partition_fit, fuzzy_partition_transform

    x = np.random.default_rng(0).normal(size=500)
    recipe = fuzzy_partition_fit(x, n_sets=5, kind="gaussian")
    out = np.asarray(fuzzy_partition_transform(np.array([100.0, -100.0, 0.0]), recipe))
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
    assert out[0].argmax() == out.shape[1] - 1 and out[1].argmax() == 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F15 gaussian NW windowed == full scan
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f15_gaussian_nadaraya_watson_matches_full_scan() -> None:
    """The +-40h window is exact for the gaussian kernel."""
    from mlframe.feature_engineering.nadaraya_watson import nadaraya_watson_smooth

    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 1000, size=400))
    y = np.sin(x / 50.0) + rng.normal(scale=0.1, size=400)
    h = 3.0
    got = nadaraya_watson_smooth(x, y, bandwidth=h)
    u = (x[:, None] - x[None, :]) / h
    k = np.exp(-0.5 * u * u)
    ref = (k * y[None, :]).sum(axis=1) / k.sum(axis=1)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F16 nearest_past_join string columns in the fallback chain
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f16_fallback_chain_keeps_string_dtype() -> None:
    """Attaching a string column through fallback_by_chain neither raises nor warns."""
    from mlframe.feature_engineering.nearest_past_join import nearest_past_join

    left = pd.DataFrame({"ts": [5, 6], "k": ["a", "b"]})
    right = pd.DataFrame({"ts": [1, 2], "k": ["a", "a"], "lab": ["x", "y"], "num": [1, 2]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = nearest_past_join(left, right, "ts", by=["k"], fallback_by_chain=[None])
    assert out["lab"].tolist()[0] == "y" and out["lab"].tolist()[1] == "y"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F17 latent_interaction_svd decay anchor
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f17_transform_uses_fit_time_reference() -> None:
    """A later batch must be decayed relative to the TRAINING max time, not its own."""
    from mlframe.feature_engineering.latent_interaction_svd import latent_interaction_features

    rng = np.random.default_rng(0)
    ev = pd.DataFrame({"u": rng.integers(0, 8, 200), "i": rng.integers(0, 6, 200), "t": rng.uniform(0, 10, 200)})
    _, _, fitted = latent_interaction_features(ev, "u", "i", time_col="t", time_decay_half_life=5.0, n_components=3, return_fitted=True, use_tfidf=False)
    assert fitted.reference_time == pytest.approx(float(ev["t"].max()))
    late = ev.assign(t=ev["t"] + 30.0)
    default = fitted.transform_new_entities(late, time_col="t", time_decay_half_life=5.0)
    explicit = fitted.transform_new_entities(late, time_col="t", time_decay_half_life=5.0, reference_time=fitted.reference_time)
    pd.testing.assert_frame_equal(default, explicit)
    own_anchor = fitted.transform_new_entities(late, time_col="t", time_decay_half_life=5.0, reference_time=float(late["t"].max()))
    assert not np.allclose(default.filter(like="svd_").to_numpy(), own_anchor.filter(like="svd_").to_numpy())


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F18 directed graph clustering
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f18_directed_clustering_ignores_reciprocal_duplicates() -> None:
    """A mutual-follow triangle has clustering 1 (not >1 from parallel edges)."""
    from mlframe.feature_engineering.graph_features import graph_structural_features

    edges = np.array([[0, 1], [1, 0], [1, 2], [2, 1], [0, 2], [2, 0]])
    res = graph_structural_features(3, edges, directed=True)
    np.testing.assert_allclose(res["clustering"], 1.0)
    np.testing.assert_allclose(res["triangles"], 1.0)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F19 financial TA fill restricted to created columns
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f19_ta_indicators_keep_caller_nulls() -> None:
    """Caller columns with legitimate nulls must stay null after add_ohlcv_ta_indicators."""
    pl = pytest.importorskip("polars")
    pytest.importorskip("polars_talib")
    from mlframe.feature_engineering import financial

    n = 40
    rng = np.random.default_rng(0)
    close = 100 + np.cumsum(rng.normal(size=n))
    df = pl.DataFrame(
        {
            "ticker": ["A"] * n,
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": np.full(n, 1000.0),
            "label": [None if i % 5 == 0 else float(i) for i in range(n)],
        }
    )
    try:
        out = financial.add_ohlcv_ta_indicators(df, market_action_prefixes=[""], ta_windows=[5], fss_rolling_windows=[(3, 6, 2)], cast_f64_to_f32=False)
    except Exception as exc:  # pragma: no cover - environment-specific TA backend failure
        pytest.skip(f"TA backend unavailable: {exc}")
    assert out["label"].null_count() == df["label"].null_count()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F20 sentinel fit step
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f20_fit_sentinel_map_gives_consistent_serving_counts() -> None:
    """A map fitted on train gives a one-row serving frame the same sentinel; auto-detect on it finds none."""
    from mlframe.feature_engineering.sentinel_missing_count import add_sentinel_missing_count_feature, fit_sentinel_map

    rng = np.random.default_rng(0)
    train = pd.DataFrame({"c": np.concatenate([np.full(300, -1), rng.integers(0, 50, 700)])})
    smap = fit_sentinel_map(train, sentinel=-999)
    assert smap["c"] == -1
    one = pd.DataFrame({"c": [-1]})
    assert add_sentinel_missing_count_feature(one, per_column_sentinels=smap)["sentinel_missing_count"].iloc[0] == 1
    with pytest.warns(UserWarning, match="auto-detected"):
        auto = add_sentinel_missing_count_feature(one, auto_detect_sentinels=True)
    assert auto["sentinel_missing_count"].iloc[0] == 0


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F21 shared_attribute_edges vectorised == reference
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _reference_shared_edges(codes: np.ndarray, t: np.ndarray | None, k: int | None) -> list:
    """Loop reference of the pre-vectorisation implementation."""
    out = []
    for c in np.unique(codes):
        members = np.flatnonzero(codes == c)
        if members.size < 2:
            continue
        mem = members if t is None else members[np.argsort(t[members], kind="stable")]
        for pos in range(mem.size):
            if t is not None:
                cut = np.searchsorted(t[mem], t[mem][pos], side="left")
                lo = 0 if k is None else max(0, cut - k)
                partners = mem[lo:cut]
            else:
                hi = mem.size if k is None else min(mem.size, pos + 1 + k)
                partners = mem[pos + 1 : hi]
            out.extend((int(mem[pos]), int(p)) for p in partners)
    return out


@pytest.mark.parametrize("with_time", [False, True])
@pytest.mark.parametrize("k", [None, 2])
def test_f21_shared_attribute_edges_matches_reference(with_time: bool, k: int | None) -> None:
    """Vectorised construction yields exactly the loop implementation's edge set (and order)."""
    from mlframe.feature_engineering.graph_construction import shared_attribute_edges

    rng = np.random.default_rng(3)
    codes = rng.integers(0, 4, 60)
    t = rng.integers(0, 10, 60).astype(float) if with_time else None
    got = shared_attribute_edges(codes, timestamp=t, max_neighbours=k)
    assert [tuple(map(int, e)) for e in got] == _reference_shared_edges(codes, t, k)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F22 entity_inter_event expanding stats
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f22_expanding_stats_match_naive_and_handle_inf() -> None:
    """Fenwick median/mean/std equal the prefix recomputation; windowed kernels ignore inf like the numpy fallback."""
    from mlframe.feature_engineering import entity_inter_event as eie

    rng = np.random.default_rng(0)
    vals = rng.normal(size=50)
    vals[7] = np.nan
    vals[20] = np.inf
    groups = np.repeat([0, 1], 25)
    mean, std, med = eie._broadcast_group_stats(vals, groups, causal=True)
    for g in (0, 1):
        seg = vals[groups == g]
        for i in range(seg.size):
            fin = seg[: i + 1][np.isfinite(seg[: i + 1])]
            if fin.size == 0:
                continue
            idx = np.flatnonzero(groups == g)[i]
            assert mean[idx] == pytest.approx(fin.mean()) and std[idx] == pytest.approx(fin.std()) and med[idx] == pytest.approx(np.median(fin))
    w_mean, w_std = eie._windowed_group_stats(vals, np.arange(50.0), groups, window_size=5)
    assert np.isfinite(w_mean).all() and np.isfinite(w_std).all()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F23 entity_diff_features shared segmentation
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f23_source_index_matches_per_group_shift() -> None:
    """The shared gather index reproduces per_group_shift for lags, leads and zero."""
    from mlframe.feature_engineering.grouped import per_group_shift, per_group_shift_source_index

    rng = np.random.default_rng(0)
    g = rng.integers(0, 5, 40)
    v = rng.normal(size=40)
    for n in (1, 2, -1, 0):
        src = per_group_shift_source_index(g, n)
        np.testing.assert_array_equal(np.where(src >= 0, v[np.maximum(src, 0)], np.nan), per_group_shift(v, g, n))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F24 chunked spectral windows
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f24_spectral_features_identical_across_chunk_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunking the windows (incl. the flux overlap row) must not change results."""
    from mlframe.feature_engineering import spectral

    rng = np.random.default_rng(0)
    v = rng.normal(size=120)
    g = np.repeat([0, 1], 60)
    fns = [
        spectral.rolling_spectral_centroid,
        spectral.rolling_spectral_bandwidth,
        spectral.rolling_spectral_rolloff,
        spectral.rolling_spectral_flatness,
        spectral.rolling_spectral_flux,
        spectral.rolling_periodicity_score,
    ]
    base = [fn(v, g, window_K=16) for fn in fns]
    monkeypatch.setattr(spectral, "_SPEC_CHUNK_WINDOWS", 7)
    for fn, ref in zip(fns, base):
        np.testing.assert_allclose(fn(v, g, window_K=16), ref, equal_nan=True, rtol=1e-12)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 05-F25 decomposition bank fitted object
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_f25_fitted_bank_projects_test_rows_in_train_basis() -> None:
    """transform() on the train frame reproduces the fit-time bank; test rows land in the same coordinates."""
    from mlframe.feature_engineering.multi_decomposition_bank import fit_multi_decomposition_bank, multi_decomposition_feature_bank

    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(80, 6)), columns=list("abcdef"))
    df.iloc[3, 2] = np.nan
    bank, fitted = fit_multi_decomposition_bank(df, n_components=3, methods=("pca", "svd", "grp"))
    pd.testing.assert_frame_equal(bank, multi_decomposition_feature_bank(df, n_components=3, methods=("pca", "svd", "grp")))
    np.testing.assert_allclose(fitted.transform(df).to_numpy(), bank.to_numpy(), atol=1e-8)
    test_proj = fitted.transform(df.iloc[:5])
    assert list(test_proj.columns) == list(bank.columns)
    np.testing.assert_allclose(test_proj.to_numpy(), bank.iloc[:5].to_numpy(), atol=1e-8)


def test_f10_empty_windows_skip_repair_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """Short horizon over older history: every window is empty, so no row may enter the per-row repair loop."""
    import importlib

    mwa = importlib.import_module("mlframe.feature_engineering.multi_window_aggregate")
    repaired: list = []
    orig = mwa._direct_window_agg

    def spy(*a, **k):  # type: ignore[no-untyped-def]
        """Count the rows sent through the repair loop."""
        if k.get("rows") is not None:
            repaired.append(int(np.asarray(k["rows"]).sum()))
        return orig(*a, **k)

    monkeypatch.setattr(mwa, "_direct_window_agg", spy)
    hist = pd.DataFrame({"entity": ["a"] * 5, "t": [0.0, 1.0, 2.0, 3.0, 4.0], "amount": [5.0] * 5})
    query = pd.DataFrame({"entity": ["a"] * 3, "as_of": [100.0, 200.0, 300.0]})
    res = mwa.multi_window_aggregate(
        hist, entity_col="entity", time_col="t", as_of=query, agg_funcs={"amount": ["sum", "count", "mean"]}, lookback_horizons=[1]
    )
    assert sum(repaired) == 0
    assert (res["amount_sum_last_1"] == 0.0).all() and (res["amount_count_last_1"] == 0.0).all()
