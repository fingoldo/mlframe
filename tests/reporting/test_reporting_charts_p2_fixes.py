"""Regression tests for audit batch p2-batch-11 (findings 37-F2..F5 and 38-F1..F13 of the reporting package)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlframe.reporting.spec import FigureSpec, HeatmapPanelSpec, HistogramPanelSpec, LinePanelSpec


def test_shared_pool_key_reuse_with_other_shape_keeps_old_segment_reachable() -> None:
    """37-F2: re-sharing an explicit key with another shape must not orphan or corrupt the first segment."""
    from mlframe.reporting._shared_arrays import SharedArrayPool

    pool = SharedArrayPool()
    try:
        d1 = pool.share(np.arange(4.0), key=("m", "val"))
        d2 = pool.share(np.arange(6.0), key=("m", "val"))
        assert d1.name != d2.name
        pool.release(d1)  # must unlink ONLY the first segment
        assert bool(np.array_equal(pool.owner_view(d2), np.arange(6.0)))
        assert len(pool._entries) == 1
    finally:
        pool.close()
    assert len(pool._entries) == 0


def test_calibration_drift_ignores_nan_labels_and_scores() -> None:
    """37-F3: rows with a non-finite label or score are dropped, not cast to INT64_MIN."""
    from mlframe.reporting.charts.calibration_drift import calibration_drift

    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n).astype(np.float64)
    s = rng.random(n)
    t = np.arange(n)
    clean = calibration_drift(y, s, t, n_windows=4)
    y_dirty = np.concatenate([y, [np.nan, np.nan]])
    s_dirty = np.concatenate([s, [0.5, np.nan]])
    t_dirty = np.concatenate([t, [n, n + 1]])
    dirty = calibration_drift(y_dirty, s_dirty, t_dirty, n_windows=4)
    assert bool(np.allclose(clean.window_ece, dirty.window_ece, equal_nan=True))
    assert int(dirty.window_counts.sum()) == n


def test_headless_fairness_verdict_uses_noise_floor() -> None:
    """37-F4: the headless disparity verdict grades the gap against the null-ECE floor, like the figure."""
    from mlframe.reporting.charts.fairness_calibration import _gap_traffic_light, compute_subgroup_ece_disparity, null_ece_scale

    rng = np.random.default_rng(1)
    n_big, n_small = 4000, 40
    s = np.concatenate([rng.random(n_big), rng.random(n_small)])
    y = (rng.random(s.size) < s).astype(float)
    g = np.array(["big"] * n_big + ["small"] * n_small)
    res = compute_subgroup_ece_disparity(y, s, g)
    floor = null_ece_scale(n_small, float(y.mean()), 10)
    assert res["traffic_light"] == _gap_traffic_light(float(res["gap"]), floor)  # type: ignore[arg-type]
    assert float(res["gap"]) < floor  # type: ignore[arg-type]
    assert res["traffic_light"] != "red"


def test_classrate_panel_survives_nan_labels() -> None:
    """37-F5: a NaN class label no longer raises KeyError in the per-split class-rate panel."""
    from mlframe.reporting.charts._error_analysis_splits import target_dist_overlay

    spec = target_dist_overlay(
        {"train": np.array([0, 1, np.nan, 1.0]), "val": np.array([0, 1, 1, np.nan])},
        task="classification",
    )
    assert isinstance(spec, FigureSpec)


def test_bounded_sample_keeps_worst_finite_rows_not_nan_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """38-F1: NaN-error rows must not take the forced extreme slots of the diagnostic subsample."""
    from mlframe.reporting import diagnostics_dispatch as dd

    monkeypatch.setattr(dd, "DIAG_ROW_CAP", 50)
    n = 400
    yt = np.zeros(n)
    yp = np.full(n, 0.01)
    yp[:100] = np.nan
    worst = np.array([150, 200, 250, 300, 350])
    yp[worst] = 100.0 + np.arange(5)
    df = pd.DataFrame({"a": np.arange(n, dtype=float)})
    _loss, sample_idx, _sub, _names, _dense = dd._prepared_error_inputs(df, yt, yp, "regression", 0, n, None)
    assert set(worst.tolist()) <= set(np.asarray(sample_idx).tolist())


def test_top_k_accuracy_ignores_nan_true_class_rows() -> None:
    """38-F2: rows whose true-class probability is NaN are not counted as correct at every k."""
    from mlframe.reporting.charts.multiclass import _top_k_acc_panel

    proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [np.nan, 0.5, 0.5], [0.2, 0.2, 0.6]])
    y = np.array([0, 2, 0, 2])
    panel = _top_k_acc_panel(y, proba, [0, 1, 2])
    acc1 = float(np.asarray(panel.y)[0])
    assert acc1 == pytest.approx(2.0 / 3.0)  # rows 0 and 3 correct, row 1 wrong, the NaN row excluded


def test_prediction_stability_excludes_rows_with_under_two_finite_members() -> None:
    """38-F3: rows with fewer than 2 finite members get NaN spread and leave every summary."""
    from mlframe.reporting.charts.prediction_stability import compute_prediction_stability

    rng = np.random.default_rng(0)
    mat = rng.normal(size=(100, 4))
    mat[:30, 1:] = np.nan  # one finite member
    mat[30:40, :] = np.nan  # none
    res = compute_prediction_stability(mat)
    assert int(np.isnan(res.spread_std[:40]).sum()) == 40
    assert res.n_excluded == 40
    full = compute_prediction_stability(mat[40:])
    assert res.mean_spread == pytest.approx(full.mean_spread)
    assert res.agreement == pytest.approx(full.agreement)


def test_fan_chart_drops_nonfinite_rows() -> None:
    """38-F4: one NaN prediction or target no longer turns its bucket into NaN."""
    from mlframe.reporting.charts.quantile import _fan_chart_panel

    rng = np.random.default_rng(0)
    n = 400
    y = rng.normal(size=n)
    P = np.sort(rng.normal(size=(n, 3)), axis=1)
    P[5, 1] = np.nan
    y[7] = np.nan
    panel = _fan_chart_panel(y, P, [0.1, 0.5, 0.9])
    assert all(bool(np.isfinite(np.asarray(s)).all()) for s in panel.y)
    assert "dropped" in panel.title


class _CatModel:
    """Fake regressor over a frame whose first column is categorical."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return the category codes of the first column plus the second column."""
        return np.asarray(X.iloc[:, 0].cat.codes, dtype=float) + np.asarray(X.iloc[:, 1], dtype=float)


def test_pdp_support_note_skipped_for_categorical_feature() -> None:
    """38-F5: no grid-support note (computed in the wrong coordinate system) for a categorical feature."""
    from mlframe.reporting.charts.pdp_ice import compute_pdp, pdp_2d_support_counts, pdp_panel

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"c": pd.Categorical(rng.choice(["b", "a", "c"], 200), categories=["b", "a", "c"]), "x": rng.normal(size=200)})
    res = compute_pdp(_CatModel(), X, "c", sample=50)
    assert res["is_categorical"] is True
    assert "grid support" not in pdp_panel(_CatModel(), X, "c", sample=50).title
    assert pdp_2d_support_counts(X, 0, 1, np.arange(3.0), np.arange(3.0), (True, False)) is None


def test_plotly_line_asinh_axes_are_transformed() -> None:
    """38-F6: the plotly backend plots arcsinh-transformed data and labels the ticks with the original values."""
    from mlframe.reporting.renderers.plotly import PlotlyRenderer

    x = np.arange(6.0)
    y = np.array([0.0, 1.0, 10.0, 100.0, 1000.0, 10000.0])
    panel = LinePanelSpec(x=x, y=y, yscale="asinh", xlabel="x", ylabel="y")
    fig = PlotlyRenderer().render(FigureSpec(suptitle="", panels=((panel,),), figsize=(6.0, 4.0)))
    ty = np.asarray(fig.data[0].y, dtype=float)
    assert float(ty.max()) < 20.0  # transformed, not the raw 1e4
    assert "1000" in list(fig.layout.yaxis.ticktext)


def test_plotly_histogram_asinh_bars_are_transformed() -> None:
    """38-F6: asinh histogram bars sit between their transformed edges with uneven widths."""
    from mlframe.reporting.renderers.plotly import PlotlyRenderer

    centers = np.array([0.5, 1.5, 10.0, 100.0])
    widths = np.array([1.0, 1.0, 10.0, 100.0])
    panel = HistogramPanelSpec(
        values=np.array([5.0, 3.0, 2.0, 1.0]),
        bin_centers=centers,
        bin_width=widths,
        xscale="asinh",
        xscale_linear_width=1.0,
    )
    fig = PlotlyRenderer().render(FigureSpec(suptitle="", panels=((panel,),), figsize=(6.0, 4.0)))
    bar = fig.data[0]
    assert float(np.max(np.asarray(bar.x, dtype=float))) < 10.0  # transformed, not the raw 100
    assert "100" in list(fig.layout.xaxis.ticktext)


def test_plotly_heatmap_duplicate_labels_stay_distinct_categories() -> None:
    """38-F7: duplicate heatmap labels become distinct category keys so cells do not merge."""
    from mlframe.reporting.renderers._plotly_heatmap import uniquify_labels
    from mlframe.reporting.renderers.plotly import PlotlyRenderer

    labs = ("1.1e+03", "1.1e+03", "1.1e+03", "2")
    uniq = uniquify_labels(labs)
    assert len(set(uniq)) == 4 and [u.rstrip("​") for u in uniq] == list(labs)
    panel = HeatmapPanelSpec(matrix=np.arange(16.0).reshape(4, 4), row_labels=labs, col_labels=labs)
    fig = PlotlyRenderer().render(FigureSpec(suptitle="", panels=((panel,),), figsize=(6.0, 4.0)))
    assert len(set(fig.data[0].x)) == 4 and len(set(fig.data[0].y)) == 4


def test_heatmap_trend_fit_is_memoised_across_renders(monkeypatch: pytest.MonkeyPatch) -> None:
    """38-F8: the trend fit runs once for repeated renders of the same spec (identity-keyed memo is hit)."""
    from mlframe.reporting.renderers import _trend
    from mlframe.reporting.renderers.plotly import PlotlyRenderer

    calls: list = []
    real = _trend._fit_endpoints_uncached

    def counting(x, y, method):  # type: ignore[no-untyped-def]
        """Count uncached fits."""
        calls.append(1)
        return real(x, y, method)

    monkeypatch.setattr(_trend, "_fit_endpoints_uncached", counting)
    rng = np.random.default_rng(0)
    xs = rng.normal(size=200)
    ys = xs + rng.normal(scale=0.1, size=200)
    labs = tuple(f"{i}" for i in range(5))
    panel = HeatmapPanelSpec(matrix=rng.random((5, 5)), row_labels=labs, col_labels=labs, trend_line="huber", trend_xy=(xs, ys))
    spec = FigureSpec(suptitle="", panels=((panel,),), figsize=(6.0, 4.0))
    PlotlyRenderer().render(spec)
    PlotlyRenderer().render(spec)
    assert len(calls) == 1


class _CountingModel:
    """Fake model recording how many rows it was asked to score."""

    def __init__(self) -> None:
        """Start with an empty call log."""
        self.rows: list = []

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return a row-wise score and log the batch size."""
        self.rows.append(len(X))
        return np.asarray(X)[:, 0].astype(float)


def test_score_proxy_pool_is_bounded() -> None:
    """38-F9: the interaction subsample scores a bounded pool, not all n rows."""
    from mlframe.reporting.charts.shap_panels import _SCORE_PROXY_POOL_FACTOR, _pooled_score_proxy

    n, cap = 20_000, 20
    model = _CountingModel()
    pool, proxy = _pooled_score_proxy(model, np.random.default_rng(0).normal(size=(n, 3)), n, cap, 0)
    assert max(model.rows) == cap * _SCORE_PROXY_POOL_FACTOR == pool.size
    assert proxy is not None and proxy.shape[0] == pool.size


def test_shap_interaction_does_not_densify_whole_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """38-F10: interaction / per-instance SHAP read only the shape; no whole-frame float coercion."""
    pytest.importorskip("shap")
    from mlframe.reporting.charts import shap_interactions as si, shap_panels as sp, shap_per_instance as spi

    def boom(*a, **k):  # type: ignore[no-untyped-def]
        """Fail if the whole frame is densified."""
        raise AssertionError("whole-frame float coercion")

    monkeypatch.setattr(sp, "_coerce_float_2d", boom)
    X = pd.DataFrame({"a": ["x", "y", "x"], "b": [1.0, 2.0, 3.0]})
    assert si.shap_interaction_summary(_CountingModel(), X).skipped
    assert spi.shap_worst_errors_explanation(_CountingModel(), X, np.zeros(3), np.zeros(3)).skipped


class _EmbeddingCatBoost:
    """Fake tree model that reports CatBoost embedding features."""

    _is_tree = True

    def get_embedding_feature_indices(self) -> list:
        """Report one embedding feature."""
        return [0]


def test_shap_interaction_and_per_instance_skip_catboost_embeddings() -> None:
    """38-F11: both diagnostics skip a CatBoost model with embedding features instead of risking the native crash."""
    pytest.importorskip("shap")
    from mlframe.reporting.charts import shap_interactions as si, shap_per_instance as spi

    X = pd.DataFrame({"a": np.arange(5.0), "b": np.arange(5.0)})
    r1 = si.shap_interaction_summary(_EmbeddingCatBoost(), X)
    assert r1.skipped and "embedding" in r1.skipped
    r2 = spi.shap_worst_errors_explanation(_EmbeddingCatBoost(), X, np.zeros(5), np.ones(5))
    assert r2.skipped and "embedding" in r2.skipped


def test_spectral_layout_refuses_oversized_dense_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """38-F12: when the sparse solver fails, a graph above the dense cap is refused instead of allocating n x n."""
    import scipy.sparse.linalg as ssl
    from mlframe.reporting.charts import spectral_embedding as se

    n = 600
    edges = np.stack([np.arange(n), (np.arange(n) + 1) % n], axis=1)

    def failing(*a, **k):  # type: ignore[no-untyped-def]
        """Simulate ARPACK non-convergence."""
        raise ssl.ArpackNoConvergence("x", np.array([]), np.array([]))

    monkeypatch.setattr(ssl, "eigsh", failing)
    monkeypatch.setattr(se, "_DENSE_FALLBACK_MAX_NODES", 100)
    with pytest.raises(ValueError, match="subsample"):
        se.spectral_layout(n, edges)


def test_spectral_layout_sparse_path_converges_on_ring() -> None:
    """38-F12: the shift-invert sparse path returns the Laplacian's smallest eigenpairs for a large ring."""
    from mlframe.reporting.charts import spectral_embedding as se

    n = 800
    edges = np.stack([np.arange(n), (np.arange(n) + 1) % n], axis=1)
    vals, vecs = se._laplacian_smallest_eigenvectors(n, edges, k=3)
    assert abs(float(vals[0])) < 1e-6 and vecs.shape == (n, 3)


def test_training_curve_optimum_for_parametrised_higher_is_better_metric() -> None:
    """38-F13: 'AUC:type=Mean' is recognised as higher-is-better, so the star marks the highest val value."""
    from mlframe.reporting.charts.training_curve import compose_training_curve_figure

    val = [0.6, 0.7, 0.93, 0.9]
    spec = compose_training_curve_figure({"AUC:type=Mean": {"train": [0.7, 0.8, 0.9, 0.95], "val": val}})
    panel = spec.panels[0][0]
    assert panel.point_markers is not None and panel.point_markers[0][0] == 2.0
