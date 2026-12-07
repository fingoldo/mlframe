"""Tests for PDP / ICE diagnostics (reporting/charts/pdp_ice.py).

Each diagnostic ships: a unit test (shape / panel content), a biz_value test (a synthetic where the diagnostic MUST
show a known verdict -- monotone PDP for a monotone dependence, flat PDP for an ignored feature -- asserted with a
quantitative threshold), and a cProfile pass at a production-ish shape (n>=1e6 rows subsampled to 2000) with the
conclusion documented inline.
"""

from __future__ import annotations

import cProfile
import io
import pstats

import numpy as np
import pytest

from mlframe.reporting.charts import pdp_ice
from mlframe.reporting.spec import (
    AnnotationPanelSpec,
    FigureSpec,
    HeatmapPanelSpec,
    LinePanelSpec,
)


class _LinearModel:
    """Deterministic linear scorer: predict = X @ w. No fit; weights fixed so PDP slope is exactly w[feature]."""

    def __init__(self, w):
        """Helper: Init  ."""
        self.w = np.asarray(w, dtype=np.float64)

    def predict(self, X):
        """Predict."""
        return np.asarray(X, dtype=np.float64) @ self.w


class _StepProbaModel:
    """Binary classifier whose P(y=1) is a logistic of feature 0 only (monotone increasing in f0)."""

    def __init__(self, k=3.0):
        """Helper: Init  ."""
        self.k = k

    def predict_proba(self, X):
        """Predict proba."""
        z = self.k * np.asarray(X, dtype=np.float64)[:, 0]
        p1 = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        """Predict."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --------------------------------------------------------------------------- compute_pdp


def test_compute_pdp_shapes_and_keys():
    """Compute pdp shapes and keys."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 4))
    model = _LinearModel([1.0, 0.0, -0.5, 2.0])
    res = pdp_ice.compute_pdp(model, X, 0, grid=15, sample=1000, ice=True)
    assert res["grid"].ndim == 1 and res["grid"].shape[0] <= 15
    assert res["pdp"].shape == res["grid"].shape
    assert res["ice"].shape[1] == res["grid"].shape[0]
    assert res["ice"].shape[0] <= 1000
    assert res["kind"] == "predict"
    assert res["feature_index"] == 0


def test_compute_pdp_batched_matches_per_step_fallback_ndarray():
    """The one-call batched grid predict (_predict_grid_batched) must be bit-identical to the per-step loop
    fallback (forced via a monkeypatched _PDP_BATCH_MAX_ROWS) -- pins the 2026-08-16 perf fix (g predict calls
    -> 1) as a pure fusion with zero output change."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(3000, 5))
    model = _LinearModel([1.0, -2.0, 0.5, 0.0, 3.0])

    batched = pdp_ice.compute_pdp(model, X, 2, grid=18, sample=500, ice=True, seed=11)

    orig = pdp_ice._PDP_BATCH_MAX_ROWS
    pdp_ice._PDP_BATCH_MAX_ROWS = -1
    try:
        looped = pdp_ice.compute_pdp(model, X, 2, grid=18, sample=500, ice=True, seed=11)
    finally:
        pdp_ice._PDP_BATCH_MAX_ROWS = orig

    np.testing.assert_array_equal(batched["grid"], looped["grid"])
    np.testing.assert_array_equal(batched["pdp"], looped["pdp"])
    np.testing.assert_array_equal(batched["ice"], looped["ice"])


def test_predict_grid_batched_never_batches_a_categorical_sweep():
    """A categorical/discrete grid (``cat_labels is not None``) must always fall back to the per-step loop
    (``_predict_grid_batched`` returns ``None``), regardless of ``_PDP_BATCH_MAX_ROWS``. Pins the 2026-08-16
    safety fix for a reproduced, intermittent native crash ("Windows fatal exception: access violation" inside
    catboost's Pool._init) when batching a wide-cardinality categorical sweep -- see that function's docstring
    for the full incident writeup. Only the categorical path is restricted; a numeric grid on the identical
    carrier still batches (checked here too, so this test would also catch an over-broad future restriction)."""
    import pandas as pd

    rng = np.random.default_rng(8)
    n = 600
    X = pd.DataFrame({"f0": rng.normal(size=n), "f1": rng.normal(size=n)})
    X["cat"] = pd.Categorical(rng.choice(["a", "b", "c", "d"], n))
    base = X[["f0", "f1"]].to_numpy()

    out = pdp_ice._predict_grid_batched(
        lambda block: np.zeros(len(block)), X, base, col_idx=2,
        grid_vals=np.array([0.0, 1.0, 2.0, 3.0]), cat_labels=["a", "b", "c", "d"],
        m=n, g=4, col_name="cat", categorical_dtype=X["cat"].dtype,
    )
    assert out is None, "a categorical grid sweep must never take the batched path"

    out_numeric = pdp_ice._predict_grid_batched(
        lambda block: np.zeros(len(block)), X, base, col_idx=0,
        grid_vals=np.linspace(-1.0, 1.0, 10), cat_labels=None,
        m=n, g=10, col_name="f0", categorical_dtype=None,
    )
    assert out_numeric is not None, "a numeric grid sweep on the same carrier must still batch"
    assert out_numeric.shape == (10, n)


def test_predict_grid_batched_polars_rechunks_before_predict():
    """The polars branch of ``_predict_grid_batched`` must feed ``predict`` a fully rechunked (single-chunk
    per column) frame, never the raw ``pl.concat(..., rechunk=False)`` default's multi-chunk, buffer-aliased
    result. Pins the 2026-08-25 fix for 4 independent CI segfaults (3.9/3.11/3.13,
    TestTextAndEmbeddingFeatures), all of which traced to this exact line: concatenating the same sample
    frame g times without rechunking leaves g chunks aliasing one identical underlying Arrow buffer, which
    CatBoost's native embedding/text-column extraction is not safe against."""
    polars = pytest.importorskip("polars")

    n = 40
    rng = np.random.default_rng(3)
    X = polars.DataFrame({"f0": rng.normal(size=n).tolist(), "f1": rng.normal(size=n).tolist()})
    base = X.to_numpy()

    seen_chunks = {}

    def _spy_predict(block):
        """Record each column's chunk count on the frame CatBoost's native predict would actually receive."""
        seen_chunks["f0"] = block["f0"].n_chunks()
        seen_chunks["f1"] = block["f1"].n_chunks()
        return np.zeros(len(block))

    out = pdp_ice._predict_grid_batched(
        _spy_predict, X, base, col_idx=0,
        grid_vals=np.linspace(-1.0, 1.0, 6), cat_labels=None,
        m=n, g=6, col_name="f0", categorical_dtype=None,
    )
    assert out is not None
    assert seen_chunks["f0"] == 1, "swept column must be a single contiguous chunk, not g aliased chunks"
    assert seen_chunks["f1"] == 1, "untouched column must also be rechunked, not left multi-chunk"


def test_compute_pdp_batched_matches_per_step_fallback_pandas_categorical():
    """Same batched-vs-looped identity pin as the ndarray test above, on the pandas + categorical-column path
    (a distinct code branch from the ndarray one) -- the two must agree even though the categorical path
    itself never batches (see test_predict_grid_batched_never_batches_a_categorical_sweep), since compute_pdp
    must produce the same result whichever path handled the substitution."""
    import pandas as pd

    rng = np.random.default_rng(8)
    n = 600
    X = pd.DataFrame({"f0": rng.normal(size=n), "f1": rng.normal(size=n)})
    X["cat"] = pd.Categorical(rng.choice(["a", "b", "c", "d"], n))

    class _CatAwareModel:
        """Deterministic scorer reading f0 plus a per-category offset, native-pandas-categorical-in."""

        def predict(self, block):
            """Predict."""
            offsets = {"a": 0.0, "b": 1.0, "c": -1.0, "d": 2.0}
            return np.asarray(block["f0"], dtype=np.float64) + block["cat"].map(offsets).to_numpy(dtype=np.float64)

    model = _CatAwareModel()
    batched = pdp_ice.compute_pdp(model, X, "cat", grid=20, sample=300, ice=True, seed=5)

    orig = pdp_ice._PDP_BATCH_MAX_ROWS
    pdp_ice._PDP_BATCH_MAX_ROWS = -1
    try:
        looped = pdp_ice.compute_pdp(model, X, "cat", grid=20, sample=300, ice=True, seed=5)
    finally:
        pdp_ice._PDP_BATCH_MAX_ROWS = orig

    assert batched["is_discrete"] and looped["is_discrete"]
    np.testing.assert_array_equal(batched["grid"], looped["grid"])
    np.testing.assert_array_equal(batched["pdp"], looped["pdp"])
    np.testing.assert_array_equal(batched["ice"], looped["ice"])


def test_compute_pdp_centered_anchors_first_grid_point():
    """Compute pdp centered anchors first grid point."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2000, 3))
    res = pdp_ice.compute_pdp(_LinearModel([1.5, 0.0, 0.0]), X, 0, grid=12, sample=800, ice=True, centered=True)
    cice = res["ice_centered"]
    assert cice.shape[1] == 12, f"one column per grid point expected; got shape {cice.shape}"
    assert np.all(np.isfinite(cice))
    # Every centered ICE curve starts at exactly 0 at the first grid point.
    np.testing.assert_allclose(cice[:, 0], 0.0, atol=1e-9)


def test_compute_pdp_proba_model_uses_positive_column():
    """Compute pdp proba model uses positive column."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3000, 3))
    res = pdp_ice.compute_pdp(_StepProbaModel(k=3.0), X, 0, grid=20, sample=1000, ice=False)
    assert res["kind"] == "proba"
    assert np.all((res["pdp"] >= 0.0) & (res["pdp"] <= 1.0))


class _RaisingProbaRegressor:
    """Regressor that EXPOSES a bound ``predict_proba`` which raises at call time.

    Mirrors mlframe's PartialFitESWrapper wrapping a plain regressor (Ridge): the wrapper always defines the
    ``predict_proba`` method but raises ``AttributeError`` when the underlying estimator has neither proba nor
    decision_function. ``compute_pdp`` must fall back to ``predict`` rather than failing the whole diagnostic.
    """

    def __init__(self, w):
        """Helper: Init  ."""
        self.w = np.asarray(w, dtype=np.float64)

    def predict(self, X):
        """Predict."""
        return np.asarray(X, dtype=np.float64) @ self.w

    def predict_proba(self, X):
        """Predict proba."""
        raise AttributeError("Underlying estimator has no predict_proba or decision_function")


def test_compute_pdp_falls_back_to_predict_when_proba_raises_at_call_time():
    """Compute pdp falls back to predict when proba raises at call time."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(500, 3))
    model = _RaisingProbaRegressor([2.0, 0.0, 0.0])
    res = pdp_ice.compute_pdp(model, X, 0, grid=10, sample=200, ice=True)
    # Pre-fix this raised AttributeError out of compute_pdp; post-fix it renders via the predict fallback.
    assert res["pdp"].shape == (10,)
    # PDP slope must equal w[0]=2 (predict path), not a proba surface.
    slope = (res["pdp"][-1] - res["pdp"][0]) / (res["grid"][-1] - res["grid"][0])
    assert abs(slope - 2.0) < 1e-6
    # The values are predictions, not probabilities, so the panel axis must not say P(y=1).
    assert res["kind"] == "predict"


class _MulticlassScoreModel:
    """3-class model: ``predict_proba`` has 3 columns (ambiguous -> fallback), and ``predict`` itself returns a
    2-D per-class score array (as some multiclass wrappers do) instead of 1-D class labels."""

    def predict_proba(self, X):
        """Predict proba."""
        z = np.asarray(X, dtype=np.float64)[:, 0]
        raw = np.column_stack([-z, np.zeros_like(z), z])
        e = np.exp(raw - raw.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        """Predict."""
        return self.predict_proba(X)


def test_compute_pdp_multiclass_predict_fallback_reduces_2d_score_output():
    """Pre-fix, ``ice_full[k] = predict(block)`` broadcast an (m, 3)-shaped multiclass score array's raveled
    (m*3,) output into the (m,)-shaped row, raising ``could not broadcast input array from shape (m*3,) into
    shape (m,)`` for any m>1 (caught by a fuzz combo with sample=1975, 3 classes -> shape (5925,))."""
    rng = np.random.default_rng(11)
    X = rng.normal(size=(400, 3))
    model = _MulticlassScoreModel()
    res = pdp_ice.compute_pdp(model, X, 0, grid=10, sample=150, ice=True)
    assert res["pdp"].shape == (10,)
    assert res["ice"].shape == (150, 10)
    # Predicted class index rises from 0 toward 2 as feature 0 sweeps its range (matches the argmax semantic).
    assert res["pdp"][0] < res["pdp"][-1]
    assert res["kind"] == "predict"


def test_compute_pdp_discrete_feature_grid_is_categories():
    """Compute pdp discrete feature grid is categories."""
    rng = np.random.default_rng(3)
    cont = rng.normal(size=2000)
    cat = rng.integers(0, 4, size=2000).astype(float)  # 4 distinct values -> discrete
    X = np.column_stack([cont, cat])
    res = pdp_ice.compute_pdp(_LinearModel([0.0, 1.0]), X, 1, grid=20, sample=1500)
    assert res["is_discrete"] is True
    np.testing.assert_array_equal(res["grid"], np.array([0.0, 1.0, 2.0, 3.0]))


def test_pdp_panel_has_ice_and_mean_series():
    """Pdp panel has ice and mean series."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(4000, 3))
    panel = pdp_ice.pdp_panel(_LinearModel([1.0, 0.0, 0.0]), X, 0, grid=15, sample=600, ice=True)
    assert isinstance(panel, LinePanelSpec)
    # n_draw ICE curves + 1 bold PDP mean.
    assert len(panel.y) >= 2
    assert panel.series_labels[-1].startswith("PDP")
    assert panel.colors[-1] == "#08519c"


def test_pdp_panel_heavy_tailed_feature_uses_rank_spaced_x_with_value_labels():
    """Production chart: a quantile-spaced PDP grid over a heavy-tailed feature (e.g. hourly_budget_range,
    grid [0, 1, 5, ..., 30, 54.2, 996]) plotted its true values on a linear axis -- squashing every point
    but the last few into a sliver near one edge, even though the grid itself is quantile-spaced
    specifically so each point holds an equal population share. Must fall back to rank-evenly-spaced x
    with the real values as tick labels (mirroring the 2-D PDP heatmap's own axis)."""
    rng = np.random.default_rng(0)
    n = 2000
    body = rng.uniform(0, 30, int(n * 0.98))
    tail = rng.uniform(500, 1000, n - body.size)
    x0 = np.concatenate([body, tail])
    x1 = rng.normal(size=n)
    X = np.column_stack([x0, x1])
    panel = pdp_ice.pdp_panel(_LinearModel([0.01, 1.0]), X, 0, grid=20, sample=500)
    assert isinstance(panel, LinePanelSpec)
    assert panel.x_tick_labels is not None
    # Rank-evenly-spaced: x is a plain 0..N-1 index, not the heavy-tailed real values.
    assert np.allclose(panel.x, np.arange(panel.x.size))
    # The extreme grid point's real value still appears somewhere in the tick labels.
    assert any(float(lbl) > 400 for lbl in panel.x_tick_labels)


def test_pdp_panel_well_behaved_feature_keeps_true_value_x_axis():
    """A feature whose quantile grid is NOT heavy-tailed must keep plotting real values on x (no
    gratuitous rank-spacing for well-behaved data)."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(4000, 3))
    panel = pdp_ice.pdp_panel(_LinearModel([1.0, 0.0, 0.0]), X, 0, grid=15, sample=600)
    assert panel.x_tick_labels is None


def test_pdp_panel_constant_feature_is_annotation():
    """Pdp panel constant feature is annotation."""
    X = np.column_stack([np.full(500, 2.0), np.random.default_rng(5).normal(size=500)])
    panel = pdp_ice.pdp_panel(_LinearModel([1.0, 1.0]), X, 0, grid=10, sample=400)
    assert isinstance(panel, AnnotationPanelSpec)


def test_pdp_pandas_input_named_feature():
    """Pdp pandas input named feature."""
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(6)
    df = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000)})
    panel = pdp_ice.pdp_panel(_LinearModel([2.0, 0.0]), df, "a", grid=12, sample=800)
    assert isinstance(panel, LinePanelSpec)
    assert panel.xlabel == "a"


def test_compute_pdp_2d_surface_shape():
    """Compute pdp 2d surface shape."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(3000, 3))
    res = pdp_ice.compute_pdp_2d(_LinearModel([1.0, 1.0, 0.0]), X, (0, 1), grid=10, sample=600)
    assert res["surface"].shape == (res["grid0"].shape[0], res["grid1"].shape[0])
    panel = pdp_ice.pdp_2d_panel(_LinearModel([1.0, 1.0, 0.0]), X, (0, 1), grid=10, sample=600)
    assert isinstance(panel, HeatmapPanelSpec)
    assert panel.matrix.shape == res["surface"].shape


def test_compose_pdp_figure_grid_and_interaction():
    """Compose pdp figure grid and interaction."""
    rng = np.random.default_rng(8)
    X = rng.normal(size=(3000, 4))
    fig = pdp_ice.compose_pdp_figure(
        _LinearModel([1.0, -1.0, 0.0, 0.5]),
        X,
        features=[0, 1, 3],
        grid=10,
        sample=500,
        interaction_pair=(0, 1),
        max_cols=2,
    )
    assert isinstance(fig, FigureSpec)
    flat = [p for row in fig.panels for p in row if p is not None]
    assert len(flat) == 4  # 3 one-feature panels + 1 interaction heatmap
    assert isinstance(flat[-1], HeatmapPanelSpec)


def test_compose_pdp_figure_no_features_is_annotation():
    """Compose pdp figure no features is annotation."""
    fig = pdp_ice.compose_pdp_figure(_LinearModel([1.0]), np.zeros((10, 1)), features=[])
    assert isinstance(fig.panels[0][0], AnnotationPanelSpec)


# --------------------------------------------------------------------------- biz_value


def test_biz_value_pdp_monotone_increasing_for_monotone_dependence():
    """A model whose output increases monotonically in f0 (positive weight) MUST yield a PDP that is monotone
    increasing across the grid with a positive average slope, while a zero-weight feature gives a ~flat PDP.
    Measured: f0 PDP slope == w0 exactly (linear), f2 (w=0) slope ~0. Floors: f0 monotone-increasing with
    end-to-end rise > 0.85 * expected; f2 total variation < 1e-6."""
    rng = np.random.default_rng(100)
    X = rng.normal(size=(8000, 3))
    w = np.array([2.0, 0.0, 0.0])
    model = _LinearModel(w)
    res0 = pdp_ice.compute_pdp(model, X, 0, grid=20, sample=2000, ice=False)
    pdp0 = res0["pdp"]
    # Monotone increasing (allow tiny FP noise).
    assert np.all(np.diff(pdp0) >= -1e-9), "PDP(f0) must be monotone increasing"
    # End-to-end rise equals w0 * (grid span); floor at 85% of expected.
    span = res0["grid"][-1] - res0["grid"][0]
    expected_rise = w[0] * span
    actual_rise = pdp0[-1] - pdp0[0]
    assert actual_rise >= 0.85 * expected_rise, f"PDP(f0) rise {actual_rise:.3f} < 0.85 * {expected_rise:.3f}"

    res2 = pdp_ice.compute_pdp(model, X, 2, grid=20, sample=2000, ice=False)
    tv2 = float(np.sum(np.abs(np.diff(res2["pdp"]))))
    assert tv2 < 1e-6, f"PDP of the ignored feature f2 should be flat, total-variation {tv2:.3e}"


def test_biz_value_pdp_proba_monotone_in_logit_feature():
    """A logistic classifier monotone in f0 MUST give a PDP rising from < 0.2 at the low end to > 0.8 at the high
    end (sigmoid saturates). Measured ~0.02 -> ~0.98; floors low < 0.2, high > 0.8, and monotone increasing."""
    rng = np.random.default_rng(101)
    X = rng.normal(size=(6000, 3))
    res = pdp_ice.compute_pdp(_StepProbaModel(k=3.0), X, 0, grid=25, sample=2000, ice=False)
    pdp = res["pdp"]
    assert np.all(np.diff(pdp) >= -1e-9), "logistic PDP must be monotone increasing in f0"
    assert pdp[0] < 0.2, f"low-end P(y=1) should be < 0.2, got {pdp[0]:.3f}"
    assert pdp[-1] > 0.8, f"high-end P(y=1) should be > 0.8, got {pdp[-1]:.3f}"


def test_biz_value_pdp_2d_interaction_surface_separable_for_additive_model():
    """For an additive model f = a*f0 + b*f1 the 2-D PDP surface MUST be additively separable: each row differs from
    the next by a constant (the f0 step), independent of the column. Measured: row-to-row deltas constant to FP.
    Floor: max deviation of row deltas from their mean < 1e-6 (proves no spurious interaction)."""
    rng = np.random.default_rng(102)
    X = rng.normal(size=(4000, 2))
    res = pdp_ice.compute_pdp_2d(_LinearModel([1.5, -0.7]), X, (0, 1), grid=12, sample=2000)
    surf = res["surface"]
    row_deltas = np.diff(surf, axis=0)  # (g0-1, g1) -- should be column-constant for an additive model
    dev = float(np.max(np.abs(row_deltas - row_deltas.mean(axis=1, keepdims=True))))
    assert dev < 1e-6, f"additive model must give a separable 2-D PDP (no interaction); deviation {dev:.3e}"


# --------------------------------------------------------------------------- cProfile


def test_cprofile_compute_pdp_at_1e6_rows_subsampled():
    """cProfile compute_pdp at n=1e6 rows subsampled to 2000. The cost is exactly ``grid`` predict calls over the
    (2000, n_cols) block -- independent of n -- plus one O(n) subsample draw. Hot path is the model.predict calls
    (here a single matmul); no actionable speedup in the builder (the per-grid single predict is already the minimal
    vectorized form -- a per-row predict would be 2000x worse). Documented so a re-profile does not re-flag predict."""
    rng = np.random.default_rng(200)
    n = 1_000_000
    X = rng.normal(size=(n, 8))
    model = _LinearModel(rng.normal(size=8))
    pr = cProfile.Profile()
    pr.enable()
    try:
        res = pdp_ice.compute_pdp(model, X, 0, grid=20, sample=2000, ice=True)
    finally:
        pr.disable()
    assert res["pdp"].shape[0] <= 20
    assert res["ice"].shape[0] <= pdp_ice.ICE_CURVE_DRAW_CAP
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(10)
    assert res["pdp"].size > 0


def test_cprofile_compute_pdp_2d_at_1e6_rows_subsampled():
    """cProfile compute_pdp_2d at n=1e6 subsampled to 2000. Cost is ``g0`` predict calls over the (2000*g1) tiled
    block, never g0*g1 per-cell predicts. The np.repeat tile (2000*g1 x n_cols) + per-outer predict dominate; the
    tile is the irreducible vectorization buffer. No actionable speedup in the builder."""
    rng = np.random.default_rng(201)
    n = 1_000_000
    X = rng.normal(size=(n, 6))
    model = _LinearModel(rng.normal(size=6))
    pr = cProfile.Profile()
    pr.enable()
    try:
        res = pdp_ice.compute_pdp_2d(model, X, (0, 1), grid=12, sample=2000)
    finally:
        pr.disable()
    assert res["surface"].shape == (res["grid0"].shape[0], res["grid1"].shape[0])


def test_pdp_as_2d_coerces_string_columns_without_crashing():
    """_as_2d builds the float grid/ICE view; a whole-frame astype(float64) crashed with 'could not convert string to
    float' whenever ANY feature column was string/categorical, taking down the ENTIRE PDP figure (all numeric panels
    included) at the one upfront cast. It now coerces per-column (numeric passthrough; non-numeric -> factorize codes),
    so the float view never crashes. (Note: PDP for a LightGBM *categorical model* still needs the deeper grid-
    substitution category-preservation fix -- tracked separately; this pins the float-view layer.)"""
    import numpy as np
    import pandas as pd
    from mlframe.reporting.charts.pdp_ice import _as_2d, _coerce_float_2d

    # Pure-numeric passthrough is exact float64.
    num = np.arange(12.0).reshape(4, 3)
    assert np.array_equal(_coerce_float_2d(num), num)

    df = pd.DataFrame({"x0": np.arange(100.0), "x1": np.arange(100.0)[::-1], "cat": ["A", "B", "C", "D"] * 25})
    vals, carrier, names = _as_2d(df)
    assert vals.shape == (100, 3) and vals.dtype == np.float64
    assert names == ["x0", "x1", "cat"]
    assert carrier is df  # carrier kept native for the model's expected input
    assert np.array_equal(vals[:, 0], np.arange(100.0))  # numeric columns untouched
    assert np.all(np.isfinite(vals[:, 2])) and set(np.unique(vals[:, 2])) == {0.0, 1.0, 2.0, 3.0}  # cat -> codes


def test_pdp_predicts_on_native_carrier_for_categorical_models():
    """Regression: PDP built the prediction frame from the FLOAT value view (_wrap_like wrapped a float ndarray), so a
    LightGBM/CatBoost *categorical model* rejected it ("categorical_feature do not match" / "could not convert string to
    float") -- the ENTIRE PDP figure was silently dropped for any categorical-feature model. PDP now substitutes the
    grid value on the NATIVE subsampled carrier (category dtype preserved for non-swept columns), so numeric-feature
    PDP renders on categorical models. Covers 1-D + 2-D, category- and object-dtype cats, and the no-mutation contract."""
    lgb = pytest.importorskip("lightgbm")
    import numpy as np
    import pandas as pd
    from mlframe.reporting.charts.pdp_ice import compute_pdp, compute_pdp_2d

    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({"x0": rng.standard_normal(n), "x1": rng.standard_normal(n)})
    df["cat"] = pd.Categorical(rng.choice(list("ABCDE"), n))
    y = (2.0 * df["x0"] - 1.5 * df["x1"] + rng.standard_normal(n)).to_numpy().astype(float)
    model = lgb.LGBMRegressor(n_estimators=40, verbose=-1).fit(df, y, categorical_feature=["cat"])

    for frame in (df, df.assign(cat=df["cat"].astype(object))):
        r1 = compute_pdp(model, frame, feature="x0", sample=500)
        assert r1["pdp"].shape[0] >= 2 and np.all(np.isfinite(r1["pdp"]))
        r2 = compute_pdp_2d(model, frame, features=("x0", "x1"), sample=400)
        assert r2["surface"].shape == (r2["grid0"].shape[0], r2["grid1"].shape[0])
        assert np.all(np.isfinite(r2["surface"]))
    # Caller frame not mutated to category.
    assert df.assign(cat=df["cat"].astype(object))["cat"].dtype == object


def test_pdp_sweeps_categorical_feature_over_native_categories_catboost():
    """Regression: sweeping a CATEGORICAL feature substituted a numeric grid value into the category column, which
    CatBoost rejects at Pool build ("cat_features must be integer or string ... =0.0") for a string-category column and
    HANGS its native predict for an int-coded one -- the reporting diagnostic then either crashed or spun forever
    (observed as a suite timeout on ``show_fi=True`` runs). PDP now sweeps a categorical feature over its NATIVE
    categories and substitutes the native label (dtype preserved), so the model always gets valid categorical input.
    Covers 1-D (categorical feature) + 2-D (categorical x categorical and numeric x categorical)."""
    cb = pytest.importorskip("catboost")
    import numpy as np
    import pandas as pd
    from mlframe.reporting.charts.pdp_ice import compute_pdp, compute_pdp_2d

    rng = np.random.default_rng(0)
    n = 800
    df = pd.DataFrame(
        {
            "num": rng.standard_normal(n),
            "cat1": pd.Series(rng.choice(["A", "B", "C"], size=n)).astype("category"),
            "cat2": pd.Series(rng.choice(["X", "Y"], size=n)).astype("category"),
        }
    )
    y = ((df["num"] + df["cat1"].cat.codes) > 0).astype(int).to_numpy()
    model = cb.CatBoostClassifier(iterations=20, verbose=False, cat_features=["cat1", "cat2"]).fit(df, y)

    r1 = compute_pdp(model, df, feature="cat1", sample=500)
    assert r1["grid"].shape[0] == 3 and np.all(np.isfinite(r1["pdp"]))  # one point per native category
    for pair in (("num", "cat1"), ("cat1", "cat2")):
        r2 = compute_pdp_2d(model, df, features=pair, sample=400)
        assert r2["surface"].shape == (r2["grid0"].shape[0], r2["grid1"].shape[0])
        assert np.all(np.isfinite(r2["surface"]))


def test_pdp_high_cardinality_categorical_sweep_is_capped():
    """A categorical sweep is NEVER batched (a documented, unresolved native crash risk), so every extra category
    is one more unbatched predict + Pool build. ``_categorical_grid`` returns EVERY declared category uncapped --
    profiled in production at 500 categories -> 500 separate Pool builds for one PDP panel. The sweep must cap to
    ``CATEGORICAL_PDP_MAX_CATEGORIES``, keeping the categories most frequent IN THE SAMPLED ROWS."""
    cb = pytest.importorskip("catboost")
    import numpy as np
    import pandas as pd
    from mlframe.reporting.charts.pdp_ice import CATEGORICAL_PDP_MAX_CATEGORIES, compute_pdp

    rng = np.random.default_rng(0)
    n = 3000
    # A skewed category distribution: a handful of categories dominate the row count, hundreds of others are rare.
    codes = rng.choice(np.arange(500), size=n, p=np.concatenate(([0.3, 0.2, 0.1], np.full(497, 0.4 / 497))))
    df = pd.DataFrame(
        {
            "cat_feat": pd.Categorical(codes.astype(str), categories=[str(i) for i in range(500)]),
            "num": rng.standard_normal(n),
        }
    )
    y = df["num"].to_numpy() + rng.standard_normal(n) * 0.1
    model = cb.CatBoostRegressor(iterations=10, cat_features=["cat_feat"], verbose=False).fit(df, y)

    res = compute_pdp(model, df, feature="cat_feat", sample=2000)
    assert res["grid"].shape[0] == CATEGORICAL_PDP_MAX_CATEGORIES
    assert np.all(np.isfinite(res["pdp"]))


def test_cap_categorical_labels_keeps_the_most_frequent_ones_in_the_sample():
    """Unit-level check of the ranking itself: ``compute_pdp``'s own return carries only grid CODES (0..k-1
    in kept-label order), not the labels, so the frequency-selection logic is verified directly here."""
    import pandas as pd
    from mlframe.reporting.charts.pdp_ice import _cap_categorical_labels

    df = pd.DataFrame({"c": pd.Categorical(["rare1", "common", "common", "common", "rare2", "mid", "mid"])})
    kept = _cap_categorical_labels(df, "c", ["rare1", "common", "mid", "rare2"], max_categories=2)
    assert kept == ["common", "mid"]


def test_cap_categorical_labels_polars_matches_pandas():
    """polars.DataFrame ALSO defines ``.to_dict()`` (unlike a pandas Series' label->count mapping, it returns
    {column_name: [values]}) -- an earlier version of this cap checked for that method first and silently
    misread a polars ``value_counts()`` result as if it were the pandas dict, keeping arbitrary labels instead
    of the most frequent ones. Same input, both carriers, must rank identically."""
    pl = pytest.importorskip("polars")
    from mlframe.reporting.charts.pdp_ice import _cap_categorical_labels

    values = ["rare1", "common", "common", "common", "rare2", "mid", "mid"]
    df = pl.DataFrame({"c": pl.Series(values, dtype=pl.Categorical)})
    kept = _cap_categorical_labels(df, "c", ["rare1", "common", "mid", "rare2"], max_categories=2)
    assert kept == ["common", "mid"]


def test_carrier_with_categoricals_drops_list_valued_embedding_column():
    """A pandas object-dtype column holding list elements (e.g. a materialized embedding column) used to make
    ``.astype("category")`` raise ``TypeError: unhashable type: 'numpy.ndarray'`` -- pandas' Categorical factorize
    can't hash a list/array into its uniquing table. That column is dropped from the cast set instead of crashing
    (a single embedding vector isn't a meaningful category anyway).
    """
    import pandas as pd
    from mlframe.reporting.charts.pdp_ice import _carrier_with_categoricals

    n = 20
    df = pd.DataFrame(
        {
            "num": np.arange(n, dtype=float),
            "cat": np.array(["a", "b"] * (n // 2), dtype=object),
            "emb": [[0.1, 0.2, 0.3]] * n,
        }
    )
    out = _carrier_with_categoricals(df)
    assert isinstance(out["cat"].dtype, pd.CategoricalDtype)
    assert out["emb"].dtype == object  # left untouched, not a crash
    assert np.array_equal(out["num"].to_numpy(), df["num"].to_numpy())


def test_pdp_survives_native_text_feature_column():
    """Regression: ``_carrier_with_categoricals`` used to blanket-cast every non-numeric object column (including a
    CatBoost native TEXT-feature column) to pandas 'category' dtype -- CatBoost then rejects the Pool build with
    "has dtype 'category' but is not in cat_features list" (a pandas carrier) or crashes the whole process with a
    native access violation (a polars carrier), caught live via a fuzz combo's PDP diagnostic sweeping a numeric
    feature while a sibling text-feature column was present. The text column must be left at its original dtype."""
    cb = pytest.importorskip("catboost")
    import numpy as np
    import pandas as pd
    from mlframe.reporting.charts.pdp_ice import compute_pdp

    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "num_0": rng.standard_normal(n),
            "num_1": rng.standard_normal(n),
            "text_0": rng.choice(["python cloud swift", "quantum nlp robotics", "rust wasm edge"], size=n),
        }
    )
    y = rng.integers(0, 2, size=n)
    model = cb.CatBoostClassifier(iterations=20, verbose=False, text_features=["text_0"]).fit(df, y)

    res = compute_pdp(model, df, "num_0", grid=5, sample=50)
    assert np.all(np.isfinite(res["pdp"]))
