"""Regression tests for the p2-batch-03 feature_engineering findings (04-F3..F9, F13)."""

from __future__ import annotations

import logging
from unittest import mock

import numpy as np
import pandas as pd
import pytest


def test_anchor_strictly_past_hides_own_label() -> None:
    """04-F3: strictly_past=False leaks the anchor's own label; strictly_past=True (the default) does not and matches a hand-computed projection."""
    from mlframe.feature_engineering.anchor import add_anchor_extrapolation_features

    label = np.array([1.0, np.nan, 3.0, np.nan, 7.0, np.nan])
    anchor = np.array([True, False, True, False, True, False])
    # strictly_past=True became the default (the leak-free mode); the leaky mode is the explicit opt-out
    leaky = add_anchor_extrapolation_features(label, anchor, K_slope=2, strictly_past=False)
    assert np.allclose(leaky["last_anchor_value"][anchor], label[anchor])
    strict = add_anchor_extrapolation_features(label, anchor, K_slope=2, strictly_past=True)
    last = strict["last_anchor_value"]
    assert np.isnan(last[0])
    assert last[1] == 1.0 and last[2] == 1.0 and last[3] == 3.0 and last[4] == 3.0 and last[5] == 7.0
    assert list(strict["rows_since_last_anchor"][1:]) == [1.0, 2.0, 1.0, 2.0, 1.0]
    ext = strict["linear_extrap_pred_K2"]
    assert ext[1] == 1.0  # one past anchor: flat
    assert ext[2] == pytest.approx(1.0 + 0.0 * 2)  # still one anchor visible at row 2
    assert ext[4] == pytest.approx(3.0 + 1.0 * 2)  # anchors (0,1),(2,3): slope 1, two rows past row 2
    assert ext[5] == pytest.approx(7.0 + 2.0 * 1)  # anchors (2,3),(4,7): slope 2


def test_as_of_nan_cutoff_raises() -> None:
    """04-F4: a NaN cutoff must not silently select the whole history."""
    from mlframe.feature_engineering.as_of_aggregate import leakage_safe_aggregate

    hist = pd.DataFrame({"e": [1, 1], "t": [1.0, 2.0], "v": [1.0, 2.0]})
    q = pd.DataFrame({"e": [1], "as_of": [np.nan]})
    with pytest.raises(ValueError, match="NaN"):
        leakage_safe_aggregate(hist, "e", "t", q, {"v": ["sum"]})


def _aux_frame() -> pd.DataFrame:
    """Small frame with a NaN-bearing target feature."""
    rng = np.random.default_rng(0)
    n = 60
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    ext = a + b
    ext[::7] = np.nan
    return pd.DataFrame({"a": a, "b": b, "ext": ext})


def test_aux_prediction_nan_target_default_model() -> None:
    """04-F6: the default model fits despite NaN in the target feature; missing actuals give NaN residuals."""
    from sklearn.model_selection import KFold

    from mlframe.feature_engineering.auxiliary_feature_prediction import compute_auxiliary_feature_prediction_features

    X = _aux_frame()
    out = compute_auxiliary_feature_prediction_features(X, ["ext"], splitter=KFold(3), seed=0)
    resid = out["auxfeat_ext_resid"].to_numpy()
    assert np.array_equal(np.isnan(resid), np.isnan(X["ext"].to_numpy()))
    assert np.isfinite(out["auxfeat_ext_pred"].to_numpy()).all()


def test_aux_prediction_uncovered_rows_are_nan(caplog: pytest.LogCaptureFixture) -> None:
    """04-F5: rows never in a validation fold stay NaN (not a fake zero) and a warning is logged."""
    from sklearn.model_selection import TimeSeriesSplit

    from mlframe.feature_engineering.auxiliary_feature_prediction import compute_auxiliary_feature_prediction_features

    X = _aux_frame().dropna().reset_index(drop=True)
    with caplog.at_level(logging.WARNING):
        out = compute_auxiliary_feature_prediction_features(X, ["ext"], splitter=TimeSeriesSplit(3), seed=0)
    pred = out["auxfeat_ext_pred"].to_numpy()
    assert np.isnan(pred[:5]).all() and np.isfinite(pred[-5:]).all()
    assert "no validation fold" in caplog.text


def test_bruteforce_name_mapping_and_missing_drop() -> None:
    """04-F7: target/drop names are translated through sanitise+reserved mapping; an unknown drop column fails loudly."""
    from mlframe.feature_engineering import bruteforce as bf

    pytest.importorskip("pysr")
    df = pd.DataFrame({"target-UP": [1.0, 2.0, 3.0, 4.0], "target-DOWN": [4.0, 3.0, 2.0, 1.0], "im": [1.0, 2.0, 3.0, 5.0], "x": [1.0, 0.0, 1.0, 0.0]})
    captured: dict = {}

    class _Fake:
        """Stand-in PySRRegressor recording fit inputs."""

        def __init__(self, **kw: object) -> None:
            """Ignore params."""

        def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
            """Record the feature columns."""
            captured["cols"] = list(X.columns)

        def get_best(self) -> str:
            """Return a dummy best equation."""
            return "x"

        equations = pd.DataFrame({"equation": ["x"]})

    with mock.patch("pysr.PySRRegressor", _Fake):
        bf.run_pysr_feature_engineering(df, "target-UP", drop_columns=["target-DOWN"], sample_size=4)
        assert captured["cols"] == ["reserved_im", "x"]
        with pytest.raises(ValueError, match="drop_columns"):
            bf.run_pysr_feature_engineering(df, "target-UP", drop_columns=["nope"], sample_size=4)


def test_bruteforce_drops_missing_target_rows() -> None:
    """04-F8: rows with a NaN target are dropped, not median-imputed into fabricated labels."""
    from mlframe.feature_engineering import bruteforce as bf

    df = pd.DataFrame({"y": [1.0, np.nan, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0]})
    out = bf._sample_pysr_frame(bf._drop_missing_target_rows(df, "y"), 10, 0, 10**9)
    assert len(out) == 3 and not out["y"].isna().any()
    import polars as pl

    outp = bf._sample_pysr_frame(bf._drop_missing_target_rows(pl.from_pandas(df, nan_to_null=False), "y"), 10, 0, 10**9)
    assert len(outp) == 3 and not outp["y"].isna().any()


def test_cooccurrence_svd_dense_guard() -> None:
    """A contingency matrix above max_cells whose rank cannot be truncated raises before allocating; below it the dense path runs."""
    from mlframe.feature_engineering.cat_cooccurrence_svd import cat_cooccurrence_svd_fit

    X = pd.DataFrame({"a": np.arange(50), "b": np.arange(50)})
    with pytest.raises(ValueError, match="max_cells"):
        cat_cooccurrence_svd_fit(X, "a", "b", n_components=50, max_cells=100)
    emb, _rec = cat_cooccurrence_svd_fit(X, "a", "b", max_cells=10_000)
    assert emb.shape[0] == 50


def test_linear_trend_stats_scale_free() -> None:
    """04-F13: a tiny-amplitude perfectly linear series reports r~1 and a tiny-scale x still gives a slope."""
    from mlframe.feature_engineering._numerical_numba_steps import _linear_trend_stats

    n = 100
    x = np.arange(n, dtype=np.float64)
    for xs, ys in ((x, 1e-9 * x), (1e-7 * x, x)):
        xm = xs.mean()
        ym = ys.mean()
        s_over = float(((xs - xm) * (ys - ym)).sum())
        s_under = float(((xs - xm) ** 2).sum())
        std = float(ys.std())
        r_sum = s_over
        slope, _ic, r, _nc, _d = _linear_trend_stats(ys, xs, ym, xm, s_over, s_under, r_sum, std, n, False)
        assert np.isfinite(slope)
        assert r == pytest.approx(1.0, abs=1e-6)
