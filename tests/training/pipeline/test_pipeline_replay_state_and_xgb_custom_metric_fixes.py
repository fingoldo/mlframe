"""Regression tests for audit 51-F1, 51-F2 (batch training-pipeline-xgb) and 53-F1 (xgb shim callable eval_metric)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest

from mlframe.training.pipeline._cross_sectional_composite_fe import apply_cross_sectional_composite_fe
from mlframe.training.pipeline._entity_time_composite_fe import apply_entity_time_composite_fe
from mlframe.training.pipeline._latent_interaction_svd_composite_fe import apply_latent_interaction_svd_composite_fe
from mlframe.training.pipeline._pipeline_extensions import apply_preprocessing_extensions
from mlframe.training.pipeline._target_encoding_composite_fe import apply_target_encoding_composite_fe


def _rw_config() -> SimpleNamespace:
    """Config with only the row-wise summary stage active."""
    return SimpleNamespace(
        row_wise_summary_stats_enabled=True,
        row_wise_summary_stats_list=None,
        row_wise_extreme_columns_enabled=False,
        pysr_enabled=False,
        tfidf_columns=None,
        scaler=None,
        binarization_threshold=None,
        kbins=None,
        polynomial_degree=None,
        nonlinear_features=None,
        dim_reducer=None,
    )


def test_51_f1_polars_fastpath_pins_columns_bool_promoted_allnull_dropped() -> None:
    """Fastpath records the pinned column list and applies the pandas-path rule (bool kept, all-null dropped)."""
    train = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [True, False, True], "n": [None, None, None]}, schema={"a": pl.Float64, "b": pl.Boolean, "n": pl.Float64})
    replay: dict = {}
    out, _, _, _ = apply_preprocessing_extensions(train, None, None, _rw_config(), verbose=0, out_row_wise_replay=replay)
    assert replay["columns"] == ["a", "b"]
    new = [c for c in out.columns if c.startswith("row_summary_")]
    assert new
    ref = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 0.0, 1.0]})
    expected_mean = ref.select(pl.mean_horizontal("a", "b")).to_series().to_numpy()
    mean_col = next(c for c in new if "mean" in c)
    assert np.allclose(out[mean_col].to_numpy(), expected_mean)


def _empty_split_config() -> SimpleNamespace:
    """Config enabling the four composite steps touched by 51-F2."""
    return SimpleNamespace(
        state_duration_columns=["a"],
        recency_aggregation_columns=[],
        two_step_target_encode_columns=["a"],
        latent_interaction_svd_row_entity="r",
        latent_interaction_svd_col_entity="c",
        cross_sectional_neighbors_snapshot_col="s",
        cross_sectional_neighbors_feature_cols=["a"],
    )


def test_51_f2_entity_time_empty_val_split() -> None:
    """An empty val frame with an empty index is returned untouched instead of raising on ``.max()``."""
    train = pd.DataFrame({"a": [1, 0, 1, 1]})
    val = pd.DataFrame()
    out = apply_entity_time_composite_fe(
        train,
        val,
        None,
        _empty_split_config(),
        np.array([1, 1, 2, 2]),
        None,
        np.arange(4),
        np.array([], int),
        None,
    )
    assert out[1].shape[0] == 0
    assert out[0].shape[1] > 1


def test_51_f2_target_encoding_empty_val_split() -> None:
    """Target encoding leaves an empty val split alone and still encodes train."""
    train = pd.DataFrame({"a": [1.0, 0.0, 1.0, 1.0]})
    out = apply_target_encoding_composite_fe(
        train,
        pd.DataFrame(),
        None,
        _empty_split_config(),
        np.array([1, 1, 2, 2]),
        None,
        np.array([1.0, 0.0, 1.0, 0.0]),
        np.arange(4),
        np.array([], int),
        None,
    )
    assert out[1].shape[0] == 0


def test_51_f2_latent_svd_empty_val_split() -> None:
    """Latent-SVD join leaves an empty val split alone instead of raising on ``.max()``."""
    train = pd.DataFrame({"a": [1.0, 0.0, 1.0, 1.0]})
    events = pd.DataFrame({"r": [1, 1, 2, 2, 3, 3], "c": [10, 11, 10, 12, 11, 12], "w": [1.0] * 6})
    cfg = _empty_split_config()
    out = apply_latent_interaction_svd_composite_fe(
        train,
        pd.DataFrame(),
        None,
        cfg,
        events,
        np.array([1, 1, 2, 3]),
        np.arange(4),
        np.array([], int),
        None,
    )
    assert out[1].shape[0] == 0


def test_51_f2_cross_sectional_empty_val_split() -> None:
    """Cross-sectional FE returns an empty (schema-less) val frame unchanged instead of raising ValueError."""
    train = pd.DataFrame({"s": [1, 1, 2, 2, 3, 3], "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    out = apply_cross_sectional_composite_fe(train, pd.DataFrame(), None, _empty_split_config())
    assert out[1].shape[0] == 0
    assert out[0].shape[1] > 2


def test_53_f1_xgb_shim_calls_callable_eval_metric() -> None:
    """A callable ``eval_metric`` reaches ``xgb.train`` as ``custom_metric`` and is invoked every round."""
    pytest.importorskip("xgboost")
    from mlframe.training.xgb_shim import XGBClassifierWithDMatrixReuse

    calls: list = []

    def my_metric(y_true, y_pred, sample_weight=None):  # type: ignore[no-untyped-def]
        """Counting metric."""
        calls.append(1)
        return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 3)), columns=list("xyz"))
    y = (X["x"] > 0).astype(int).to_numpy()
    m = XGBClassifierWithDMatrixReuse(n_estimators=3, eval_metric=my_metric, early_stopping_rounds=2, tree_method="hist", device="cpu")
    m.fit(X, y, eval_set=[(X, y)])
    assert len(calls) >= 1
