"""Entity/time-keyed FE (state_duration / recency_aggregation), applied at the same pre-encoding
point as ``_categorical_composite_fe.py`` -- both need ``group_ids``, which the suite already
resolves via the FeaturesAndTargetsExtractor but never threaded this far before.

Unlike the categorical composite steps, these are pure functions of (values, group_ids, order) with
NO fit-time state to persist: predict-time replay just re-runs the same computation against the
predict frame's own group_ids/timestamps (also resolved via the FTE). No metadata bookkeeping needed
beyond the config itself.

Per-entity state (duration counters, recency windows) restarts at each entity's own first row --
nothing carries over from a different entity or across the train/val/test split boundary.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd
import polars as pl

from mlframe.feature_engineering.recency_aggregation import per_group_recency_weighted_agg
from mlframe.feature_engineering.state_duration import time_since_state_change
from mlframe.utils.log_throttle import log_throttle
from ._composite_fe_shared import attach_new_columns, row_count

logger = logging.getLogger(__name__)


def _to_numpy_column(df: Any, col: str) -> Optional[np.ndarray]:
    """Return column ``col`` of ``df`` as a numpy array, or None if df/col is missing."""
    if df is None or col not in (df.columns if hasattr(df, "columns") else []):
        return None
    if isinstance(df, pl.DataFrame):
        return np.asarray(df[col].to_numpy())
    return np.asarray(df[col].to_numpy())


def apply_entity_time_composite_fe(
    train_df: Any,
    val_df: Any,
    test_df: Any,
    config: Any,
    group_ids: Optional[np.ndarray],
    timestamps: Any,
    train_idx: Optional[np.ndarray],
    val_idx: Optional[np.ndarray],
    test_idx: Optional[np.ndarray],
    metadata: Optional[dict] = None,
    verbose: int = 0,
) -> tuple:
    """Generate state_duration / recency_aggregation columns on train/val/test, opt-in per ``config``.

    When ``metadata`` is given, persists the exact column lists/params used so ``predict.py`` can
    replay identically via ``replay_entity_time_composite_fe`` without needing the original config
    object (which isn't otherwise available at predict time).

    ``group_ids``/``timestamps`` are FULL-LENGTH (pre-split) arrays aligned to the original input
    frame; sliced here by ``train_idx``/``val_idx``/``test_idx`` to align with each split's own rows.
    No-op entirely when ``group_ids`` is ``None`` (no FeaturesAndTargetsExtractor resolved a group key).
    """
    state_cols = list(getattr(config, "state_duration_columns", None) or [])
    recency_cols = list(getattr(config, "recency_aggregation_columns", None) or [])
    if group_ids is None or (not state_cols and not recency_cols) or train_df is None:
        return train_df, val_df, test_df

    if metadata is not None:
        _persist_entity_time_metadata(metadata, config, state_cols, recency_cols)

    group_ids = np.asarray(group_ids)
    ts_arr = np.asarray(timestamps) if timestamps is not None else None

    def _slice(idx: Optional[np.ndarray], n_rows: int):
        """Slice group_ids/timestamps down to ``idx``, or return None if idx doesn't match n_rows."""
        if idx is None:
            return None
        idx_arr = np.asarray(idx)
        if len(idx_arr) != n_rows:
            return None
        _g = group_ids[idx_arr] if len(group_ids) > int(idx_arr.max()) else None
        _t = ts_arr[idx_arr] if ts_arr is not None and len(ts_arr) > int(idx_arr.max()) else None
        return _g, _t

    # Per-entity state is computed within each split (audit 40-F26, documented choice): val and test rows start their entity's history at
    # their own first row, so no evaluation row sees training-era state. Carrying train history forward would shift the distributions
    # the model is scored on, so it is not done here; the trade-off is that early eval rows have shorter histories than train rows.
    _splits = {"train": (train_df, train_idx), "val": (val_df, val_idx), "test": (test_df, test_idx)}
    out: dict = {}
    for split_name, (df, idx) in _splits.items():
        if df is None:
            out[split_name] = None
            continue
        if row_count(df) == 0:
            # A split with no rows (val_size=0 / test_size=0) has nothing to add columns to; its idx is empty so ``.max()`` below would raise.
            out[split_name] = df
            continue
        sliced = _slice(idx, row_count(df))
        if sliced is None:
            # An unusable index for a split that has rows would leave that split without the new columns while the others gain them, a
            # schema drift that fails later in a feature-count check (40-F15). Refuse, naming the split.
            raise ValueError(f"entity-time FE: the {split_name} split has no row index aligned with group_ids (idx={None if idx is None else len(idx)}, rows={row_count(df)}); refusing an inconsistent schema across splits")
        g, t = sliced
        new_cols = _build_entity_time_columns(df, g, t, config, state_cols, recency_cols)

        out[split_name] = attach_new_columns(df, new_cols)
        if verbose and new_cols.shape[1] > 0:
            logger.info("apply_entity_time_composite_fe[%s]: added %d column(s)", split_name, new_cols.shape[1])

    return out["train"], out["val"], out["test"]


def _persist_entity_time_metadata(metadata: dict, config: Any, state_cols: list, recency_cols: list) -> None:
    """Record the exact state/recency column lists and params on ``metadata`` so predict-time replay matches fit."""
    metadata["state_duration_columns"] = state_cols
    metadata["state_duration_include_activation_count"] = bool(getattr(config, "state_duration_include_activation_count", False))
    metadata["recency_aggregation_columns"] = recency_cols
    metadata["recency_aggregation_scheme"] = str(getattr(config, "recency_aggregation_scheme", "poly") or "poly")
    _recency_param = getattr(config, "recency_aggregation_param", None)
    metadata["recency_aggregation_param"] = 1.0 if _recency_param is None else float(_recency_param)
    metadata["recency_aggregation_agg"] = str(getattr(config, "recency_aggregation_agg", "mean") or "mean")


def _build_entity_time_columns(df: Any, g: Any, t: Any, config: Any, state_cols: list, recency_cols: list) -> pd.DataFrame:
    """Compute the state-duration and recency-aggregation columns for one split's rows, failing soft per column."""
    new_cols = pd.DataFrame(index=range(row_count(df)))

    for col in state_cols:
        state_vals = _to_numpy_column(df, col)
        if state_vals is None:
            continue
        try:
            include_ac = bool(getattr(config, "state_duration_include_activation_count", False))
            result = time_since_state_change(state_vals, g, include_activation_count=include_ac)
            for out_name, out_vals in result.items():
                new_cols[f"{col}__{out_name}"] = out_vals
        except Exception:
            log_throttle(logger, "entity_time_fe_state_duration_failed", logging.ERROR, "apply_entity_time_composite_fe: state_duration step failed for column %r; skipping.", col, exc_info=True)

    for col in recency_cols:
        vals = _to_numpy_column(df, col)
        if vals is None:
            continue
        try:
            scheme = str(getattr(config, "recency_aggregation_scheme", "poly") or "poly")
            _recency_param = getattr(config, "recency_aggregation_param", None)
            param = 1.0 if _recency_param is None else float(_recency_param)
            agg = str(getattr(config, "recency_aggregation_agg", "mean") or "mean")
            recency_vals = per_group_recency_weighted_agg(
                np.asarray(vals, dtype=np.float64), g, agg=agg, order=t, scheme=scheme, param=param,
            )
            new_cols[f"{col}__recency_{agg}"] = recency_vals
        except Exception:
            log_throttle(logger, "entity_time_fe_recency_aggregation_failed", logging.ERROR, "apply_entity_time_composite_fe: recency_aggregation step failed for column %r; skipping.", col, exc_info=True)
    return new_cols


class _ReplayConfig:
    """Duck-typed config stand-in built from persisted ``metadata`` -- the real
    ``PreprocessingExtensionsConfig`` instance used at fit time isn't otherwise available at predict
    time (only its fitted artifacts are, via ``extensions_pipeline``/``datetime_methods``-style keys)."""

    def __init__(self, metadata: dict):
        self.state_duration_columns = metadata.get("state_duration_columns") or []
        self.state_duration_include_activation_count = metadata.get("state_duration_include_activation_count", False)
        self.recency_aggregation_columns = metadata.get("recency_aggregation_columns") or []
        self.recency_aggregation_scheme = metadata.get("recency_aggregation_scheme", "poly")
        self.recency_aggregation_param = metadata.get("recency_aggregation_param", 1.0)
        self.recency_aggregation_agg = metadata.get("recency_aggregation_agg", "mean")


def replay_entity_time_composite_fe(
    df: Any,
    metadata: dict,
    group_ids: Optional[np.ndarray],
    timestamps: Any,
    verbose: int = 0,
) -> Any:
    """Predict-time replay: identical computation to ``apply_entity_time_composite_fe``, no fit-time
    DISCOVERY state needed (pure function of the predict frame's own group_ids/timestamps) -- just the
    column lists/params persisted onto ``metadata`` at fit time."""
    if df is None or group_ids is None:
        return df
    config = _ReplayConfig(metadata)
    if not config.state_duration_columns and not config.recency_aggregation_columns:
        return df
    train, _, _ = apply_entity_time_composite_fe(
        df, None, None, config, group_ids, timestamps,
        train_idx=np.arange(row_count(df)), val_idx=None, test_idx=None, verbose=verbose,
    )
    return train


__all__ = ["apply_entity_time_composite_fe", "replay_entity_time_composite_fe"]
