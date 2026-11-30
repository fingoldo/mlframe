"""Cross-sectional-neighbor FE (``feature_engineering.cross_sectional_neighbors``), applied at the
same pre-encoding point as ``_categorical_composite_fe.py``/``_entity_time_composite_fe.py``.

Unlike those two, this trick's key ("snapshot") is a COLUMN already present in the frame (e.g.
``time_id``), not a side-array threaded from the FeaturesAndTargetsExtractor -- so it's purely
column-declaration-driven (mirrors ``tfidf_columns``) and needs no group_ids/timestamps plumbing.
No fit-time state either: it's a pure function of (snapshot_col, feature_cols) present in the
frame, so predict-time replay just re-runs the same computation, config persisted onto metadata.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import pandas as pd
import polars as pl

from mlframe.feature_engineering.cross_sectional_neighbors import compute_cross_sectional_neighbor_features
from mlframe.utils.log_throttle import log_throttle
from ._composite_fe_shared import attach_new_columns, row_count

logger = logging.getLogger(__name__)


def _to_pandas(df: Any) -> Optional[pd.DataFrame]:
    """Convert a polars DataFrame to pandas; pass through pandas/None unchanged."""
    if df is None:
        return None
    if isinstance(df, pl.DataFrame):
        return df.to_pandas()
    return df


def apply_cross_sectional_composite_fe(
    train_df: Any,
    val_df: Any,
    test_df: Any,
    config: Any,
    metadata: Optional[dict] = None,
    verbose: int = 0,
) -> tuple:
    """Generate cross-sectional-neighbor columns on train/val/test, opt-in per ``config``.

    No-op when ``config.cross_sectional_neighbors_snapshot_col`` is unset or when it or any declared
    ``cross_sectional_neighbors_feature_cols`` is missing from a split's schema. A split with fewer than ``k+1``
    distinct snapshots uses a reduced k; one with a single snapshot gets NaN neighbor aggregates.
    """
    snapshot_col = getattr(config, "cross_sectional_neighbors_snapshot_col", None)
    feature_cols = list(getattr(config, "cross_sectional_neighbors_feature_cols", None) or [])
    if not snapshot_col or not feature_cols or train_df is None:
        return train_df, val_df, test_df

    _k = getattr(config, "cross_sectional_neighbors_k", None)
    k = 10 if _k is None else int(_k)
    agg_stats = getattr(config, "cross_sectional_neighbors_agg_stats", None)
    agg_stats = ("mean", "std") if agg_stats is None or len(agg_stats) == 0 else tuple(agg_stats)

    # effective_k is derived from TRAIN alone and shared across all splits (a per-split k would silently
    # give val/test a different neighbor radius than what the model was fit on) -- a split with too few
    # of its own snapshots to support it degrades further, with an explicit WARN, rather than silently.
    pd_train = _to_pandas(train_df)
    if pd_train is None or not (snapshot_col in pd_train.columns and all(c in pd_train.columns for c in feature_cols)):
        # Upstream steps can prune the snapshot key or feature columns from every split before this one; then there is
        # nothing to compute and every split keeps its schema, as documented above.
        return train_df, val_df, test_df
    train_n_snapshots = pd_train[snapshot_col].nunique()
    # A replay carries the k the model was fitted with; recomputing it from the serving batch gave a different neighbour radius (40-F17).
    _fitted_k = getattr(config, "_fitted_effective_k", None)
    effective_k = int(_fitted_k) if _fitted_k is not None else min(k, max(train_n_snapshots - 1, 0))

    if metadata is not None:
        metadata["cross_sectional_neighbors_snapshot_col"] = snapshot_col
        metadata["cross_sectional_neighbors_feature_cols"] = feature_cols
        metadata["cross_sectional_neighbors_k"] = k
        metadata["cross_sectional_neighbors_effective_k"] = effective_k
        metadata["cross_sectional_neighbors_agg_stats"] = list(agg_stats)

    out: dict = {}
    for split_name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        if df is None:
            out[split_name] = None
            continue
        if row_count(df) == 0:
            # An empty split (val_size=0 / test_size=0) carries no schema (``pd.DataFrame()``), so the snapshot-column check below would raise.
            out[split_name] = df
            continue
        pd_df = _to_pandas(df)
        if pd_df is None or snapshot_col not in pd_df.columns or not all(c in pd_df.columns for c in feature_cols):
            # The model is fit on the neighbor columns, so a split that cannot produce them would reach predict with a
            # different schema. Fail here, at the boundary, rather than let the mismatch surface later as a shape error.
            raise ValueError(
                f"apply_cross_sectional_composite_fe: split {split_name!r} lacks snapshot column {snapshot_col!r} "
                f"or feature columns {feature_cols}; the train split has them, so this split cannot match its schema."
            )
        n_snapshots = pd_df[snapshot_col].nunique()
        # A split with a single snapshot has no neighbors: it still gets the full column set (NaN aggregates, distance_ratio 1.0)
        # so its schema matches the train frame the model was fit on.
        split_k = max(min(effective_k, n_snapshots - 1), 1)
        if split_k < effective_k:
            log_throttle(
                logger,
                "cross_sectional_fe_forced_k",
                logging.WARNING,
                "apply_cross_sectional_composite_fe[%s]: only %d distinct snapshot(s) (< effective_k=%d + 1 "
                "derived from train); forcing k=%d for this split.",
                split_name, n_snapshots, effective_k, split_k,
            )
        # No try/except: a failed neighbor computation must surface. Swallowing it returned the split with its raw
        # schema, which is the train/test column mismatch this step was built to prevent.
        result = compute_cross_sectional_neighbor_features(
            pd_df, snapshot_col=snapshot_col, feature_cols=feature_cols, k=split_k, agg_stats=agg_stats,
        )
        new_cols = result.to_pandas() if isinstance(result, pl.DataFrame) else result
        new_cols = new_cols.reset_index(drop=True)
        out[split_name] = attach_new_columns(df, new_cols)
        if verbose:
            logger.info("apply_cross_sectional_composite_fe[%s]: added %d column(s)", split_name, new_cols.shape[1])

    return out["train"], out["val"], out["test"]


class _ReplayConfig:
    """Replays this FE step's config from fitted-pipeline metadata (for inference-time reapplication)."""

    def __init__(self, metadata: dict):
        self.cross_sectional_neighbors_snapshot_col = metadata.get("cross_sectional_neighbors_snapshot_col")
        self.cross_sectional_neighbors_feature_cols = metadata.get("cross_sectional_neighbors_feature_cols") or []
        self.cross_sectional_neighbors_k = metadata.get("cross_sectional_neighbors_k", 10)
        self._fitted_effective_k = metadata.get("cross_sectional_neighbors_effective_k")
        _agg_stats = metadata.get("cross_sectional_neighbors_agg_stats")
        self.cross_sectional_neighbors_agg_stats = ["mean", "std"] if _agg_stats is None or len(_agg_stats) == 0 else _agg_stats


def replay_cross_sectional_composite_fe(df: Any, metadata: dict, verbose: int = 0) -> Any:
    """Predict-time replay: identical computation, config persisted onto ``metadata`` at fit time."""
    if df is None:
        return df
    config = _ReplayConfig(metadata)
    if not config.cross_sectional_neighbors_snapshot_col:
        return df
    train, _, _ = apply_cross_sectional_composite_fe(df, None, None, config, metadata=None, verbose=verbose)
    return train


__all__ = ["apply_cross_sectional_composite_fe", "replay_cross_sectional_composite_fe"]
