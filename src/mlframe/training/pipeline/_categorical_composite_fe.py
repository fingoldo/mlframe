"""Categorical composite FE (powerset concat / auto MI-grouped concat), applied BEFORE
categorical encoding inside ``_phase_fit_pipeline`` -- see ``PreprocessingExtensionsConfig``'s
docstring for why this can't live inside ``apply_preprocessing_extensions`` (its numeric-only
gate would drop a string composite column before any downstream step saw it).

Persists the exact groups/columns used at fit time onto ``metadata`` so ``predict.py`` can replay
byte-identical composites without re-running MI-scoring (``auto_concat_categorical_groups``) or
re-deriving the source column list (schema drift immune, matches the ``datetime_methods`` pattern).
"""
from __future__ import annotations

import logging
from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd
import polars as pl

from mlframe.feature_engineering.categorical_group_concat import auto_concat_categorical_groups, concat_categorical_group
from mlframe.feature_engineering.categorical_powerset_concat import categorical_powerset_concat
from mlframe.training.strategies import get_polars_cat_columns
from ._composite_fe_shared import attach_new_columns

logger = logging.getLogger(__name__)

COMPOSITE_SEPARATOR = "_"


def _detect_cat_columns(df: Any) -> List[str]:
    """Detect categorical/object/string column names of df, working for both polars and pandas."""
    if isinstance(df, pl.DataFrame):
        return get_polars_cat_columns(df)
    if hasattr(df, "select_dtypes"):
        try:
            return [str(c) for c in df.select_dtypes(include=["category", "object", "string"]).columns.tolist()]
        except Exception as exc:
            logger.warning("_detect_cat_columns: select_dtypes probe failed: %s", exc)
            return []
    return []


def _to_pandas_view(df: Any, columns: Sequence[str]) -> Optional[pd.DataFrame]:
    """Zero-copy-ish pandas view of just ``columns`` (falls back to a full conversion for polars)."""
    if df is None:
        return None
    if isinstance(df, pl.DataFrame):
        return df.select(columns).to_pandas()
    return df[list(columns)]


def _attach_auto_group_composites(train_df: Any, val_df: Any, test_df: Any, train_cat_pd: pd.DataFrame, cat_cols: list, y_train: np.ndarray, config: Any, metadata: dict, verbose: int) -> tuple:
    """Discover the categorical groups worth concatenating and attach them to every split, or to none of them."""
    try:
        _min_mi_gain = float(getattr(config, "categorical_group_concat_min_mi_gain", 0.0) or 0.0)
        _max_group_size = getattr(config, "categorical_group_concat_max_group_size", None)
        _, groups = auto_concat_categorical_groups(
            train_cat_pd, columns=cat_cols, y=np.asarray(y_train),
            separator=COMPOSITE_SEPARATOR, min_mi_gain=_min_mi_gain, max_group_size=_max_group_size,
        )
        _multi_col_groups = [g for g in groups if len(g) >= 2]
        if _multi_col_groups:
            # Compute every split's new columns FIRST, only attach once all splits succeed -- a val/test
            # column-selection failure partway through must not leave train_df mutated while val_df/test_df
            # aren't (schema-drifted splits), so the whole group is atomic: all splits or none.
            _pending_new_cols = {}
            for _split_name, _df in (("train", train_df), ("val", val_df), ("test", test_df)):
                if _df is None:
                    continue
                _pd_view = train_cat_pd if _split_name == "train" else _to_pandas_view(_df, cat_cols)
                if _pd_view is None:
                    continue
                _new_cols = pd.DataFrame(index=_pd_view.index)
                for _group in _multi_col_groups:
                    if not all(c in _pd_view.columns for c in _group):
                        continue
                    _fname = f"concat_group__{COMPOSITE_SEPARATOR.join(_group)}"
                    _composed = concat_categorical_group(_pd_view, columns=_group, separator=COMPOSITE_SEPARATOR, feature_name=_fname)
                    _new_cols[_fname] = pd.Categorical(_composed[_fname].to_numpy())
                _pending_new_cols[_split_name] = _new_cols
            if "train" in _pending_new_cols:
                train_df = attach_new_columns(train_df, _pending_new_cols["train"])
            if "val" in _pending_new_cols:
                val_df = attach_new_columns(val_df, _pending_new_cols["val"])
            if "test" in _pending_new_cols:
                test_df = attach_new_columns(test_df, _pending_new_cols["test"])
            # Persist the replay config only once every split got its columns (51-F3): metadata must not claim a step that did not run.
            metadata["categorical_group_concat_auto_groups"] = _multi_col_groups
            if verbose:
                logger.info("apply_categorical_composite_fe: auto-discovered %d composite group(s): %s", len(_multi_col_groups), _multi_col_groups)
    except Exception:
        metadata.pop("categorical_group_concat_auto_groups", None)
        logger.warning("apply_categorical_composite_fe: categorical_group_concat_auto step failed; skipping.", exc_info=True)
    return train_df, val_df, test_df


def _attach_powerset_composites(train_df: Any, val_df: Any, test_df: Any, train_cat_pd: pd.DataFrame, cat_cols: list, config: Any, metadata: dict, verbose: int) -> tuple:
    """Attach the powerset concatenations of the categorical columns to every split."""
    try:
        _max_order = int(getattr(config, "categorical_powerset_concat_max_order", 2) or 2)
        # Compute every split's columns FIRST and attach only once all three succeeded: attaching as we went left train with the composite
        # columns while val/test failed to get them, and the except returned that mixed state (40-F16). A split that has rows but lacks the
        # source columns is a failure, so the whole step is skipped and every split stays as it came in.
        _pending: dict = {}
        for _split_name, _df in (("train", train_df), ("val", val_df), ("test", test_df)):
            if _df is None:
                continue
            _pd_view = train_cat_pd if _split_name == "train" else _to_pandas_view(_df, cat_cols)
            if _pd_view is None:
                if _split_name == "train":
                    continue
                raise ValueError(f"powerset composites: the {_split_name} split lacks the source columns {list(cat_cols)}; refusing an inconsistent schema")
            _powerset_out = categorical_powerset_concat(_pd_view, columns=cat_cols, separator=COMPOSITE_SEPARATOR, max_order=_max_order)
            _pending[_split_name] = _powerset_out.drop(columns=list(cat_cols))
        if "train" in _pending:
            train_df = attach_new_columns(train_df, _pending["train"])
        if "val" in _pending:
            val_df = attach_new_columns(val_df, _pending["val"])
        if "test" in _pending:
            test_df = attach_new_columns(test_df, _pending["test"])
        # Persist the replay config only after every split succeeded (51-F3).
        metadata["categorical_powerset_concat_columns"] = list(cat_cols)
        metadata["categorical_powerset_concat_max_order"] = _max_order
        if verbose:
            logger.info("apply_categorical_composite_fe: powerset-concat over %d source column(s), max_order=%d", len(cat_cols), _max_order)
    except Exception:
        metadata.pop("categorical_powerset_concat_columns", None)
        metadata.pop("categorical_powerset_concat_max_order", None)
        logger.warning("apply_categorical_composite_fe: categorical_powerset_concat step failed; skipping.", exc_info=True)
    return train_df, val_df, test_df


def apply_categorical_composite_fe(
    train_df: Any,
    val_df: Any,
    test_df: Any,
    config: Any,
    y_train: Optional[np.ndarray],
    metadata: dict,
    verbose: int = 0,
) -> tuple:
    """Generate powerset / auto-grouped categorical composite columns on train/val/test, opt-in per ``config``.

    No-op (returns inputs unchanged) when neither step is enabled, when ``train_df`` carries no
    categorical columns, or when the detected categorical column count exceeds
    ``config.categorical_composite_max_source_columns`` (WARN, not raise -- a wide-schema caller
    just doesn't get this optional step rather than hitting a 2^n blowup or an O(n^2) MI-scoring pass).
    """
    _powerset_on = bool(getattr(config, "categorical_powerset_concat_enabled", False))
    _auto_group_on = bool(getattr(config, "categorical_group_concat_auto_enabled", False))
    if not (_powerset_on or _auto_group_on) or train_df is None:
        return train_df, val_df, test_df

    cat_cols = _detect_cat_columns(train_df)
    if len(cat_cols) < 2:
        return train_df, val_df, test_df

    _max_source_cols_cfg = getattr(config, "categorical_composite_max_source_columns", None)
    _max_source_cols = 12 if _max_source_cols_cfg is None else int(_max_source_cols_cfg)
    if len(cat_cols) > _max_source_cols:
        logger.warning(
            "apply_categorical_composite_fe: %d categorical column(s) exceeds "
            "categorical_composite_max_source_columns=%d; skipping (avoids a powerset blowup / "
            "O(n^2) MI-scoring pass). Narrow the schema or raise the cap explicitly.",
            len(cat_cols), _max_source_cols,
        )
        return train_df, val_df, test_df

    train_cat_pd = _to_pandas_view(train_df, cat_cols)
    if train_cat_pd is None:
        return train_df, val_df, test_df

    if _auto_group_on and y_train is not None and len(y_train) == train_cat_pd.shape[0]:
        train_df, val_df, test_df = _attach_auto_group_composites(train_df, val_df, test_df, train_cat_pd, cat_cols, y_train, config, metadata, verbose)

    if _powerset_on:
        train_df, val_df, test_df = _attach_powerset_composites(train_df, val_df, test_df, train_cat_pd, cat_cols, config, metadata, verbose)

    return train_df, val_df, test_df


def replay_categorical_composite_fe(df: Any, metadata: dict, verbose: int = 0) -> Any:
    """Predict-time replay: re-materialize the exact composite columns fit-time persisted, without
    re-running MI-scoring (auto groups) or re-deriving the source column list (powerset)."""
    if df is None:
        return df

    _auto_groups = metadata.get("categorical_group_concat_auto_groups") or []
    _powerset_cols = metadata.get("categorical_powerset_concat_columns") or []
    if not _auto_groups and not _powerset_cols:
        return df

    _all_source_cols = sorted({c for g in _auto_groups for c in g} | set(_powerset_cols))
    _present = [c for c in _all_source_cols if c in (df.columns if hasattr(df, "columns") else [])]
    if not _present:
        return df
    _pd_view = _to_pandas_view(df, _present)
    if _pd_view is None:
        return df

    new_cols = pd.DataFrame(index=_pd_view.index)
    for _group in _auto_groups:
        if not all(c in _pd_view.columns for c in _group):
            continue
        _fname = f"concat_group__{COMPOSITE_SEPARATOR.join(_group)}"
        _composed = concat_categorical_group(_pd_view, columns=_group, separator=COMPOSITE_SEPARATOR, feature_name=_fname)
        new_cols[_fname] = pd.Categorical(_composed[_fname].to_numpy())

    _powerset_present = [c for c in _powerset_cols if c in _pd_view.columns]
    if len(_powerset_present) >= 2:
        _max_order = int(metadata.get("categorical_powerset_concat_max_order", 2) or 2)
        _powerset_out = categorical_powerset_concat(_pd_view, columns=_powerset_present, separator=COMPOSITE_SEPARATOR, max_order=_max_order)
        for c in _powerset_out.columns:
            if c not in _powerset_present:
                new_cols[c] = _powerset_out[c].to_numpy()

    if verbose:
        logger.info("replay_categorical_composite_fe: replayed %d composite column(s)", new_cols.shape[1])
    return attach_new_columns(df, new_cols)


__all__ = ["apply_categorical_composite_fe", "replay_categorical_composite_fe"]
