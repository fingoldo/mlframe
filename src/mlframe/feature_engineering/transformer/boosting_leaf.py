"""Boosting-leaf encoding: GBDT+LR pattern adapted as a transformer-style FE block.

The classic Facebook GBDT+LR trick (He et al. 2014, "Practical Lessons from Predicting Clicks on Ads at Facebook") fits a small gradient-boosted ensemble, takes
each row's leaf-index per tree as a categorical feature, then one-hots them as inputs to a linear model. The leaves are *learned discriminative partitions* — each
tree's decision path encodes a piecewise-constant slice of the input space that's predictive for the target.

This module adapts the same idea as auxiliary features for downstream boostings (CB / XGB / LGB):

1. Fit a small LightGBM (defaults: 50 trees, depth=4) on `(X_train, y_train)`.
2. Extract leaf indices for train (via OOF KFold to avoid leak) and for test (single-pass).
3. Optional one-hot encoding; otherwise pass leaf indices as ordinal features (LGB/CB handle these natively).
4. Return as polars DataFrame for downstream concatenation.

Why this is "transformer-like": each tree's leaf assignment is effectively a soft cluster-membership signal — analogous to a learned discrete-attention head over
the input space. Multiple trees == multi-head attention with learned partitions.

Why this helps boostings: the auxiliary boosting's leaves capture global interactions that any single downstream tree may need many splits to approximate. The
downstream model gets pre-computed "this row belongs to subspace X" features for free. Famously this lifts LR by 3-5% AUC on Facebook's data; for boostings the
lift is smaller but typically still positive when the auxiliary boosting is small and diverse from the downstream one.

Reference: He et al. 2014 (Facebook GBDT+LR); Cheng & Koc 2016 (Wide & Deep).
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import polars as pl
from sklearn.model_selection import KFold

from ._utils import require_seed, validate_numeric_input

logger = logging.getLogger(__name__)


def _leaf_value_table(booster: Any, n_trees: int, n_leaf_slots: int) -> np.ndarray:
    """Per-tree leaf output values as a ``(n_trees, n_leaf_slots)`` float64 table, indexed by LightGBM's leaf index.

    Read from ``booster.dump_model()``: each leaf node carries its ``leaf_index`` and ``leaf_value``. Slots a tree never fills stay 0.0.
    """
    table = np.zeros((n_trees, n_leaf_slots), dtype=np.float64)
    for t, tree_info in enumerate(booster.dump_model()["tree_info"][:n_trees]):
        stack = [tree_info["tree_structure"]]
        while stack:
            node = stack.pop()
            if "leaf_index" in node:
                table[t, int(node["leaf_index"])] = float(node["leaf_value"])
            else:
                stack.append(node["left_child"])
                stack.append(node["right_child"])
    return table


def _leaf_values_for_rows(table: np.ndarray, leaf_idx: np.ndarray) -> np.ndarray:
    """Map each ``(row, tree)`` leaf index to that leaf's output value; returns a float64 array of the same shape as ``leaf_idx``."""
    tree_ids = np.arange(leaf_idx.shape[1])[None, :]
    values: np.ndarray = np.asarray(table[tree_ids, leaf_idx], dtype=np.float64)
    return values


def compute_boosting_leaf_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: Optional[np.ndarray],
    *,
    seed: int,
    task: str = "auto",
    n_estimators: int = 50,
    max_depth: int = 4,
    learning_rate: float = 0.1,
    n_splits: int = 5,
    splitter: Optional[Any] = None,
    encoding: str = "ordinal",
    column_prefix: str = "leaf",
    dtype: type = np.float32,
) -> pl.DataFrame:
    """Boosting-leaf encoding: fits a small LightGBM, extracts per-row leaf indices, returns them as features.

    Mode A (``X_query is None``): produces OOF leaf indices for train rows via KFold (each row's leaf comes from a boosting NOT trained on it).
    Mode B (``X_query is not None``): single-pass — fits one LightGBM on full `(X_train, y_train)`, extracts leaves for `X_query`. The train output is also returned
    on the same logic (Mode A pattern for `X_train`, Mode B for `X_query`); call the function twice if you only need one side.

    Args:
        X_train: Training feature matrix.
        y_train: Training target, one value per row of ``X_train``.
        X_query: Query feature matrix (Mode B), or None for Mode A.
        seed: Random seed for the boosting and the default KFold.
        task: "auto" (infer from y), "regression", or "binary". Auto: binary iff y has exactly 2 unique values.
        n_estimators: Number of trees in the auxiliary boosting. Small (50) is right: we want a diverse-from-downstream signal, not an over-fitted clone.
        max_depth: Depth cap. depth=4 gives max 16 leaves per tree, cluster granularity comparable to a typical kNN k=16-32.
        learning_rate: Shrinkage of the auxiliary boosting.
        n_splits: KFold n_splits for OOF leaf extraction on train, used only when ``splitter`` is omitted. 5 is standard.
        splitter: Optional pre-built sklearn-compatible splitter for Mode A's OOF leaf extraction (overrides ``n_splits``'s internal ``KFold``), so an
            orchestrating pipeline can align this mechanism's fold boundaries with its own outer fold structure. ``None`` (default) uses
            ``KFold(n_splits, shuffle=True, random_state=seed)``.
        encoding: "ordinal" (default, return each row's leaf OUTPUT VALUE per tree as float, model-independent of the leaf numbering) or "onehot" (explode
            the leaf indices to a binary indicator matrix; faster for linear downstream models, ballooning for tree downstream so default is ordinal).
        column_prefix: Prefix of the output column names.
        dtype: Floating dtype of the output.

    Returns:
        Polars DataFrame of shape ``(N, n_estimators)`` for ordinal encoding (one leaf-output-value column per tree, named ``{column_prefix}_t{tree_id}``) or
        ``(N, sum_per_tree_leaves)`` for onehot. Rows are for the X_query input if provided, else for X_train (OOF); row order matches that input.
    """
    import lightgbm as lgb
    seed = require_seed(seed)
    validate_numeric_input(X_train, name="X_train", allow_fp16=True)
    if X_query is not None:
        validate_numeric_input(X_query, name="X_query", allow_fp16=True)
        if X_query.shape[1] != X_train.shape[1]:
            raise ValueError(f"X_query has d={X_query.shape[1]} but X_train has d={X_train.shape[1]}.")
    if y_train.shape[0] != X_train.shape[0]:
        raise ValueError(f"y_train len {y_train.shape[0]} != X_train rows {X_train.shape[0]}.")
    if encoding not in ("ordinal", "onehot"):
        raise ValueError(f"encoding must be 'ordinal' or 'onehot'; got {encoding!r}.")

    if task == "auto":
        unique_y = np.unique(y_train[~np.isnan(y_train)] if y_train.dtype.kind == "f" else y_train)
        task = "binary" if len(unique_y) == 2 else "regression"

    def _make_model():
        """Construct a fresh LGBM classifier or regressor (per resolved ``task``) with the shared hyperparameters, leaf count capped at ``2**max_depth`` (and 63, LightGBM's default ceiling)."""
        if task == "binary":
            return lgb.LGBMClassifier(
                n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
                random_state=seed, verbose=-1, n_jobs=-1, num_leaves=min(2**max_depth, 63),
            )
        return lgb.LGBMRegressor(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
            random_state=seed, verbose=-1, n_jobs=-1, num_leaves=min(2**max_depth, 63),
        )

    n_leaf_slots = min(2**max_depth, 63)
    if X_query is None:
        # Mode A (OOF on train). Each fold's values come from that fold's own model, so the value table is built per model.
        leaf_out = np.full((X_train.shape[0], n_estimators), -1, dtype=np.int32)  # -1 = no fold validated this row: no leaf
        value_out = np.full((X_train.shape[0], n_estimators), np.nan, dtype=np.float64)
        effective_splitter = splitter if splitter is not None else KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold_train_idx, fold_val_idx in effective_splitter.split(X_train):
            model = _make_model()
            model.fit(X_train[fold_train_idx], y_train[fold_train_idx])
            fold_leaf = model.predict(X_train[fold_val_idx], pred_leaf=True).astype(np.int32, copy=False)
            leaf_out[fold_val_idx] = fold_leaf
            table = _leaf_value_table(model.booster_, fold_leaf.shape[1], max(n_leaf_slots, int(fold_leaf.max()) + 1))
            value_out[fold_val_idx] = _leaf_values_for_rows(table, fold_leaf)
    else:
        # Mode B (single fit on full train, predict on X_query).
        model = _make_model()
        model.fit(X_train, y_train)
        leaf_out = model.predict(X_query, pred_leaf=True).astype(np.int32, copy=False)
        table = _leaf_value_table(model.booster_, leaf_out.shape[1], max(n_leaf_slots, int(leaf_out.max()) + 1))
        value_out = _leaf_values_for_rows(table, leaf_out)

    n_rows = leaf_out.shape[0]
    n_trees = leaf_out.shape[1]

    if encoding == "ordinal":
        col_names = [f"{column_prefix}_t{i}" for i in range(n_trees)]
        return pl.DataFrame({name: value_out[:, idx].astype(dtype, copy=False) for idx, name in enumerate(col_names)})

    # one-hot encoding: the column set is fixed by the model (every leaf id 0..num_leaves-1 of every tree), not by the data, so Mode A and Mode B frames
    # have identical names and widths regardless of which leaves a given row set happens to reach.
    n_leaf_ids = n_leaf_slots
    onehot_cols = []
    onehot_names = []
    for t in range(n_trees):
        for leaf in range(n_leaf_ids):
            onehot_cols.append((leaf_out[:, t] == leaf).astype(dtype, copy=False))
            onehot_names.append(f"{column_prefix}_t{t}_l{leaf}")
    if not onehot_cols:
        # All trees degenerate; return a single zero column rather than an empty frame so downstream concat doesn't break.
        return pl.DataFrame({f"{column_prefix}_degenerate": np.zeros(n_rows, dtype=dtype)})
    return pl.DataFrame({name: col for name, col in zip(onehot_names, onehot_cols)})
