"""Anchor-based attention: K-means anchors in X-space, per-row soft assignment + per-anchor target aggregation.

Differs from row-attention (per-query top-k over the full train pool): anchors are a FIXED small set of K centroids learned from X. Each row's features are
(a) softmax-weighted similarity to all K anchors, (b) the per-anchor target aggregates (y_mean / y_std). Output is (n_rows, K * (1 + n_aggregates)).

Why this complements row-attention:
- Row-attention is local-per-query (top-k nearest, can miss global structure when local neighbourhood is degenerate).
- Anchor-attention is GLOBAL: each row gets a fingerprint of where it sits relative to the K modes of the X-distribution.
- For datasets with a few latent clusters (different risk profiles in diabetes, different mass categories in mammography), anchor features expose cluster-membership
  directly. Boostings can then split on "row is close to anchor 7" without having to rediscover that anchor via repeated axis-aligned splits.

Leakage discipline:
- Mode A (X_query is None): K-means is refit per fold on X_train[train_idx]; per-anchor y aggregates computed from y_train[train_idx] only; val-fold rows scored
  against the fold's anchors (anchors NEVER see val-fold rows or their y).
- Mode B (X_query is given): K-means fit once on full X_train; aggregates from full y_train; query rows scored against fixed anchors. Train-only key-bank discipline.

Hyperparams:
- n_anchors: 16-64 typically (much smaller than k in row-attention since anchors are global).
- softmax_temp: controls hard-vs-soft assignment to anchors. Lower temp -> hard clustering features.
- aggregate: per-anchor y statistics (y_mean, y_std, count, y_q10, y_q90).

Reference: this is essentially "soft K-means target encoding" — equivalent to a single-layer attention over a learned codebook (the centroids), where the codebook
is trained UNSUPERVISED (K-means) but the values (per-anchor y stats) come from the targets. Closes a gap in the frozen-mechanism toolkit (no existing iter
implemented anchor-style features).
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import polars as pl

from ._utils import require_seed, validate_numeric_input
from ._squared_dists_shared import squared_dists as _squared_dists

logger = logging.getLogger(__name__)

_VALID_AGGS = ("y_mean", "y_std", "count", "y_q10", "y_q90")


def _fit_anchors(X: np.ndarray, n_anchors: int, seed: int) -> np.ndarray:
    """Fit K-means anchors on X. Falls back to MiniBatchKMeans for large N."""
    from sklearn.cluster import KMeans, MiniBatchKMeans
    n_samples = X.shape[0]
    if n_samples > 20_000:
        km = MiniBatchKMeans(n_clusters=n_anchors, random_state=seed, n_init=3, batch_size=2048, max_iter=100)
    else:
        km = KMeans(n_clusters=n_anchors, random_state=seed, n_init=5, max_iter=100)
    km.fit(X)
    return np.asarray(km.cluster_centers_.astype(np.float32, copy=False))


def _reference_anchors_raw(X_train_f: np.ndarray, *, n_anchors: int, standardize: bool, seed: int) -> np.ndarray:
    """Anchors of the full-train fit (the same ones Mode B uses), expressed in raw feature space, as the cross-fold column reference."""
    from sklearn.preprocessing import RobustScaler
    if standardize:
        scaler = RobustScaler().fit(X_train_f)
        anchors = _fit_anchors(scaler.transform(X_train_f).astype(np.float32), n_anchors=n_anchors, seed=seed)
        return np.asarray(scaler.inverse_transform(anchors), dtype=np.float32)
    return _fit_anchors(X_train_f, n_anchors=n_anchors, seed=seed)


def _align_to_reference(anchors_raw: np.ndarray, reference_raw: np.ndarray) -> np.ndarray:
    """Hungarian permutation ``perm`` such that ``anchors_raw[perm[j]]`` is the fold anchor matched to reference anchor ``j``."""
    from scipy.optimize import linear_sum_assignment
    cost = _squared_dists(np.asarray(reference_raw, dtype=np.float32), np.asarray(anchors_raw, dtype=np.float32))
    _, col = linear_sum_assignment(np.nan_to_num(cost, nan=1e18))
    return np.asarray(col, dtype=np.intp)


def _compute_anchor_aggregates(y_train: np.ndarray, assignments: np.ndarray, n_anchors: int, aggregates: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Compute per-anchor target aggregates given hard assignment train_rows->nearest_anchor.

    Returns dict of arrays, each of shape (n_anchors,). Anchors with empty membership get y_mean=global_mean, y_std=global_std (degenerate-safe fallback).
    """
    global_mean = float(y_train.mean())
    global_std = float(y_train.std() + 1e-9)
    out: dict[str, np.ndarray] = {}
    for agg in aggregates:
        out[agg] = np.zeros(n_anchors, dtype=np.float32)
    for a in range(n_anchors):
        mask = assignments == a
        if not mask.any():
            for agg in aggregates:
                if agg == "y_mean":
                    out[agg][a] = global_mean
                elif agg == "y_std":
                    out[agg][a] = global_std
                elif agg == "count":
                    out[agg][a] = 0.0
                elif agg in ("y_q10", "y_q90"):
                    out[agg][a] = global_mean
            continue
        y_a = y_train[mask]
        for agg in aggregates:
            if agg == "y_mean":
                out[agg][a] = float(y_a.mean())
            elif agg == "y_std":
                out[agg][a] = float(y_a.std() + 1e-9)
            elif agg == "count":
                out[agg][a] = float(mask.sum())
            elif agg == "y_q10":
                out[agg][a] = float(np.quantile(y_a, 0.1))
            elif agg == "y_q90":
                out[agg][a] = float(np.quantile(y_a, 0.9))
    return out


def _score_rows_against_anchors(X: np.ndarray, anchors: np.ndarray, anchor_aggs: dict[str, np.ndarray], softmax_temp: float, n_anchors: int) -> dict[str, np.ndarray]:
    """For each row in X, compute softmax-weighted similarity to all anchors AND per-anchor target features (broadcast soft-assignment * aggregate)."""
    # Negative squared euclidean as similarity; softmax over anchors per row.
    dists = _squared_dists(X, anchors)  # (n, K)
    logits = -dists / max(softmax_temp, 1e-9)
    logits -= logits.max(axis=1, keepdims=True)  # numerical stability
    exp_l = np.exp(logits)
    weights = exp_l / exp_l.sum(axis=1, keepdims=True)  # (n, K)

    out: dict[str, np.ndarray] = {"similarity": weights.astype(np.float32)}  # (n, K)
    for agg, agg_vec in anchor_aggs.items():
        # Each row's aggregate feature = sum over anchors of (weight * anchor's agg value).
        out[agg] = (weights @ agg_vec).astype(np.float32)  # (n,)
    return out


def _validate_anchor_args(aggregate: tuple[str, ...], n_anchors: int, softmax_temp: float) -> None:
    """Reject empty or unknown aggregates and out-of-range anchor count or temperature."""
    if not aggregate:
        raise ValueError("aggregate must be a non-empty tuple.")
    for agg in aggregate:
        if agg not in _VALID_AGGS:
            raise ValueError(f"aggregate item {agg!r} not in {_VALID_AGGS}.")
    if n_anchors < 2:
        raise ValueError(f"n_anchors must be >= 2; got {n_anchors}.")
    if softmax_temp <= 0:
        raise ValueError(f"softmax_temp must be > 0; got {softmax_temp}.")


def _score_query_rows(
    X_train_f: np.ndarray,
    y_train_f: np.ndarray,
    X_query: np.ndarray,
    *,
    aggregate: tuple[str, ...],
    n_anchors: int,
    softmax_temp: float,
    standardize: bool,
    seed: int,
) -> dict[str, np.ndarray]:
    """Mode B: fit anchors and aggregates on the full train set, then score ``X_query`` rows against them."""
    from sklearn.preprocessing import RobustScaler
    Xq = np.asarray(X_query, dtype=np.float32)
    if standardize:
        scaler_full = RobustScaler().fit(X_train_f)
        Xt_std = scaler_full.transform(X_train_f).astype(np.float32)
        Xq_std = scaler_full.transform(Xq).astype(np.float32)
    else:
        Xt_std = X_train_f
        Xq_std = Xq
    anchors = _fit_anchors(Xt_std, n_anchors=n_anchors, seed=seed)
    # Hard assignment of train rows to nearest anchor for aggregate computation.
    train_dists = _squared_dists(Xt_std, anchors)
    # np.argmin returns 0 on all-NaN rows (numpy>=1.18),
    # silently bucketing NaN-bearing rows under anchor 0 and
    # contaminating anchor 0's per-row aggregate. Use np.nanargmin,
    # which raises only when an entire row is all-NaN; that case is
    # data corruption deserving a loud error rather than a silent
    # bucket-to-0.
    train_assign = np.nanargmin(train_dists, axis=1)
    anchor_aggs = _compute_anchor_aggregates(y_train_f, train_assign, n_anchors=n_anchors, aggregates=aggregate)
    return _score_rows_against_anchors(Xq_std, anchors, anchor_aggs, softmax_temp=softmax_temp, n_anchors=n_anchors)


def _score_fold_rows(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    aggregate: tuple[str, ...],
    n_anchors: int,
    softmax_temp: float,
    standardize: bool,
    seed: int,
    reference_raw: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Mode A, one fold: fit anchors and aggregates on the fold's train rows only, then score the validation rows.

    With ``reference_raw`` the fold's anchors are permuted (Hungarian match in raw space) so column ``a`` is the same cluster in every fold and in Mode B.
    """
    from sklearn.preprocessing import RobustScaler
    if standardize:
        scaler = RobustScaler().fit(X_tr)
        X_tr_s = scaler.transform(X_tr).astype(np.float32)
        X_va_s = scaler.transform(X_va).astype(np.float32)
    else:
        X_tr_s = X_tr
        X_va_s = X_va
    anchors = _fit_anchors(X_tr_s, n_anchors=n_anchors, seed=seed)
    if reference_raw is not None:
        raw = np.asarray(scaler.inverse_transform(anchors), dtype=np.float32) if standardize else anchors
        anchors = anchors[_align_to_reference(raw, reference_raw)]
    train_dists = _squared_dists(X_tr_s, anchors)
    # Same NaN-poisoned-row bucket-to-0 bug Mode B's np.nanargmin above already guards against --
    # plain np.argmin returns 0 on an all-NaN row, silently contaminating anchor 0's aggregate.
    train_assign = np.nanargmin(train_dists, axis=1)
    anchor_aggs = _compute_anchor_aggregates(y_tr, train_assign, n_anchors=n_anchors, aggregates=aggregate)
    return _score_rows_against_anchors(X_va_s, anchors, anchor_aggs, softmax_temp=softmax_temp, n_anchors=n_anchors)


def compute_anchor_attention(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: Optional[np.ndarray],
    splitter: Optional[Any] = None,
    *,
    seed: int,
    n_anchors: int = 32,
    softmax_temp: float = 1.0,
    aggregate: tuple[str, ...] = ("y_mean", "y_std"),
    standardize: bool = True,
    column_prefix: str = "anchor",
    dtype: type = np.float32,
) -> pl.DataFrame:
    """Anchor-based attention features.

    Mode A (X_query is None): OOF on X_train via ``splitter``. Anchors refit per-fold on X_train[train_idx]; aggregates from y_train[train_idx]; val rows scored.
    Mode B (X_query given): Anchors fit on full X_train; aggregates from full y_train; X_query rows scored. Splitter ignored.

    Output columns (per row): {n_anchors} per-anchor similarity columns + {len(aggregate)} softmax-weighted
    aggregate columns (one column per aggregate, pooled across all anchors -- not per-anchor).
    Total = n_anchors + len(aggregate) features.

    For n_anchors=32, aggregate=('y_mean','y_std'): 32 + 2 = 34 columns.
    """
    seed = require_seed(seed)
    validate_numeric_input(X_train, name="X_train", allow_fp16=False)
    if X_query is not None:
        validate_numeric_input(X_query, name="X_query", allow_fp16=False)
    _validate_anchor_args(aggregate, n_anchors, softmax_temp)

    X_train_f = np.asarray(X_train, dtype=np.float32)
    y_train_f = np.asarray(y_train, dtype=np.float32).ravel()

    def _build_output(scores_per_row: dict[str, np.ndarray], n_rows: int) -> dict[str, np.ndarray]:
        """Slice the per-anchor similarity matrix and per-row soft-aggregate scores into a name-tagged output dict (``{prefix}_sim_a{k}`` per anchor, ``{prefix}_{agg}_soft`` per aggregate), cast to the requested output dtype."""
        out: dict[str, np.ndarray] = {}
        sim = scores_per_row["similarity"]  # (n_rows, K)
        for a in range(n_anchors):
            out[f"{column_prefix}_sim_a{a}"] = sim[:, a].astype(dtype, copy=False)
        for agg in aggregate:
            agg_vec = scores_per_row[agg]  # (n_rows,)
            out[f"{column_prefix}_{agg}_soft"] = agg_vec.astype(dtype, copy=False)
        return out

    if X_query is not None:
        scores = _score_query_rows(
            X_train_f, y_train_f, X_query, aggregate=aggregate, n_anchors=n_anchors, softmax_temp=softmax_temp, standardize=standardize, seed=seed
        )
        cols = _build_output(scores, n_rows=scores["similarity"].shape[0])
        return pl.DataFrame(cols)

    # Mode A: OOF per-fold.
    if splitter is None:
        raise ValueError("Mode A (X_query=None) requires a splitter.")
    n_train = X_train_f.shape[0]
    out_cols: dict[str, np.ndarray] = {}
    for a in range(n_anchors):
        out_cols[f"{column_prefix}_sim_a{a}"] = np.full(n_train, np.nan, dtype=dtype)
    for agg in aggregate:
        out_cols[f"{column_prefix}_{agg}_soft"] = np.full(n_train, np.nan, dtype=dtype)

    reference_raw = _reference_anchors_raw(X_train_f, n_anchors=n_anchors, standardize=standardize, seed=seed)
    splits = list(splitter.split(X_train_f))
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        scores = _score_fold_rows(
            X_train_f[train_idx],
            y_train_f[train_idx],
            X_train_f[val_idx],
            aggregate=aggregate,
            n_anchors=n_anchors,
            softmax_temp=softmax_temp,
            standardize=standardize,
            seed=int(seed) + fold_idx,
            reference_raw=reference_raw,
        )
        sim = scores["similarity"]
        for a in range(n_anchors):
            out_cols[f"{column_prefix}_sim_a{a}"][val_idx] = sim[:, a].astype(dtype, copy=False)
        for agg in aggregate:
            out_cols[f"{column_prefix}_{agg}_soft"][val_idx] = scores[agg].astype(dtype, copy=False)
        logger.info("anchor_attention: fold %d/%d done (n_train=%d, n_val=%d, n_anchors=%d)", fold_idx + 1, len(splits), len(train_idx), len(val_idx), n_anchors)

    return pl.DataFrame(out_cols)
