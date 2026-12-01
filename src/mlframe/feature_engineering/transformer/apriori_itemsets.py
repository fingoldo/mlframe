"""Frequent itemset mining (Apriori) on discretized X with target-lift ranking.

Iter 98 mechanism. Agent A #3 ranked. Mammography rare-positive target.

Quantile-discretize X to 5 bins/feature; mine frequent itemsets via mlxtend FP-growth on train fold;
rank by lift against target; emit top-K itemsets as boolean features per query.
"""
from __future__ import annotations
import logging
from contextlib import contextmanager
from typing import Any, Iterator, Literal, Optional
import numpy as np
import polars as pl
from ._utils import require_seed, validate_numeric_input

logger = logging.getLogger(__name__)


@contextmanager
def _numpy_in1d_shim() -> Iterator[None]:
    """numpy>=2.0 removed ``in1d`` while mlxtend still calls it: provide ``np.in1d`` only for the duration of the mlxtend calls, then restore numpy.

    The numpy module is never left patched, so unrelated libraries probing ``hasattr(np, "in1d")`` see the real numpy outside this block.
    """
    installed = not hasattr(np, "in1d")
    if installed:
        np.in1d = np.isin  # type: ignore[attr-defined, assignment]  # noqa: NPY201 -- this IS the removed-API compat shim, not a use of the removed API
    try:
        yield
    finally:
        if installed:
            delattr(np, "in1d")


def _discretize(X_ref: np.ndarray, X_target: np.ndarray, n_bins: int) -> np.ndarray:
    """One-hot quantile-bin ``X_target`` using bin edges computed from ``X_ref``; all-NaN columns emit all-zero bin columns instead of propagating NaN."""
    d = X_ref.shape[1]
    bin_cols: list[np.ndarray] = []
    for j in range(d):
        # use nanquantile so a NaN-bearing column doesn't
        # poison every edge -> np.digitize then clamps every target row
        # to bin 0 -> the entire discretised feature collapses to a
        # constant. nanquantile returns NaN only when ALL inputs are
        # NaN; guard that explicitly.
        edges = np.nanquantile(X_ref[:, j], np.linspace(0, 1, n_bins + 1))
        if not np.all(np.isfinite(edges)):
            # Column is degenerate (all-NaN). Emit an all-zero set of
            # bin columns rather than letting NaN propagate downstream.
            bin_cols.extend(np.zeros(X_target.shape[0], dtype=bool) for _ in range(n_bins))
            continue
        target_bins = np.clip(np.digitize(X_target[:, j], edges[1:-1]), 0, n_bins - 1)
        bin_cols.extend(target_bins == b for b in range(n_bins))
    out: np.ndarray = np.array(bin_cols, dtype=bool).T  # (n_rows, d*n_bins)
    return out


def _itemset_lifts(frequent: Any, bin_matrix_train: np.ndarray, col_index: dict[str, int], y_t: np.ndarray, task: str) -> list[float]:
    """Score each frequent itemset by its target lift on the train slice (0.0 when the itemset matches no train row)."""
    if task == "binary":
        target_mean = float(y_t.mean())
    else:
        target_mean = float(np.median(y_t))
    lifts: list[float] = []
    for raw_itemset in frequent["itemsets"]:
        cols_idx = [col_index[it] for it in list(raw_itemset)]
        # AND over the itemset's columns in place: no (n_rows, k) fancy-index copy per itemset.
        mask_train = np.ones(bin_matrix_train.shape[0], dtype=bool)
        for c in cols_idx:
            mask_train &= bin_matrix_train[:, c]
        if mask_train.sum() == 0:
            lifts.append(0.0)
            continue
        if task == "binary":
            cond_mean = float(y_t[mask_train].mean())
            lift = max(cond_mean, 1e-6) / max(target_mean, 1e-6)
        else:
            cond_mean = float(np.mean(y_t[mask_train]))
            lift = abs(cond_mean - target_mean) / max(float(np.std(y_t)), 1e-9)
        lifts.append(lift)
    return lifts


def compute_apriori_itemsets_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: Optional[np.ndarray] = None,
    splitter: Optional[Any] = None,
    *,
    seed: int,
    task: Literal["binary", "regression"] = "regression",
    n_bins: int = 5,
    top_k: int = 8,
    min_support: float = 0.05,
    max_len: int = 3,
    standardize: bool = True,
    column_prefix: str = "apri",
    dtype: type = np.float32,
) -> pl.DataFrame:
    """Mine frequent itemsets on quantile-discretized X and emit top-K target-lift-ranked itemset membership as boolean features.

    Per fold: discretize each train-fold feature into ``n_bins`` quantile bins, mine frequent itemsets (up to ``max_len``
    items, support >= ``min_support``) via FP-growth, score each itemset by its lift against the target (conditional mean
    ratio for binary, conditional-vs-global mean gap normalized by y std for regression), then for each query row emit
    a 0/1 membership indicator for the top-K highest-lift itemsets plus the match count and the total number of frequent
    itemsets found. Falls back to all-zero indicators when FP-growth finds no frequent itemsets (e.g. min_support too high).

    Output: top_k boolean-membership columns + n_matched + n_frequent_total = top_k + 2 features.
    """
    if not standardize:
        raise NotImplementedError("compute_apriori_itemsets_features: standardize=False is not implemented")
    try:
        with _numpy_in1d_shim():
            import mlxtend  # noqa: F401 -- probe import to fail fast with a clear error if mlxtend is missing
            from mlxtend.frequent_patterns import fpgrowth
    except ImportError as exc:
        raise ImportError("apriori_itemsets requires mlxtend") from exc
    import pandas as pd

    seed = require_seed(seed)
    validate_numeric_input(X_train, name="X_train", allow_fp16=False)
    if X_query is not None:
        validate_numeric_input(X_query, name="X_query", allow_fp16=False)
    X_train_f = np.asarray(X_train, dtype=np.float32)
    y_train_f = np.asarray(y_train, dtype=np.float32).ravel()
    n_features_out = top_k + 2

    def _process(Xt, Xq, y_t):
        """Discretize the fold, mine frequent itemsets on the train slice, rank by target lift, and emit top-K membership indicators for the query rows."""
        # Discretize
        bin_matrix_train = _discretize(Xt, Xt, n_bins)
        bin_matrix_query = _discretize(Xt, Xq, n_bins)
        col_names = [f"f{j}_b{b}" for j in range(Xt.shape[1]) for b in range(n_bins)]
        # O(1) name->index map: every itemset's column indices were resolved via
        # ``col_names.index(it)`` (O(M) scan, M=d*n_bins) per item, in both the
        # lift loop and the top-K emit loop. The dict makes them O(1) lookups
        # (bit-identical indices). ~8-18x on the resolution work at d=30..100.
        col_index = {name: i for i, name in enumerate(col_names)}
        # Build pandas DataFrame for mlxtend
        df_train = pd.DataFrame(bin_matrix_train, columns=col_names)
        try:
            with _numpy_in1d_shim():
                frequent = fpgrowth(df_train, min_support=min_support, use_colnames=True, max_len=max_len)
        except Exception as exc:
            # Logged so a genuine fpgrowth crash (mlxtend version mismatch, malformed input) is
            # distinguishable from the legitimate "no frequent itemsets found" case -- both
            # previously looked identical to the caller (an all-zero-feature fallback).
            logger.info("apriori_itemsets: fpgrowth failed (%s); falling back to all-zero features", exc)
            frequent = pd.DataFrame()
        if frequent.empty:
            # Fallback
            top_indicators_q = np.zeros((Xq.shape[0], top_k), dtype=np.float32)
            n_matched = np.zeros(Xq.shape[0], dtype=np.float32)
            return np.column_stack([top_indicators_q, n_matched, np.zeros(Xq.shape[0], dtype=np.float32)])
        lifts = _itemset_lifts(frequent, bin_matrix_train, col_index, y_t, task)
        # Sort by lift, take top_k.
        # lexsort with itemset-index tiebreak so tied
        # lifts (rare items often saturate) give deterministic top-K.
        _lifts_arr = np.asarray(lifts)
        order = np.lexsort((np.arange(len(_lifts_arr)), -_lifts_arr))[:top_k]
        top_indicators_q = np.zeros((Xq.shape[0], top_k), dtype=np.float32)
        for k_i, idx in enumerate(order):
            itemset = list(frequent.iloc[idx]["itemsets"])
            cols_idx = [col_index[it] for it in itemset]
            top_indicators_q[:, k_i] = np.all(bin_matrix_query[:, cols_idx], axis=1).astype(np.float32)
        # Pad with zeros if fewer itemsets than top_k
        n_matched = top_indicators_q.sum(axis=1).astype(np.float32)
        return np.column_stack([top_indicators_q, n_matched, np.full(Xq.shape[0], float(len(frequent)), dtype=np.float32)])

    def _make_df(feats):
        """Split the flat ``_process`` output into named itemset-membership/count columns."""
        cols = {}
        for k in range(top_k):
            cols[f"{column_prefix}_itemset{k}"] = feats[:, k].astype(dtype, copy=False)
        cols[f"{column_prefix}_n_matched"] = feats[:, top_k].astype(dtype, copy=False)
        cols[f"{column_prefix}_n_frequent_total"] = feats[:, top_k + 1].astype(dtype, copy=False)
        return cols

    if X_query is not None:
        Xq = np.asarray(X_query, dtype=np.float32)
        return pl.DataFrame(_make_df(_process(X_train_f, Xq, y_train_f)))
    if splitter is None:
        raise ValueError("Mode A requires splitter.")
    n_train = X_train_f.shape[0]
    out: np.ndarray = np.full((n_train, n_features_out), np.nan, dtype=dtype)  # NaN = no fold validated this row (06-F4)
    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X_train_f)):
        out[val_idx] = _process(X_train_f[train_idx], X_train_f[val_idx], y_train_f[train_idx]).astype(dtype, copy=False)
        logger.info("apriori_itemsets: fold %d done", fold_idx + 1)
    return pl.DataFrame(_make_df(out))
