"""Local linear regression attention — fit OLS on each row's top-k neighbours and return regression coefficients as features.

Why this is fundamentally different from row-attention:
- Row-attention returns a weighted MEAN of neighbour targets (0th-order local estimate).
- Local linear regression returns the COEFFICIENTS of a local OLS fit (1st-order local estimate). The output is the per-feature gradient of y vs X computed locally.
- Boostings split on individual features but cannot compute local linear gradients natively — they would need many splits to approximate a smooth gradient.

For each query row, the output features are:
- ``β_0``: local intercept (analogous to y_mean but bias-corrected against features)
- ``β_1, ..., β_d``: local slopes (∂y/∂X_j at this query, estimated from k neighbours)
- ``r2``: how well the local linear model fits — high R² indicates a locally-smooth manifold; low R² indicates a decision boundary or noise region.

Output dimensionality: ``(d + 2)`` per row. For kin8nm d=8 → 10 features per row. Boostings can split on the slope coefficients to detect "regions where increasing X_3 increases y locally" — a structural pattern they can't synthesise from raw X alone.

Reference: locally-weighted regression / LOWESS (Cleveland 1979); local polynomial regression (Fan & Gijbels 1996).
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import polars as pl

from ._row_attention_ann import build_hnsw_index, query_topk
from ._utils import require_seed, validate_numeric_input

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)


_LOCAL_RIDGE_BLOCK_BYTES = 128 * 1024 * 1024  # budget for one block's (rows, k, d) float64 neighbour tensor


def _local_ridge_block(Xpool: np.ndarray, ypool: np.ndarray, topk_ids: np.ndarray, d: int, ridge_alpha: float, return_r2: bool, dtype: Any, n_out_cols: int, row_offset: int) -> np.ndarray:
    """Batched centred ridge fit for one block of anchors: ``[intercept, slopes, r2?]`` per anchor row (``row_offset`` only labels log lines).

    One ``np.linalg.solve`` batch over the block's ``(rows, k, d)`` neighbour tensors; a singular neighbourhood falls back to a per-row ``sklearn.Ridge`` fit.
    """
    from sklearn.linear_model import Ridge

    n_block = topk_ids.shape[0]
    out = np.zeros((n_block, n_out_cols), dtype=dtype)
    Xn_all = Xpool[topk_ids].astype(np.float64, copy=False)  # (N, k, d)
    yn_all = ypool[topk_ids].astype(np.float64, copy=False)  # (N, k)
    Xm = Xn_all.mean(axis=1)  # (N, d)
    ym = yn_all.mean(axis=1)  # (N,)
    Xc = Xn_all - Xm[:, None, :]
    yc = yn_all - ym[:, None]
    A = np.einsum("nki,nkj->nij", Xc, Xc)  # (N, d, d)
    A[:, np.arange(d), np.arange(d)] += ridge_alpha
    b = np.einsum("nki,nk->ni", Xc, yc)  # (N, d)
    try:
        beta = np.linalg.solve(A, b[:, :, None])[:, :, 0]  # (N, d)
        singular = ~np.all(np.isfinite(beta), axis=1)
    except np.linalg.LinAlgError:
        # At least one matrix is exactly singular: solve per-row, flag the failures for fallback.
        beta = np.zeros((n_block, d), dtype=np.float64)
        singular = np.zeros(n_block, dtype=bool)
        for q in range(n_block):
            try:
                beta[q] = np.linalg.solve(A[q], b[q])
            except np.linalg.LinAlgError as _sing_exc:  # noqa: PERF203 -- per-iteration fault isolation is intentional, not a hoisting candidate
                log_throttle(logger, "local_linear.solve_row", logging.WARNING, "local_linear: singular local system at anchor %d (%s); using the fallback", row_offset + q, _sing_exc)
                singular[q] = True
    intercept = ym - np.einsum("ni,ni->n", Xm, beta)
    out[:, 0] = intercept.astype(dtype, copy=False)
    out[:, 1 : 1 + d] = beta.astype(dtype, copy=False)
    if return_r2:
        pred = np.einsum("nki,ni->nk", Xn_all, beta) + intercept[:, None]
        ss_res = np.sum((yn_all - pred) ** 2, axis=1)
        ss_tot = np.sum((yn_all - ym[:, None]) ** 2, axis=1)
        out[:, 1 + d] = (1.0 - ss_res / np.maximum(ss_tot, 1e-12)).astype(dtype, copy=False)
    # Exact per-row fallback for any singular neighbourhood (matches the original behaviour).
    # ``qi`` (not ``q``): a plain-int ``q`` is already bound by the ``range(n_block)`` loop above,
    # and np.nonzero(...)[0] iterates np.intp -- reusing ``q`` here would clash the inferred type.
    for qi in np.nonzero(singular)[0]:
        out[qi, :] = 0.0
        Xn = Xpool[topk_ids[qi]]
        yn = ypool[topk_ids[qi]]
        model = Ridge(alpha=ridge_alpha, fit_intercept=True)
        try:
            model.fit(Xn, yn)
            out[qi, 0] = model.intercept_
            out[qi, 1 : 1 + d] = model.coef_
            if return_r2:
                pred_q = model.predict(Xn)
                ss_res_q = float(np.sum((yn - pred_q) ** 2))
                ss_tot_q = float(np.sum((yn - yn.mean()) ** 2))
                out[qi, 1 + d] = 1.0 - ss_res_q / max(ss_tot_q, 1e-12)
        except Exception as exc:  # pragma: no cover - degenerate fits
            logger.info("local_linear: fit failed on row %d (%s); leaving zeros", row_offset + int(qi), exc)
    return out


def _scaled_copies(standardize: bool, dtype: Any, fit_rows: np.ndarray, *apply_to: np.ndarray) -> list:
    """Copies of ``apply_to`` cast to ``dtype`` and scaled by a RobustScaler fit on ``fit_rows``; plain casts when ``standardize`` is off."""
    if not standardize:
        return [a.astype(dtype, copy=False) for a in apply_to]
    from sklearn.preprocessing import RobustScaler

    scaler = RobustScaler().fit(fit_rows)
    return [scaler.transform(a).astype(dtype, copy=False) for a in apply_to]


def compute_local_linear_attention(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: Optional[np.ndarray],
    splitter: Any,
    *,
    seed: int,
    k: int = 32,
    ridge_alpha: float = 1e-3,
    standardize: bool = True,
    return_r2: bool = True,
    column_prefix: str = "loclr",
    dtype: type = np.float32,
) -> pl.DataFrame:
    """Local linear regression features. For each row, find its top-k neighbours and fit ridge regression on (X_neighbours -> y_neighbours).

    Output features per row: [intercept, slope_per_input_column, optionally r2].
    Total cols = ``d + 1 + (1 if return_r2 else 0)``.

    Mode A (X_query=None): OOF for X_train - each row's local fit uses non-self neighbours (per splitter folds).
    Mode B (X_query!=None): full-train bank.

    Args:
        X_train: Training feature matrix.
        y_train: Training target, one value per row of ``X_train``.
        X_query: Query feature matrix (Mode B), or None for Mode A.
        splitter: Splitter defining the folds for Mode A.
        seed: Random seed.
        k: Number of neighbours in each local fit. Must exceed d+1 for a non-degenerate fit.
        ridge_alpha: L2 regularisation to keep OLS stable when neighbours are nearly co-linear. Small value (1e-3) preserves the linear-regression
            interpretation while preventing singular matrices.
        standardize: RobustScaler on X before neighbour search and regression. Otherwise high-variance features dominate distances.
        return_r2: If True, append the local R² of the linear fit as the last feature.
        column_prefix: Prefix of the output column names.
        dtype: Floating dtype of the computation and output.

    Returns:
        Polars DataFrame with the local-fit features for each row.
    """
    seed = require_seed(seed)
    validate_numeric_input(X_train, name="X_train", allow_fp16=True)
    if X_query is not None:
        validate_numeric_input(X_query, name="X_query", allow_fp16=True)
    n_train, d = X_train.shape
    if k < d + 2:
        raise ValueError(f"k={k} must be at least d+2={d+2} for a non-degenerate local fit.")

    # Standardise with a scaler fit on the rows that serve as the neighbour pool, never on the rows being encoded:
    # Mode B fits it on all of train and applies it to the query; Mode A refits it inside each fold on that fold's train part.
    X_query_s = None
    if X_query is not None:
        X_train_s, X_query_s = _scaled_copies(standardize, dtype, X_train, X_train, X_query)

    n_out_cols = d + 1 + (1 if return_r2 else 0)
    out_for_query = X_query is not None

    def _fit_and_extract(X_anchor: np.ndarray, X_neighbour_pool: np.ndarray, y_neighbour_pool: np.ndarray) -> np.ndarray:
        """For each anchor row, find k nearest in neighbour_pool, fit ridge, return [intercept, slopes, r2?].

        The ridge fit is a single BATCHED centred normal-equations solve over all anchor rows
        (``(N,k,d)`` neighbour blocks -> one ``np.linalg.solve`` batch), not a per-row ``sklearn.Ridge``
        object. Identical to ``Ridge(alpha, fit_intercept=True)`` up to float32 reduction order (~1e-6,
        i.e. float32 ULP on the cast outputs); 18-70x faster on production shapes (see
        ``_benchmarks/bench_local_linear_batched_ridge.py``). Rows whose normal matrix is singular fall
        back to a per-row ``sklearn.Ridge`` solve so degenerate neighbourhoods keep the exact path.
        """
        n_anchor = X_anchor.shape[0]
        out: np.ndarray = np.zeros((n_anchor, n_out_cols), dtype=dtype)
        # Build ANN index over the neighbour pool.
        index = build_hnsw_index(X_neighbour_pool, space="l2", M=16, ef_construction=100, num_threads=None, random_state=seed)
        topk_ids, _ = query_topk(index, X_anchor, k=min(k, int(X_neighbour_pool.shape[0])))
        # Process the anchors in blocks: the (N, k, d) float64 neighbour tensor and its centred copy are several times larger than the data
        # (N=50k, k=32, d=50 is ~640 MB per copy), so a block bounds the live memory without changing any result (09-F29).
        block = max(1, int(_LOCAL_RIDGE_BLOCK_BYTES // max(1, k * d * 8)))
        for start in range(0, n_anchor, block):
            stop = min(start + block, n_anchor)
            out[start:stop] = _local_ridge_block(X_neighbour_pool, y_neighbour_pool, topk_ids[start:stop], d, ridge_alpha, return_r2, dtype, n_out_cols, start)
        return out

    if not out_for_query:
        # Mode A: OOF for X_train.
        out: np.ndarray = np.full((n_train, n_out_cols), np.nan, dtype=dtype)  # NaN = no fold validated this row (06-F4)
        for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(X_train)):
            X_pool, X_anchor = _scaled_copies(standardize, dtype, X_train[tr_idx], X_train[tr_idx], X_train[va_idx])
            y_pool = y_train[tr_idx].astype(np.float32, copy=False)
            out[va_idx] = _fit_and_extract(X_anchor, X_pool, y_pool)
            logger.info("local_linear fold %d done (%d val rows)", fold_idx + 1, len(va_idx))
    else:
        # Mode B: single-pass.
        assert X_query_s is not None  # out_for_query is True only when X_query (hence X_query_s) is not None
        out = _fit_and_extract(X_query_s, X_train_s, y_train.astype(np.float32, copy=False))

    # Column names: intercept, slope per feature, r2.
    names = [f"{column_prefix}_intercept"]
    names.extend(f"{column_prefix}_slope_x{j}" for j in range(d))
    if return_r2:
        names.append(f"{column_prefix}_r2")
    return pl.DataFrame({name: out[:, i] for i, name in enumerate(names)})
