"""Distributional moments: 9 quantile LGBs → skew + kurtosis + tail-mass per row.

Iter 94 mechanism. Agent B #3 ranked. 3rd/4th moments are mathematically orthogonal to std (2nd).
"""
from __future__ import annotations
import logging
from typing import Any, Sequence
import numpy as np
import polars as pl
from ._utils import require_seed, validate_numeric_input

logger = logging.getLogger(__name__)
_QUANTILES = (0.05, 0.15, 0.25, 0.5, 0.75, 0.85, 0.95)


def bounded_upper_asymmetry(q05: np.ndarray, q50: np.ndarray, q95: np.ndarray) -> np.ndarray:
    """Upper-tail asymmetry ``(up - lo) / (up + lo)`` in [-1, 1] with ``up = q95 - q50`` and ``lo = q50 - q05``.

    The former ratio ``up / max(lo, 1e-9)`` exploded to ~1e8 when quantile boosters tied ``q05 == q50`` (06-F10); this form stays bounded and is 0 for a fully tied row (explicit zero-total branch).
    """
    up = np.maximum(np.asarray(q95, dtype=np.float64) - np.asarray(q50, dtype=np.float64), 0.0)
    lo = np.maximum(np.asarray(q50, dtype=np.float64) - np.asarray(q05, dtype=np.float64), 0.0)
    total = up + lo
    nondegenerate = total != 0.0  # NaN totals stay non-degenerate so missing quantiles still propagate NaN
    ratio = np.divide(up - lo, total, out=np.zeros_like(total), where=nondegenerate)
    return np.asarray(ratio, dtype=np.float32)


def compute_distributional_moments_features(
    X_train: Any, y_train: Any, X_query: Any=None, splitter: Any=None, *, seed: int, task: str="regression",
    quantiles: Sequence[float] = _QUANTILES, standardize: bool=True, column_prefix: str="distmom", dtype: type=np.float32,
) -> pl.DataFrame:
    """Fit one small LightGBM per quantile (7 quantile regressors, or 7 reweighted classifiers for binary), then derive skew/kurtosis/tail-asymmetry/tail-mass/median features from the predicted quantile spread per query row."""
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError("distributional_moments requires lightgbm") from exc
    seed = require_seed(seed)
    # _process's skew/kurtosis/tail-mass derivation hardcodes preds_q[:, 0]/[:, 2]/[:, 3]/[:, 4]/[:, 5]/[:, 6],
    # assuming exactly the 7-entry default ordering. A different-length quantiles crashes on the regression
    # path (IndexError) or silently zero-pads/misaligns on the binary path (gammas[:len(quantiles)] truncates
    # to gammas' own 7 entries).
    if len(quantiles) != 7:
        raise ValueError(f"distributional_moments requires exactly 7 quantiles (q05/q15/q25/q50/q75/q85/q95 by position); got {len(quantiles)}.")
    validate_numeric_input(X_train, name="X_train", allow_fp16=False)
    if X_query is not None:
        validate_numeric_input(X_query, name="X_query", allow_fp16=False)
    X_train_f = np.asarray(X_train, dtype=np.float32)
    y_train_f = np.asarray(y_train, dtype=np.float32).ravel()
    n_features_out = 5

    def _process(Xt, Xq, y_t, fold_seed):
        """Per-fold feature block: fit the per-quantile models on the train fold, predict on the query rows, sort each row's predictions to resolve quantile crossing, then compute the skew/kurtosis/tail proxies from the resulting quantile spread."""
        if standardize:
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler().fit(Xt)
            Xt_s = scaler.transform(Xt).astype(np.float32)
            Xq_s = scaler.transform(Xq).astype(np.float32)
        else:
            Xt_s, Xq_s = Xt, Xq
        preds_q = np.zeros((Xq_s.shape[0], len(quantiles)), dtype=np.float32)
        if task == "binary":
            # Binary: the reweighted classifiers are not quantiles of one distribution, so sorting them as quantiles has no meaning.
            # The quantile block is NaN and the moment features derived from it propagate NaN (09-F21).
            preds_q[:] = np.nan
        else:
            for i, a in enumerate(quantiles):
                m = lgb.LGBMRegressor(n_estimators=30, max_depth=3, learning_rate=0.1, objective="quantile", alpha=a, random_state=int(fold_seed) + i, verbose=-1, n_jobs=-1)
                m.fit(Xt_s, y_t)
                preds_q[:, i] = np.asarray(m.predict(Xq_s)).astype(np.float32)
        # Sort each row's predictions (in case quantile crossing)
        preds_q.sort(axis=1)
        q05 = preds_q[:, 0]; q25 = preds_q[:, 2]
        q50 = preds_q[:, 3]; q75 = preds_q[:, 4]; q85 = preds_q[:, 5]; q95 = preds_q[:, 6]
        iqr = np.maximum((q75 - q25).astype(np.float32), np.float32(1e-9))
        # Skewness (q95 + q05 - 2*q50) / IQR
        skew_proxy = ((q95 + q05 - 2 * q50) / iqr).astype(np.float32)
        # Kurtosis proxy (q95 - q05) / (q75 - q25)
        kurt_proxy = ((q95 - q05) / iqr).astype(np.float32)
        # Upper tail asymmetry
        upper_asym = bounded_upper_asymmetry(q05, q50, q95)
        # Tail mass (q95 - q85)
        tail_mass = (q95 - q85).astype(np.float32)
        return np.column_stack([skew_proxy, kurt_proxy, upper_asym, tail_mass, q50])

    def _make_df(feats):
        """Reshape the flat ``_process`` output block into named ``{prefix}_skew`` / ``_kurt`` / ``_upper_asym`` / ``_tail_mass`` / ``_q50`` columns."""
        cols = {}
        cols[f"{column_prefix}_skew"] = feats[:, 0].astype(dtype, copy=False)
        cols[f"{column_prefix}_kurt"] = feats[:, 1].astype(dtype, copy=False)
        cols[f"{column_prefix}_upper_asym"] = feats[:, 2].astype(dtype, copy=False)
        cols[f"{column_prefix}_tail_mass"] = feats[:, 3].astype(dtype, copy=False)
        cols[f"{column_prefix}_q50"] = feats[:, 4].astype(dtype, copy=False)
        return cols

    if X_query is not None:
        Xq = np.asarray(X_query, dtype=np.float32)
        return pl.DataFrame(_make_df(_process(X_train_f, Xq, y_train_f, seed)))
    if splitter is None:
        raise ValueError("Mode A requires splitter.")
    n_train = X_train_f.shape[0]
    out: np.ndarray = np.full((n_train, n_features_out), np.nan, dtype=dtype)  # NaN = no fold validated this row (06-F4)
    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X_train_f)):
        out[val_idx] = _process(X_train_f[train_idx], X_train_f[val_idx], y_train_f[train_idx], int(seed) + fold_idx * 100).astype(dtype, copy=False)
        logger.info("distributional_moments: fold %d done", fold_idx + 1)
    return pl.DataFrame(_make_df(out))
