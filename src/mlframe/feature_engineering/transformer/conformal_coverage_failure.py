"""Conformal coverage-failure indicator on adjacent folds.

Iter 91 mechanism. Agent B #5 ranked.

Per query: find K=20 nearest OOF rows in train; for each neighbor, check if its true y fell in its
predicted α=0.2 conformal interval (binary). Emit fraction-covered + mean signed miscoverage direction.

5 features.
"""
from __future__ import annotations

from typing import Any
import logging
import numpy as np
import polars as pl
from ._utils import require_seed, validate_numeric_input

logger = logging.getLogger(__name__)


def compute_conformal_coverage_failure_features(
    X_train: Any, y_train: Any, X_query: Any=None, splitter: Any=None, *, seed: int, task: str="regression",
    k_neighbors: int=20, alpha: float=0.2, standardize: bool=True, column_prefix: str="ccf", dtype: type=np.float32,
) -> pl.DataFrame:
    """Split-conformal coverage-failure signal: for each query, how often (and in which direction) its K nearest
    calibration-half neighbours violated their own α-level conformal interval. Returns 5 columns:
    frac_covered, mean_signed_miscov, std_covered, n_uncovered, baseline_pred.
    """
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError("conformal_coverage_failure requires lightgbm") from exc
    from sklearn.neighbors import NearestNeighbors

    seed = require_seed(seed)
    validate_numeric_input(X_train, name="X_train", allow_fp16=False)
    if X_query is not None:
        validate_numeric_input(X_query, name="X_query", allow_fp16=False)
    X_train_f = np.asarray(X_train, dtype=np.float32)
    y_train_f = np.asarray(y_train, dtype=np.float32).ravel()
    n_features_out = 5

    def _process(Xt, Xq, y_t, fold_seed):
        """Fit the conformal model on train-half h1, build the coverage bank on held-out half h2, and score one query batch against its kNN neighbours in that bank."""
        if standardize:
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler().fit(Xt)
            Xt_s = scaler.transform(Xt).astype(np.float32)
            Xq_s = scaler.transform(Xq).astype(np.float32)
        else:
            Xt_s, Xq_s = Xt, Xq
        # Split train into 2 halves: fit on half1, get residuals on half2, compute α-quantile
        n = Xt_s.shape[0]
        # Tiny-train regime (n<4) empties h1 (n//2==0) or h2, then lgb.fit on empty raises opaquely and
        # downstream quantile/kNN produce garbage. Mirrors conformal_locally_adaptive.py's own guard for
        # the identical half-split pattern.
        if n < 4:
            return np.zeros((Xq_s.shape[0], n_features_out), dtype=np.float32)
        idx = np.arange(n)
        rng = np.random.default_rng(int(fold_seed))
        rng.shuffle(idx)
        h1, h2 = idx[: n // 2], idx[n // 2 :]
        # Coverage labels + the kNN bank use ONLY the held-out calib half h2: the conformal model is fit on h1, so h2 predictions are out-of-sample and the
        # coverage indicator is honest. Including h1's in-sample preds (which the model has memorised) would understate miscoverage and leak the fit into the bank.
        if task == "binary":
            m = lgb.LGBMClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=int(fold_seed), verbose=-1, n_jobs=-1).fit(Xt_s[h1], y_t[h1].astype(np.int32))
            preds_h2 = np.asarray(m.predict_proba(Xt_s[h2]))[:, 1].astype(np.float32)
            scores_h2 = np.abs(y_t[h2] - preds_h2)
            preds_query = np.asarray(m.predict_proba(Xq_s))[:, 1].astype(np.float32)
        else:
            m = lgb.LGBMRegressor(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=int(fold_seed), verbose=-1, n_jobs=-1).fit(Xt_s[h1], y_t[h1])
            preds_h2 = np.asarray(m.predict(Xt_s[h2])).astype(np.float32)
            scores_h2 = np.abs(y_t[h2] - preds_h2)
            preds_query = np.asarray(m.predict(Xq_s)).astype(np.float32)
        q = float(np.quantile(scores_h2, 1.0 - alpha))
        y_h2 = y_t[h2]
        Xt_s_h2 = Xt_s[h2]
        # Coverage status for each h2 row: did its true y fall within ±q of its out-of-sample prediction?
        bank_covered = (np.abs(y_h2 - preds_h2) <= q).astype(np.float32)
        bank_signed_miscov = np.where(np.abs(y_h2 - preds_h2) > q, np.sign(y_h2 - preds_h2), 0.0).astype(np.float32)
        k_eff = min(k_neighbors, Xt_s_h2.shape[0])
        nn = NearestNeighbors(n_neighbors=k_eff, n_jobs=-1).fit(Xt_s_h2)
        _, q_idx = nn.kneighbors(Xq_s)
        nbr_covered = bank_covered[q_idx]
        nbr_miscov = bank_signed_miscov[q_idx]
        frac_covered = nbr_covered.mean(axis=1).astype(np.float32)
        mean_signed_miscov = nbr_miscov.mean(axis=1).astype(np.float32)
        std_covered = nbr_covered.std(axis=1).astype(np.float32) + 1e-9
        n_uncov = (nbr_covered == 0).sum(axis=1).astype(np.float32)
        return np.column_stack([frac_covered, mean_signed_miscov, std_covered, n_uncov, preds_query])

    def _make_df(feats):
        """Assign column names to the 5 feature slots produced by ``_process``."""
        cols = {}
        cols[f"{column_prefix}_frac_covered"] = feats[:, 0].astype(dtype, copy=False)
        cols[f"{column_prefix}_mean_signed_miscov"] = feats[:, 1].astype(dtype, copy=False)
        cols[f"{column_prefix}_std_covered"] = feats[:, 2].astype(dtype, copy=False)
        cols[f"{column_prefix}_n_uncovered"] = feats[:, 3].astype(dtype, copy=False)
        cols[f"{column_prefix}_baseline_pred"] = feats[:, 4].astype(dtype, copy=False)
        return cols

    if X_query is not None:
        Xq = np.asarray(X_query, dtype=np.float32)
        feats = _process(X_train_f, Xq, y_train_f, seed)
        return pl.DataFrame(_make_df(feats))
    if splitter is None:
        raise ValueError("Mode A requires splitter.")
    n_train = X_train_f.shape[0]
    out: np.ndarray = np.full((n_train, n_features_out), np.nan, dtype=dtype)  # NaN = no fold validated this row (06-F4)
    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X_train_f)):
        out[val_idx] = _process(X_train_f[train_idx], X_train_f[val_idx], y_train_f[train_idx], int(seed) + fold_idx * 100).astype(dtype, copy=False)
        logger.info("conformal_coverage_failure: fold %d done", fold_idx + 1)
    return pl.DataFrame(_make_df(out))
