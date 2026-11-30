"""Fisher-weighted residual band features.

Iter 81 mechanism. Info-theoretic agent's #3 ranked. Curvature-aware residual bands.

For each row, compute Fisher information proxy = ||∇p̂(x)||² via finite-difference gradient norm
of baseline LGB prediction w.r.t. input features. Weight residuals by sqrt(Fisher); quintile-band the
weighted residuals; emit weighted band id + per-band agg_y + raw Fisher + raw residual.

Train-side residuals (the statistic that sets the quantile-band thresholds) come from an inner-KFold(3)
OOF pass, not the full-fit model's in-sample predictions -- see ``_oof_train_predictions``.

Regression residual: a query row carries no label, so the band statistic cannot be ``|y - p|`` on the query side. For regression
both sides use the label-free proxy ``|p - median(y_train)|`` (prediction dispersion around the training median); classification uses
the probability residual. The train side keeps the same proxy on OOF predictions so the thresholds describe the rows they are applied to.

5 features. Second-order curvature info (none of iter 60-80 used it).
"""
from __future__ import annotations

import logging
from typing import Any, Literal, Optional

import numpy as np
import polars as pl

from . import _baseline_oof as _bo
from ._baseline_oof import fold_train_groups
from ._utils import require_seed, validate_numeric_input

logger = logging.getLogger(__name__)

# Cap on the vertically-stacked perturbation matrix (float32 elems). 64M ~ 256MB; above this
# fall back to the per-feature loop to bound peak RAM.
_MAX_STACK_ELEMS = 64_000_000


def _oof_train_predictions(Xt: np.ndarray, y_t: np.ndarray, is_binary: bool, seed: int, groups=None) -> np.ndarray:
    """Inner-KFold(3) OOF predictions on Xt, used ONLY for ``resid_train`` (the statistic that sets the
    quantile-band thresholds in ``compute_fisher_weighted_residual_features``). An in-sample prediction is
    close to y_t almost by construction (the model was just fit on these exact rows), which understates the
    true residual and biases which rows land in the high-weighted-residual bands -- the same leakage class
    already fixed for ``bidir_residual_band.py::_fit_baseline_predict``. The FULL-fit model used elsewhere
    in ``_process`` (for ``p_query``/``fisher_query``/``fisher_train``) is untouched: it must stay a single
    full fit since the Fisher-gradient probe and query path need that same model object. Falls back to a
    single in-sample fit when there are too few rows for a 3-fold inner split.
    """
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError("fisher_weighted_residual requires lightgbm") from exc

    def _fit_predict(X_fit: np.ndarray, y_fit: np.ndarray, X_pred: np.ndarray, rs: int) -> np.ndarray:
        """Fit a shallow LightGBM baseline on (X_fit, y_fit), return its predictions on X_pred."""
        if is_binary:
            m = lgb.LGBMClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=int(rs), verbose=-1, n_jobs=-1)
            m.fit(X_fit, y_fit.astype(np.int32))
            return np.asarray(m.predict_proba(X_pred))[:, 1].astype(np.float32)
        m = lgb.LGBMRegressor(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=int(rs), verbose=-1, n_jobs=-1)
        m.fit(X_fit, y_fit)
        return np.asarray(m.predict(X_pred)).astype(np.float32)

    n = Xt.shape[0]
    if n < 3:
        return _fit_predict(Xt, y_t, Xt, seed)

    preds = np.zeros(n, dtype=np.float32)
    for inner_idx, (in_tr, in_val) in enumerate(_bo.kfold_splits(Xt, 3, int(seed) + 11, groups)):
        preds[in_val] = _fit_predict(Xt[in_tr], y_t[in_tr], Xt[in_val], int(seed) + 7 + inner_idx)
    return preds


def _finite_difference_grad_norm(model, X: np.ndarray, is_binary: bool, eps: float) -> np.ndarray:
    """Finite-difference L2 norm of the model's prediction gradient per row (a Fisher-information proxy), batching all d per-feature perturbations into one stacked predict call when the stack fits under ``_MAX_STACK_ELEMS``, else falling back to d separate calls; both paths accumulate in the same feature order for bit-identical results."""
    n, d = X.shape
    if is_binary:
        p_base = model.predict_proba(X)[:, 1].astype(np.float32)
    else:
        p_base = model.predict(X).astype(np.float32)
    grad_sq_sum = np.zeros(n, dtype=np.float32)
    # Batched finite-difference: stack d copies of X into one (d*n, d) matrix, add eps to
    # block j's column j, then a SINGLE predict over the stack instead of d separate calls.
    # Bit-identical to the per-feature predict (tree models predict per-row independently);
    # amortizes LightGBM per-call overhead. Gated on stack size to bound peak RAM.
    stack_elems = d * n * d
    if stack_elems <= _MAX_STACK_ELEMS and d > 1:
        # No `.copy()`. `broadcast_to` gives a zero-stride view, and reshaping a non-contiguous broadcast
        # view cannot itself be a view -- numpy has already allocated a full, writeable, independent
        # (d*n, d) array by this point (verified: it shares no memory with X and is writeable). Copying it
        # again allocated a second one, so the transient peak was twice what `_MAX_STACK_ELEMS` budgets:
        # 1.02 GB rather than 512 MB at the cap, before `predict_proba`'s own (d*n, n_classes) output.
        stack = np.broadcast_to(X, (d, n, d)).reshape(d * n, d)
        if not stack.flags.writeable:  # n == 1: the reshape of the broadcast stays a read-only view
            stack = stack.copy()
        block_starts = np.arange(d) * n
        for j in range(d):
            stack[block_starts[j] : block_starts[j] + n, j] += eps
        if is_binary:
            p_plus_all = model.predict_proba(stack)[:, 1].astype(np.float32).reshape(d, n)
        else:
            p_plus_all = model.predict(stack).astype(np.float32).reshape(d, n)
        # Accumulate in the SAME sequential per-feature order as the fallback loop so the
        # float32 reduction order (and thus the result) is bit-identical, not pairwise-summed.
        contrib = (((p_plus_all - p_base[None, :]) / eps) ** 2).astype(np.float32)
        for j in range(d):
            grad_sq_sum += contrib[j]
    else:
        for j in range(d):
            X_plus = X.copy()
            X_plus[:, j] += eps
            if is_binary:
                p_plus = model.predict_proba(X_plus)[:, 1].astype(np.float32)
            else:
                p_plus = model.predict(X_plus).astype(np.float32)
            grad_sq_sum += ((p_plus - p_base) / eps) ** 2
    return np.sqrt(grad_sq_sum) + 1e-9


def _quantile_band_mask(values: np.ndarray, quantiles: np.ndarray, b: int, n_bands: int) -> np.ndarray:
    """Boolean mask of ``values`` falling in quantile band ``b``; the first and last bands are open toward the tails."""
    if b == 0:
        return np.asarray(values <= quantiles[b + 1])
    if b == n_bands - 1:
        return np.asarray(values > quantiles[b])
    return np.asarray((values > quantiles[b]) & (values <= quantiles[b + 1]))


def _fisher_feature_frame(feats: np.ndarray, column_prefix: str, dtype: type) -> dict[str, np.ndarray]:
    """Slice the ``_process`` output columns into a name-tagged dict (band/band_y_mean/fisher_norm/residual_proxy/weighted_residual), cast to the requested output dtype."""
    cols: dict[str, np.ndarray] = {}
    cols[f"{column_prefix}_band"] = feats[:, 0].astype(dtype, copy=False)
    cols[f"{column_prefix}_band_y_mean"] = feats[:, 1].astype(dtype, copy=False)
    cols[f"{column_prefix}_fisher_norm"] = feats[:, 2].astype(dtype, copy=False)
    cols[f"{column_prefix}_residual_proxy"] = feats[:, 3].astype(dtype, copy=False)
    cols[f"{column_prefix}_weighted_residual"] = feats[:, 4].astype(dtype, copy=False)
    return cols


def compute_fisher_weighted_residual_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: Optional[np.ndarray],
    splitter: Optional[Any] = None,
    *,
    seed: int,
    task: Literal["binary", "regression"] = "regression",
    n_bands: int = 5,
    eps: float = 0.05,
    standardize: bool = True,
    column_prefix: str = "fishres",
    dtype: type = np.float32,
) -> pl.DataFrame:
    """Fisher-weighted residual band features.

    Output: 5 features — weighted_band_id, agg_y_at_band, fisher_norm, raw_residual_proxy, weighted_residual_proxy.
    """
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError("fisher_weighted_residual requires lightgbm") from exc

    seed = require_seed(seed)
    validate_numeric_input(X_train, name="X_train", allow_fp16=False)
    if X_query is not None:
        validate_numeric_input(X_query, name="X_query", allow_fp16=False)

    X_train_f = np.asarray(X_train, dtype=np.float32)
    y_train_f = np.asarray(y_train, dtype=np.float32).ravel()
    n_features_out = 5

    def _process(Xt: np.ndarray, Xq: np.ndarray, y_t: np.ndarray, fold_seed: int, groups_t=None) -> np.ndarray:
        """Fit the baseline on the (optionally scaled) train fold, compute a residual proxy and Fisher-gradient norm per row, form the Fisher-weighted residual (``|residual| * sqrt(fisher_norm)``), bucket train rows into quantile bands of it, and assign each query row to a band + its aggregated y-mean plus its own Fisher/residual/weighted-residual values."""
        if standardize:
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler().fit(Xt)
            Xt_s = scaler.transform(Xt).astype(np.float32)
            Xq_s = scaler.transform(Xq).astype(np.float32)
        else:
            Xt_s = Xt
            Xq_s = Xq
        if task == "binary":
            model = lgb.LGBMClassifier(n_estimators=50, max_depth=3, learning_rate=0.1,
                                       random_state=int(fold_seed), verbose=-1, n_jobs=-1).fit(Xt_s, y_t.astype(np.int32))
            p_query = np.asarray(model.predict_proba(Xq_s))[:, 1].astype(np.float32)
            is_binary = True
            # Band thresholds come from the same label-free quantity the query rows are banded on: the entropy of the (out-of-fold) prediction.
            p_train_oof = _oof_train_predictions(Xt_s, y_t, is_binary, fold_seed, groups_t)
            p_train_c = np.clip(p_train_oof, 1e-6, 1 - 1e-6)
            resid_train = (-p_train_c * np.log(p_train_c) - (1 - p_train_c) * np.log(1 - p_train_c)).astype(np.float32)
            # Query "residual proxy": entropy of prediction (uncertainty).
            p_query_c = np.clip(p_query, 1e-6, 1 - 1e-6)
            resid_query = (-p_query_c * np.log(p_query_c) - (1 - p_query_c) * np.log(1 - p_query_c)).astype(np.float32)
        else:
            model = lgb.LGBMRegressor(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=int(fold_seed), verbose=-1, n_jobs=-1).fit(Xt_s, y_t)
            p_query = np.asarray(model.predict(Xq_s)).astype(np.float32)
            is_binary = False
            # Same quantity as the query proxy below, taken on out-of-fold predictions so the band thresholds describe the rows they are applied to.
            p_train_oof = _oof_train_predictions(Xt_s, y_t, is_binary, fold_seed, groups_t)
            resid_train = np.abs(p_train_oof - float(np.median(y_t))).astype(np.float32)
            # Query residual proxy: prediction variance proxy = |p_query - train_y_median|
            resid_query = np.abs(p_query - float(np.median(y_t))).astype(np.float32)

        # Fisher norm per train + query row.
        fisher_train = _finite_difference_grad_norm(model, Xt_s, is_binary, eps).astype(np.float32)
        fisher_query = _finite_difference_grad_norm(model, Xq_s, is_binary, eps).astype(np.float32)

        # Weighted residual = |residual| × sqrt(Fisher); use train to set band thresholds.
        weighted_train = resid_train * np.sqrt(fisher_train)
        weighted_query = resid_query * np.sqrt(fisher_query)

        quantiles = np.quantile(weighted_train, np.linspace(0.0, 1.0, n_bands + 1))
        # Global fallback for an empty band (tied weighted-residual values collapsing a quantile
        # boundary) -- 0.0 misleadingly reads as a genuinely low-residual band rather than "no data".
        band_y_mean = np.full(n_bands, float(y_t.mean()), dtype=np.float32)
        for b in range(n_bands):
            mask = _quantile_band_mask(weighted_train, quantiles, b, n_bands)
            if mask.sum() > 0:
                band_y_mean[b] = float(y_t[mask].mean())

        # Assign query rows to bands.
        query_band = np.zeros(weighted_query.shape[0], dtype=np.int32)
        for b in range(n_bands):
            query_band[_quantile_band_mask(weighted_query, quantiles, b, n_bands)] = b
        agg_y = band_y_mean[query_band].astype(np.float32)

        return np.column_stack([
            query_band.astype(np.float32),
            agg_y,
            fisher_query,
            resid_query,
            weighted_query.astype(np.float32),
        ])

    if X_query is not None:
        Xq = np.asarray(X_query, dtype=np.float32)
        feats = _process(X_train_f, Xq, y_train_f, seed)
        return pl.DataFrame(_fisher_feature_frame(feats, column_prefix, dtype))

    if splitter is None:
        raise ValueError("Mode A (X_query=None) requires a splitter.")
    n_train = X_train_f.shape[0]
    out: np.ndarray = np.full((n_train, n_features_out), np.nan, dtype=dtype)  # NaN = no fold validated this row (06-F4)
    splits = list(splitter.split(X_train_f))
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        feats = _process(X_train_f[train_idx], X_train_f[val_idx], y_train_f[train_idx], int(seed) + fold_idx * 100, groups_t=fold_train_groups(splitter, train_idx))
        out[val_idx] = feats.astype(dtype, copy=False)
        logger.info("fisher_weighted_residual: fold %d/%d done", fold_idx + 1, len(splits))

    return pl.DataFrame(_fisher_feature_frame(out, column_prefix, dtype))
