"""Counterfactual feature substitution: per-feature substitute with the train-fold global median, predict delta.

Iter 78 mechanism. Adversarial agent's #2 ranked.

For each feature j: substitute x[j] with the global median of x[j] over the train fold (a cheap, always-in-distribution
stand-in for the originally-envisioned per-leaf conditional median of a depth-3 LGB tree, deliberately simplified from
the first implementation of this mechanism for per-call speed — see the ``simplified: use global median`` comment at
the substitution site); re-predict with baseline; record Δ_j = p_substituted - p_original. Emit aggregates: top-k Δ
magnitudes, signed sum, L2 norm.

5 features per row.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Literal, Optional

import numpy as np
import polars as pl

from ._utils import require_seed, validate_numeric_input

logger = logging.getLogger(__name__)

# Cap on the vertically-stacked perturbation matrix (in float32 elements ~ 4 bytes each).
# 64M elems ~ 256MB; above this we fall back to the per-feature loop to avoid an oversized copy.
_MAX_STACK_ELEMS = 64_000_000


def _counterfactual_feats_to_cols(feats: np.ndarray, column_prefix: str, dtype: type) -> dict[str, np.ndarray]:
    """Reshape the flat ``_process`` output block into named ``{prefix}_max_abs`` / ``_signed_sum`` / ``_l2_norm`` / ``_topk_abs_mean`` / ``_argmax_feat`` columns."""
    cols: dict[str, np.ndarray] = {}
    cols[f"{column_prefix}_max_abs"] = feats[:, 0].astype(dtype, copy=False)
    cols[f"{column_prefix}_signed_sum"] = feats[:, 1].astype(dtype, copy=False)
    cols[f"{column_prefix}_l2_norm"] = feats[:, 2].astype(dtype, copy=False)
    cols[f"{column_prefix}_topk_abs_mean"] = feats[:, 3].astype(dtype, copy=False)
    cols[f"{column_prefix}_argmax_feat"] = feats[:, 4].astype(dtype, copy=False)
    return cols


def compute_counterfactual_substitution_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: Optional[np.ndarray],
    splitter: Optional[Any] = None,
    *,
    seed: int,
    task: Literal["binary", "regression"] = "regression",
    top_k: int = 3,
    standardize: bool = True,
    column_prefix: str = "cfact",
    dtype: type = np.float32,
) -> pl.DataFrame:
    """Counterfactual substitution features: per-feature global-median substitution delta.

    Output: 5 features — max_abs_delta, signed_sum_delta, l2_norm_delta, top_k_abs_mean, argmax_feature_id.
    """
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError("counterfactual_substitution requires lightgbm") from exc

    seed = require_seed(seed)
    validate_numeric_input(X_train, name="X_train", allow_fp16=False)
    if X_query is not None:
        validate_numeric_input(X_query, name="X_query", allow_fp16=False)

    X_train_f = np.asarray(X_train, dtype=np.float32)
    y_train_f = np.asarray(y_train, dtype=np.float32).ravel()
    n_features_out = 5

    def _process(Xt: np.ndarray, Xq: np.ndarray, y_t: np.ndarray, fold_seed: int) -> np.ndarray:
        """Per-fold feature block: fit a baseline LightGBM, then for every feature j substitute the global train median and re-predict (batched into one stacked ``predict`` call when the perturbation matrix fits under ``_MAX_STACK_ELEMS``, else a per-feature loop) to get the per-feature prediction delta; aggregate into max-abs / signed-sum / L2-norm / top-k-mean / argmax-feature."""
        if standardize:
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler().fit(Xt)
            Xt_s = scaler.transform(Xt).astype(np.float32)
            Xq_s = scaler.transform(Xq).astype(np.float32)
        else:
            Xt_s = Xt
            Xq_s = Xq
        d = Xt_s.shape[1]
        if task == "binary":
            model = lgb.LGBMClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=int(fold_seed), verbose=-1, n_jobs=-1)
            model.fit(Xt_s, y_t.astype(np.int32))
            pred_orig = np.asarray(model.predict_proba(Xq_s))[:, 1].astype(np.float32)
            global_medians = np.median(Xt_s, axis=0).astype(np.float32)
        else:
            model = lgb.LGBMRegressor(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=int(fold_seed), verbose=-1, n_jobs=-1)
            model.fit(Xt_s, y_t)
            pred_orig = np.asarray(model.predict(Xq_s)).astype(np.float32)
            global_medians = np.median(Xt_s, axis=0).astype(np.float32)

        n_q = Xq_s.shape[0]
        deltas = np.zeros((n_q, d), dtype=np.float32)
        # Batched substitution: stack d copies of Xq_s vertically into one (d*n_q, d) matrix,
        # set block j's column j to its global median, then do a SINGLE predict over the stack
        # and reshape back. Bit-identical to per-feature predict for tree models (per-row independent),
        # but amortizes LightGBM's per-call overhead across all d perturbations. Gated on stack size:
        # above _MAX_STACK_ELEMS floats fall back to the per-feature loop to bound peak RAM.
        stack_elems = d * n_q * d
        if stack_elems <= _MAX_STACK_ELEMS and d > 1:
            stack = np.broadcast_to(Xq_s, (d, n_q, d)).reshape(d * n_q, d).copy()
            # For block j (rows j*n_q:(j+1)*n_q), overwrite column j with the global median.
            block_starts = np.arange(d) * n_q
            for j in range(d):
                stack[block_starts[j] : block_starts[j] + n_q, j] = global_medians[j]
            if task == "binary":
                pred_stack = np.asarray(model.predict_proba(stack))[:, 1].astype(np.float32)
            else:
                pred_stack = np.asarray(model.predict(stack)).astype(np.float32)
            pred_sub_all = pred_stack.reshape(d, n_q)  # (d, n_q)
            deltas[:] = (pred_sub_all - pred_orig[None, :]).T
        else:
            for j in range(d):
                Xq_subst = Xq_s.copy()
                Xq_subst[:, j] = global_medians[j]  # simplified: use global median (faster than per-leaf)
                if task == "binary":
                    pred_sub = np.asarray(model.predict_proba(Xq_subst))[:, 1].astype(np.float32)
                else:
                    pred_sub = np.asarray(model.predict(Xq_subst)).astype(np.float32)
                deltas[:, j] = pred_sub - pred_orig

        abs_deltas = np.abs(deltas)
        max_abs_delta = abs_deltas.max(axis=1).astype(np.float32)
        signed_sum = deltas.sum(axis=1).astype(np.float32)
        l2_norm = np.sqrt((deltas**2).sum(axis=1)).astype(np.float32) + 1e-9
        k_eff = min(top_k, d)
        top_k_abs_mean = np.sort(abs_deltas, axis=1)[:, -k_eff:].mean(axis=1).astype(np.float32)
        argmax_feature = abs_deltas.argmax(axis=1).astype(np.float32)
        return np.column_stack([max_abs_delta, signed_sum, l2_norm, top_k_abs_mean, argmax_feature])

    _make_df = functools.partial(_counterfactual_feats_to_cols, column_prefix=column_prefix, dtype=dtype)

    if X_query is not None:
        Xq = np.asarray(X_query, dtype=np.float32)
        feats = _process(X_train_f, Xq, y_train_f, seed)
        return pl.DataFrame(_make_df(feats))

    if splitter is None:
        raise ValueError("Mode A (X_query=None) requires a splitter.")
    n_train = X_train_f.shape[0]
    out: np.ndarray = np.full((n_train, n_features_out), np.nan, dtype=dtype)  # NaN = no fold validated this row (06-F4)
    splits = list(splitter.split(X_train_f))
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        feats = _process(X_train_f[train_idx], X_train_f[val_idx], y_train_f[train_idx], int(seed) + fold_idx * 100)
        out[val_idx] = feats.astype(dtype, copy=False)
        logger.info("counterfactual_substitution: fold %d/%d done", fold_idx + 1, len(splits))

    return pl.DataFrame(_make_df(out))
