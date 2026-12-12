"""``native_xgboost_gpu_shap_contribs``: XGBoost native GPU SHAP contributions, direct call to the booster.

REJECTED AS A SPEEDUP over ``shap.Explainer`` (kept as a documented negative result + a functional standalone utility, per "rejected != deleted" -- not wired
into ``inference.explainability.compute_shap_on_cv``). The original hypothesis was that ``shap.Explainer`` forces XGBoost SHAP onto CPU even for a GPU-fit
model, so bypassing it via ``Booster.predict(pred_contribs=True)`` directly would win. A first, invalid A/B (comparing a CPU-FIT model's booster call against a
GPU-FIT model's booster call, not a fair "same model, two code paths" comparison) measured ~8.2x and looked like a real win. A proper warm + best-of-5 A/B on
the SAME GPU-fit model (``shap.Explainer(gpu_model)`` vs this module's direct ``booster.predict`` call) measured only ~1.04x -- noise-level, no actionable
speedup. Root cause: ``shap.Explainer`` already recognizes an XGBoost booster and delegates internally to the model's own (GPU-accelerated, when GPU-fit)
``predict_contribs``-equivalent path rather than reimplementing TreeSHAP itself -- there was nothing to bypass. (This is UNRELATED to
``shap.explainers.GPUTreeExplainer``, a separate class noted elsewhere in this codebase as broken on this hardware, see
``feature_selection/shap_proxied_fs/_shap_proxy_treeshap.py`` -- ``shap.Explainer``'s automatic dispatch is a different code path and was not affected.)

LightGBM was also considered and separately rejected: empirically measured (best-of, n=20000x20, 100 trees),
LightGBM's ``Booster.predict(pred_contrib=True)`` is NOT GPU-accelerated regardless of training device -- a
GPU-trained booster's contrib computation measured 1.68s vs a CPU-trained booster's 0.59s (SLOWER, not faster).

Kept: values are bit-identical to ``shap.Explainer`` (both implement exact TreeSHAP for XGBoost), so this
remains a valid, functional alternative for a caller who wants to avoid importing ``shap`` at all, or who wants
explicit control over the booster call -- just not a performance win.

Extension (2026-07-11): the original A/B was measured at a single shape (n=30000, f=20). Swept wider --
n_rows in {30000, 200000, 1000000} and n_cols in {20, 100, 300}, warm + best-of-5, same GPU-fit model both sides -- ratio stayed in {0.99x, 1.01x, 1.04x, 1.01x,
1.09x}, noise-level across the whole range, no crossover. Confirms the negative isn't a small-shape artifact: ``shap.Explainer`` truly does delegate to the same
underlying GPU contribution path at every scale tested, so there is nothing for this module to win by bypassing it. See
``_benchmarks/profile_native_gpu_shap.py`` for the sweep and profile. Extended instead on the correctness axis: ``tests/inference/test_native_gpu_shap.py`` now
pins SHAP additivity (sum of per-feature contribs + base value == raw model margin output) for both the native GPU path and ``shap.Explainer``, since a GPU/CPU
floating-point divergence in TreeSHAP could silently break additivity without anything else catching it.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
import logging

logger = logging.getLogger(__name__)


def native_gpu_shap_available(model_stub: Any) -> bool:
    """Whether ``model_stub`` is an XGBoost model fit with a CUDA-capable device."""
    if "XGB" not in type(model_stub).__name__:
        return False
    try:
        model_stub.get_booster()
    except AttributeError as _exc:
        logger.debug("native_gpu_shap_available fell back to its default after %s", type(_exc).__name__)
        return False
    device = str(getattr(model_stub, "device", None) or "").lower()
    return "cuda" in device or "gpu" in device


def native_contrib_kwargs(model_stub: Any) -> Tuple[dict, dict]:
    """``(DMatrix kwargs, predict kwargs)`` that make the booster's contributions describe the SAME model ``model_stub.predict`` serves: its ``missing``
    sentinel, categorical support, and the trees up to ``best_iteration`` when early stopping fired (otherwise the contributions sum to the full-tree margin).
    """
    matrix_kwargs: dict = {}
    missing = getattr(model_stub, "missing", None)
    if missing is not None and not (isinstance(missing, float) and np.isnan(missing)):
        matrix_kwargs["missing"] = missing
    if getattr(model_stub, "enable_categorical", False):
        matrix_kwargs["enable_categorical"] = True
    predict_kwargs: dict = {}
    try:
        best = getattr(model_stub, "best_iteration", None)
    except AttributeError:  # xgboost raises when the model was trained without early stopping
        best = None
    if best is not None:
        predict_kwargs["iteration_range"] = (0, int(best) + 1)
    return matrix_kwargs, predict_kwargs


def native_xgboost_gpu_shap_contribs(model_stub: Any, X: Any) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Compute ``(shap_values, base_values)`` via XGBoost's native GPU contribution path.

    Returns ``None`` when ``model_stub`` isn't a CUDA-fit XGBoost model (caller should fall back to ``shap.Explainer``). XGBoost's contribs array has one trailing
    column (binary/regression) or trailing per-class column (multiclass) holding the base/expected value; it is split off to match ``shap.Explainer``'s ``(values,
    base_values)`` contract.
    """
    if not native_gpu_shap_available(model_stub):
        return None
    import xgboost as xgb

    booster = model_stub.get_booster()
    matrix_kwargs, predict_kwargs = native_contrib_kwargs(model_stub)
    dmatrix = xgb.DMatrix(X, **matrix_kwargs)
    contribs = np.asarray(booster.predict(dmatrix, pred_contribs=True, **predict_kwargs))
    if contribs.ndim == 2:  # binary/regression: (n, n_features + 1)
        return contribs[:, :-1], contribs[:, -1]
    return contribs[:, :, :-1], contribs[:, :, -1]  # multiclass: (n, n_classes, n_features + 1)


__all__ = ["native_gpu_shap_available", "native_contrib_kwargs", "native_xgboost_gpu_shap_contribs"]
