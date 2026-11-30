"""Everything related to explaining why a model made exactly that decisions and predictions."""

from __future__ import annotations

# ****************************************************************************************************************************
# Imports
# ****************************************************************************************************************************


# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

from typing import Any, Optional, Tuple

import numpy as np
from pyutilz.system import tqdmu
from mlframe.calibration.quality import make_custom_calibration_plot as show_custom_calibration_plot
from mlframe.metrics.core import format_classification_report


def _stack_oof_rows(rows: Optional[list]) -> np.ndarray:
    """Stack per-row OOF values into one array; rows no fold tested on (``None``, e.g. the first block of a ``TimeSeriesSplit``) become NaN of the same shape."""
    rows = rows or []
    template = next((np.asarray(r, dtype=np.float64) for r in rows if r is not None), None)
    if template is None:
        return np.full(len(rows), np.nan)
    nan_row = np.full(template.shape, np.nan)
    return np.stack([nan_row if r is None else np.asarray(r, dtype=np.float64) for r in rows])


def _hard_labels_from_probs(probs: np.ndarray, nclasses: int) -> np.ndarray:
    """Hard class labels: positive-class column thresholded at 0.5 for binary, argmax otherwise (full-width ints, so >127 classes never wrap)."""
    if nclasses == 2:
        return (probs[:, 1] > 0.5).astype(np.int8)
    return np.asarray(np.argmax(probs, axis=1))


def init_model_instance(model_class: Any, params: dict) -> Any:
    """Instantiate ``model_class`` with ``params``, recursing into each step's params when it is an imblearn ``Pipeline``."""
    # imblearn is optional, and importing it drags in the whole sampler tree - which fails outright when the installed
    # imblearn predates the installed scikit-learn (`cannot import name 'parse_version' from 'sklearn.utils'`). That is
    # no reason to refuse to instantiate a plain estimator that has nothing to do with imblearn, so a failed import
    # just means "this object cannot be an imblearn Pipeline".
    try:
        from imblearn.pipeline import Pipeline  # pylint: disable=import-outside-toplevel
    except ImportError as _imb_err:
        logger.debug("imblearn unavailable (%s); treating %s as a plain estimator class", _imb_err, model_class)
        return model_class(**params)
    if isinstance(model_class, Pipeline):
        modified_steps = []
        for step in model_class.steps:
            if step[0] == "est":
                initialized_est = step[1](**params)
                modified_steps.append((step[0], initialized_est))
                return Pipeline(modified_steps)
            else:
                modified_steps.append(step)
        raise ValueError('init_model_instance: Pipeline has no step named "est" to (re)initialize')
    else:
        return model_class(**params)


def _fit_fold_model(model_instance: Any, pipeline_cls: Any, X_train: Any, X_test: Any, y_train: Any, y_test: Any, generated_params: dict, plot: bool) -> None:
    """Fit one fold's model, passing CatBoost its eval set / plot flag and concatenating train+test when ``eval_fraction`` is set."""
    if isinstance(model_instance, pipeline_cls):
        if "CatBoost" in type(model_instance.named_steps["est"]).__name__:
            if "eval_fraction" in generated_params:
                model_instance.fit(X_train, y_train, est__plot=plot)  # eval_fraction splits WITHIN train; the test fold stays out (audit 25-F15)
            else:
                # Never the scored fold as eval_set: CatBoost would pick its best iteration on the rows the OOS score is measured on (audit 25-F30).
                model_instance.fit(X_train, y_train, est__plot=plot)
        else:
            if "eval_fraction" in generated_params:
                model_instance.fit(X_train, y_train)  # eval_fraction splits WITHIN train; the test fold stays out (audit 25-F15)
            else:
                model_instance.fit(X_train, y_train)
    else:
        if "CatBoost" in type(model_instance).__name__:
            # Fit on the training rows only, so the test fold is not used to choose the best iteration (audit 25-F30).
            model_instance.fit(X_train, y_train, plot=plot)
        else:
            model_instance.fit(X_train, y_train)


def _ts_oos_predict(model_instance: Any, X: Any, y: Any, test_ind: Any, L: int, oos_ts_max_size: Optional[int], all_probs: list, all_true_values: list) -> None:
    """Predict on the free out-of-sample tail after this fold's last test row (time-series cv) and append probs / true values."""
    max_test_ind = np.array(test_ind).max() + 1
    if max_test_ind < L:
        pred_ind = np.arange(max_test_ind, L)

        if oos_ts_max_size is not None and oos_ts_max_size != 0:
            pred_ind = pred_ind[:oos_ts_max_size]

        probs = model_instance.predict_proba(X.iloc[pred_ind])
        all_probs.append(probs)
        all_true_values.append(y.iloc[pred_ind])


def _report_ts_oos(all_probs: list, all_true_values: Any, show_classification_report: bool, display_labels: dict) -> None:
    """Stack the time-series OOS predictions, optionally log the classification report and show the calibration plot."""
    all_true_values = np.hstack(all_true_values)
    probs = np.vstack(all_probs)
    # Derive nclasses from the stacked probs so it is defined even when the final TS fold
    # contributed no OOS rows (the per-fold ``nclasses = probs.shape[1]`` assignment is skipped then).
    nclasses = probs.shape[1]
    if show_classification_report:
        # Binary: threshold the positive-class column at 0.5; multiclass: take the argmax class.
        hard_pred = _hard_labels_from_probs(probs, nclasses)
        classification_report_text = format_classification_report(all_true_values, hard_pred, nclasses=nclasses, target_names=list(display_labels.values()))
        logger.info(classification_report_text)
    show_custom_calibration_plot(
        y=all_true_values,
        probs=probs,
        nclasses=nclasses,
        display_labels=display_labels,
    )


def _pipeline_prepared(model_instance: Any, pipeline_cls: Any, X: Any) -> Any:
    """``X`` run through every step of ``model_instance`` before the final estimator (a frame again), or ``X`` itself when it is not a multi-step Pipeline."""
    if not isinstance(model_instance, pipeline_cls) or len(model_instance.steps) < 2:
        return X
    import pandas as pd

    pre = model_instance[:-1]
    out = pre.transform(X)
    if hasattr(out, "to_pandas"):
        out = out.to_pandas()
    if isinstance(out, pd.DataFrame):
        return out
    arr = np.asarray(out)
    try:
        names = list(pre.get_feature_names_out())
    except Exception as exc:  # best-effort naming: a step without get_feature_names_out leaves positional names
        logger.debug("get_feature_names_out unavailable (%s); using positional names", type(exc).__name__)
        names = []
    return pd.DataFrame(arr, columns=names if len(names) == arr.shape[1] else None, index=getattr(X, "index", None))


def compute_shap_on_cv(
    X: Any,
    y: Any,
    model_class: Any,
    model_params: dict,
    cv: Any,
    groups: Any = None,
    catboost_native_feature_importance: bool = False,
    show_oos_metrics: bool = True,
    show_classification_report: bool = False,
    oos_ts_max_size: Optional[int] = None,
    display_labels: Optional[dict] = None,
    gen_params: Optional[Any] = None,
    plot: bool = True,
    shap_oof: bool = False,
) -> Tuple[np.ndarray, ...]:
    """Also computes oos Performance.

    ``shap_oof`` controls the SHAP-explain row set. Default ``False`` keeps the legacy contract: each fold explains the ENTIRE X under that fold's
    model, so ``values`` is stacked per fold with shape ``(n_folds, n_rows, n_features)``. This is ~k x redundant SHAP work for a k-fold cv.
    With ``shap_oof=True`` each fold explains only its own ``X_test`` and the results are assembled into a single out-of-fold matrix of shape
    ``(n_rows, n_features)`` (every row explained once, by the model of the fold that held it out). Because the active explainer is built without a
    background ``data=`` set, the SHAP value of a row is independent of the other rows passed to ``explainer(...)`` (verified bit-identical in
    ``_benchmarks/bench_shap_oof_per_fold.py``), so the OOF matrix is the bit-identical, ~k x cheaper test-row deliverable - but it is a DIFFERENT
    object from the legacy per-fold stack (train rows are not present), hence opt-in rather than the default. Ignored when
    ``catboost_native_feature_importance=True`` (that path uses CatBoost's native full-X importance, which is not OOF-decomposable here).
    """
    if display_labels is None:
        display_labels = {}
    import shap  # pylint: disable=import-outside-toplevel
    from imblearn.pipeline import Pipeline  # pylint: disable=import-outside-toplevel

    values: list = []
    base_values: list = []
    # Reserved (audit 25-F60): interaction_values is filled only on the CatBoost native branch, and interaction_base_values is never filled.
    # Both stay in the returned tuple so the public return shape is unchanged.
    interaction_values: list = []
    interaction_base_values: list = []
    predictions: list = []
    expected_values: list = []
    # Built lazily: a Pool is a whole-frame copy plus quantisation, and it is read ONLY by the
    # ``catboost_native_feature_importance`` branch, which is not the default. Every LightGBM/XGBoost
    # explanation used to pay for it and discard it -- and importing catboost unconditionally made it a hard
    # requirement for explaining a model that has nothing to do with CatBoost.
    _X: Any = None
    if catboost_native_feature_importance:
        from catboost import Pool  # pylint: disable=import-outside-toplevel

        _X = Pool(X, cat_features=model_params.get("cat_features"))

    # OOF SHAP assembly (shap_oof=True): each fold contributes only its held-out test rows; we slot them back by original row position.
    oof_shap: Optional[list] = [None] * len(X) if shap_oof else None
    oof_base: Optional[list] = [None] * len(X) if shap_oof else None

    do_ts_oos = False
    all_probs: list = []
    all_true_values: Any = []
    if show_oos_metrics:
        if "TimeSeries" in type(cv).__name__:
            # We have free OOS data each time. Let's compute metrics on it.
            do_ts_oos = True
            L = len(X)
    for train_ind, test_ind in tqdmu(cv.split(X, groups=groups)):
        X_train, X_test = X.iloc[train_ind, :], X.iloc[test_ind, :]
        y_train, y_test = y.iloc[train_ind], y.iloc[test_ind]

        # test is used purely for early stopping
        if gen_params:
            generated_params = gen_params()
            generated_params.update(model_params)
            logger.info("using %s", generated_params)
            model_instance = init_model_instance(model_class, generated_params)
        else:
            model_instance = init_model_instance(model_class, model_params)
            generated_params = model_params

        logger.info("Fitting...")

        _fit_fold_model(model_instance, Pipeline, X_train, X_test, y_train, y_test, generated_params, plot)
        logger.info("Fitted. Explaining...")

        # make oos predictions
        if do_ts_oos:
            _ts_oos_predict(model_instance, X, y, test_ind, L, oos_ts_max_size, all_probs, all_true_values)

        # Use SHAP to explain predictions
        if isinstance(model_instance, Pipeline):
            model_stub = model_instance.steps[-1][1]
        else:
            model_stub = model_instance
        # 33-F5: the booster was fitted on the output of the earlier steps, so it must be explained on that output, not on the raw X.
        X_all, X_fold_test = _pipeline_prepared(model_instance, Pipeline, X), None
        X_fold_test = X_all.iloc[test_ind, :] if hasattr(X_all, "iloc") else X_all[test_ind]

        if not catboost_native_feature_importance:
            # tree models: mlframe's own TreeSHAP (margin / log-odds values, the same ones shap.Explainer returns for them); anything else keeps the public shap.Explainer
            from mlframe.inference.tree_shap import TreeExplainer as _TreeExplainer, is_supported as _tree_supported

            explainer = _TreeExplainer(model_stub) if _tree_supported(model_stub) else shap.Explainer(model_stub, link=shap.links.logit)
            expected_values.append(explainer.expected_value)
            logger.info("Getting shap values...")
            if shap_oof:
                assert oof_shap is not None and oof_base is not None
                shap_values = explainer(X_fold_test)
                fold_vals = shap_values.values
                fold_base = shap_values.base_values
                for j, ridx in enumerate(test_ind):
                    oof_shap[ridx] = fold_vals[j]
                    oof_base[ridx] = fold_base[j] if np.ndim(fold_base) >= 1 and len(fold_base) == len(test_ind) else fold_base
            else:
                shap_values = explainer(X_all)
                values.append(shap_values.values)
                base_values.append(shap_values.base_values)
            logger.info("Got shap values.")

        else:

            from catboost import EFstrType  # pylint: disable=import-outside-toplevel

            _X_fold = _X if X_all is X else Pool(X_all, cat_features=model_params.get("cat_features"))
            shap_values = model_stub.get_feature_importance(_X_fold, type=EFstrType.ShapValues, verbose=0)
            shap_interaction_values = model_stub.get_feature_importance(_X_fold, type=EFstrType.ShapInteractionValues, verbose=0)

            values.append(shap_values)
            interaction_values.append(shap_interaction_values)

        _proba = np.asarray(model_instance.predict_proba(X))
        # Binary -> positive-class column (1d); multiclass -> full (n, n_classes) matrix.
        y_pred = _proba[:, 1] if _proba.ndim == 2 and _proba.shape[1] == 2 else _proba
        predictions.append(y_pred)

    if do_ts_oos:
        _report_ts_oos(all_probs, all_true_values, show_classification_report, display_labels)
    if shap_oof and not catboost_native_feature_importance:
        out_values = _stack_oof_rows(oof_shap)
        out_base_values = _stack_oof_rows(oof_base)
    else:
        out_values = np.array(values)
        out_base_values = np.array(base_values)
    return (
        out_values,
        out_base_values,
        np.array(interaction_values),
        np.array(interaction_base_values),
        np.array(predictions),
        np.array(expected_values),
    )
