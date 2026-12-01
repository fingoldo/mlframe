"""Reporting/evaluation helpers: classifier/regression performance summaries, calibration displays, and CV-split utilities."""
from __future__ import annotations

# ****************************************************************************************************************************
# Imports
# ****************************************************************************************************************************

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging
import sys

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

from typing import Any, Callable, Optional, Sequence, cast


import pandas as pd, numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from sklearn.calibration import calibration_curve
from mlframe._output_paths import ensure_parent_dir
from mlframe.reporting.charts import confusion_matrix_counts, plot_confusion_matrix
from mlframe.metrics.core import (
    fast_mean_absolute_error,
    fast_mean_squared_error,
    fast_r2_score,
    fast_classification_report,
    format_classification_report,
    balanced_accuracy_binary,
)

from sklearn.exceptions import UndefinedMetricWarning
from sklearn.base import is_classifier
from sklearn.model_selection import train_test_split

try:
    from imblearn.pipeline import Pipeline
except (ImportError, ModuleNotFoundError):
    from sklearn.pipeline import Pipeline

# `finance` is a sibling private library (not on PyPI). The
# show_classifier_calibration helper is only used by a single optional
# reporting path; guard the import so consumers without finance installed
# can still load mlframe.evaluation.reports for the rest of its surface.
try:
    from finance.backtesting import show_classifier_calibration
except ImportError:  # pragma: no cover - depends on private sibling pkg
    def show_classifier_calibration(*args, **kwargs):
        """Stub raised when the private ``finance`` sibling package is not installed; the real implementation lives there."""
        raise ImportError(
            "show_classifier_calibration() requires the private `finance` package " "(github.com/fingoldo/finance); install it from source before calling."
        )

from pyutilz.system import tqdmu
from pyutilz.pythonlib import get_human_readable_set_size
from pyutilz.logginglib import log_result

from mlframe._optional_imports import import_optional
from mlframe.calibration.quality import make_custom_calibration_plot, plot_pit_diagram

from contextlib import nullcontext


from mlframe.utils.warning_filters import install_filter_once


def _install_report_warning_filters() -> None:
    """Silence this module's known-noisy sklearn warnings, once and process-wide.

    Installed once instead of snapshot-and-restored around the report body: report rendering is reachable from a joblib
    ``backend="threading"`` worker (the bootstrap path fans out that way), and ``catch_warnings`` mutates the
    process-global filter list, so two overlapping blocks restore each other's snapshot - one loses its suppression
    mid-run, or leaks an "ignore" into unrelated caller code. Both filters are scoped to this module.
    """
    install_filter_once(category=UndefinedMetricWarning, module=r".*mlframe\.evaluation\.reports")
    install_filter_once(category=FutureWarning, module=r".*mlframe\.evaluation\.reports")


def train_test_split_from_generator(gen: Any, X: Any = None, y: Any = None, groups: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Take the FIRST train/test split from a sklearn-style CV splitter's ``.split()`` generator (logs group overlap when ``groups`` is given)."""
    for train_indices, test_indices in gen.split(X=X, y=y, groups=groups):
        if groups is not None:
            grouped_train = set(groups[train_indices])
            grouped_test = set(groups[test_indices])
            logger.info(
                "Train: %s Groups %s Rows, Test :%s Groups %s Rows, overlap=%s Groups",
                len(grouped_train),
                len(train_indices),
                len(grouped_test),
                len(test_indices),
                len(grouped_train.intersection(grouped_test)),
            )

        return train_indices, test_indices

    return None


def get_predicted_classes(predictions: np.ndarray, thresholds: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Turns scores predicted by regression into class labels, knowing thresholds used to encode labels.

    >>> _, preds = get_predicted_classes(
    ...     predictions=np.array([0.83157152, 0.91605568, 0.34691267, 0.01739674]),
    ...     thresholds=np.array([0.0, 0.1, 0.5, 1.0]),
    ... )
    >>> [int(p) for p in preds]
    [3, 3, 2, 0]
    """
    if thresholds is None:
        thresholds = np.array([0.0, 0.1, 0.5, 1.0])
    distances = np.abs(thresholds - predictions.reshape(-1, 1))
    # Monotone-decreasing similarity for ANY distance (``abs(1 - d)`` inverted the order beyond d > 1, audit 03-F9); argmin(distance) is the class.
    similarity = 1.0 / (1.0 + distances)
    probs = similarity / similarity.sum(axis=1, keepdims=True)
    preds = distances.argmin(axis=1)
    return probs, preds


def regression_stats(y_test: Any, preds: Any, fmt: str = "_.8f") -> str:
    """Format MAE/MSE/R2 as a single ``"metric: value, ..."`` string for compact logging."""
    mes = []
    for func in (fast_mean_absolute_error, fast_mean_squared_error, fast_r2_score):
        res = "{:{fmt}}".format(func(y_test, preds), fmt=fmt)
        mes += [f"{func.__name__}: {res}"]
    return ", ".join(mes)


def evaluate_estimators(
    X_train: Any,
    X_test: Any,
    y_train: Any = None,
    y_test: Any = None,
    estimators: Optional[list] = None,
    pre_pipeline: Optional[list] = None,
    val_size: float = 0.5,
    shuffle: bool = True,
    target_names: Optional[dict] = None,
    display_labels: Optional[list] = None,
    show_classification_report: bool = True,
    show_confusion_matrix: bool = True,
    confusion_matrix_file: Optional[str] = None,
    cfm_normalize: str = "pred",
    cfm_include_values: bool = True,
    cfm_cmap: str = "viridis",
    cfm_ax: object = None,
    cfm_xticks_rotation: str = "horizontal",
    cfm_values_format: str = ".2%",
    cfm_colorbar: bool = True,
    threshold: float = 0.5,
    pos_label: int = 1,
    classification_thresholds: Optional[list] = None,
    show_calibration_plot: bool = True,
    use_sklearn_calibration: bool = False,
    calibration_nbins: int = 100,
    dpi: int = 100,
    results_log: Optional[dict] = None,
    target_wrapper: Optional[Callable] = None,
    caption: Optional[str] = None,
    figsize: tuple = (15, 5),
    competing_probs: Optional[list] = None,
    stratify: Any = None,
    plot: bool = True,
    init_model: object = None,
    groups: Any = None,
    baseline_model: Any = None,
    random_state: Optional[int] = None,
) -> tuple[Any, Optional[str], Optional[dict], Any]:
    """
    Fit a series of estimators to the same dataset, (and, possibly, same preprocessing pipeline)
    record & compare performances.

    target_wrapper: lambda est: TransformedTargetRegressor(regressor=est,func=np.log1p,inverse_func=np.expm1)
    random_state: seed of the CatBoost early-stopping validation split (``None`` keeps it unseeded).
    """
    # Lazy: IPython transitively pulls in jedi's completion engine, one of the slowest imports in
    # the ecosystem -- module-level import here made every ``import mlframe.evaluation.reports``
    # (incl. kernel-tuning discovery's whole-package walk) pay that cost even outside a notebook.
    est_name: Any = None
    est: Any = None
    from IPython.display import display, Markdown

    if competing_probs is None:
        competing_probs = []
    if estimators is None:
        estimators = []
    if pre_pipeline is None:
        pre_pipeline = []
    if target_names is None:
        target_names = {}
    if display_labels is None:
        display_labels = []

    pipe: Any = None
    classification_report_text: Optional[str] = None
    classification_report_dict: Optional[dict] = None
    cm: Any = None

    _install_report_warning_filters()
    with nullcontext():  # keeps this long body's indentation; see _install_report_warning_filters

        if caption:
            display(Markdown(f"**{caption.upper()}:**"))

        # Hoisted out of the per-estimator loop below: ``classification_thresholds`` is a function parameter
        # that never changes across estimators, so recasting it with ``np.asarray`` once per estimator (in the
        # regressor branch further down) repeated the same conversion for nothing.
        _thresholds_arr_all = None if classification_thresholds is None else np.asarray(classification_thresholds)

        for est in estimators:

            # ****************************************************************************************************************************
            # Make complete pipeline
            # ****************************************************************************************************************************

            est_name, est, pipe = _named_estimator_pipe(est, pre_pipeline, target_wrapper)

            # ****************************************************************************************************************************
            # Fit that estimator to the train set
            # ****************************************************************************************************************************

            X_test_test, y_test_test = _evaluate_estimator_block(val_size, est, X_test, y_test, shuffle, stratify, groups, baseline_model, X_train, pipe, plot, init_model, y_train, random_state)

            # ****************************************************************************************************************************
            # Get predictions for the test set
            # ****************************************************************************************************************************

            test_size = len(y_test_test)

            if test_size > 0:
                classification_report_dict, classification_report_text, cm = _evaluate_test_set(
                    est, pipe, est_name, X_test_test, y_test_test, test_size, threshold, pos_label, classification_thresholds, _thresholds_arr_all,
                    target_names, display_labels, show_classification_report, show_confusion_matrix, confusion_matrix_file, cfm_normalize,
                    cfm_include_values, cfm_cmap, cfm_ax, cfm_xticks_rotation, cfm_values_format, cfm_colorbar, dpi, results_log,
                    show_calibration_plot, use_sklearn_calibration, calibration_nbins, figsize, competing_probs,
                    classification_report_dict, classification_report_text, cm,
                )

    return pipe, classification_report_text, classification_report_dict, cm


def _evaluate_test_set(
    est: Any,
    pipe: Any,
    est_name: str,
    X_test_test: Any,
    y_test_test: Any,
    test_size: Any,
    threshold: float,
    pos_label: int,
    classification_thresholds: Optional[list],
    _thresholds_arr_all: Any,
    target_names: dict,
    display_labels: list,
    show_classification_report: bool,
    show_confusion_matrix: bool,
    confusion_matrix_file: Optional[str],
    cfm_normalize: str,
    cfm_include_values: bool,
    cfm_cmap: str,
    cfm_ax: object,
    cfm_xticks_rotation: str,
    cfm_values_format: str,
    cfm_colorbar: bool,
    dpi: int,
    results_log: Optional[dict],
    show_calibration_plot: bool,
    use_sklearn_calibration: bool,
    calibration_nbins: int,
    figsize: tuple,
    competing_probs: list,
    classification_report_dict: Optional[dict],
    classification_report_text: Optional[str],
    cm: Any,
) -> tuple[Optional[dict], Optional[str], Any]:
    """Predict on the test slice with a fitted pipeline and show the metrics/plots; returns ``(report_dict, report_text, confusion_matrix)``."""
    from IPython.display import display, Markdown

    target_names_to_use: Any = None
    probs: Any = None
    preds: Any = None
    nclasses: Any = None
    logger.info("test_size=%s", test_size)
    test_size = get_human_readable_set_size(test_size)
    is_classification = is_classifier(est)

    if is_classification:

        # ----------------------------------------------------------------------------------------------------------------------------
        # Classifier
        # ----------------------------------------------------------------------------------------------------------------------------

        probs = pipe.predict_proba(X_test_test)
        nclasses = probs.shape[1]

        preds = _evaluate_estimator_nclasses(nclasses, threshold, probs, pos_label)

        if nclasses == 2:
            _bal_acc = balanced_accuracy_binary(y_test_test, preds)
        else:
            # balanced_accuracy_binary is binary-only; multiclass recall-macro has no fast kernel.
            from sklearn.metrics import balanced_accuracy_score
            _bal_acc = balanced_accuracy_score(y_test_test, preds)
        mes = f"Balanced accuracy on {test_size} samples: {_bal_acc:.2%}"
        if classification_thresholds is not None:
            # classification_thresholds is documented as a list (see the regressor branch below,
            # which uses it as bin-edge cut points): class index i's representative value is
            # classification_thresholds[i]. Series.map() needs a dict/callable/Series, not a bare
            # list -- passing the list directly raised "TypeError: 'list' object is not callable".
            _thresholds_map = dict(enumerate(classification_thresholds))
            mes += "\n" + regression_stats(pd.Series(y_test_test).map(_thresholds_map), pd.Series(preds).map(_thresholds_map))

    else:

        # ----------------------------------------------------------------------------------------------------------------------------
        # Regressor
        # ----------------------------------------------------------------------------------------------------------------------------

        preds = pipe.predict(X_test_test)

        mes = regression_stats(y_test_test, preds)

        if classification_thresholds is not None:
            _thresholds_arr = _thresholds_arr_all
            _, y_test_test = get_predicted_classes(np.asarray(y_test_test), thresholds=_thresholds_arr)
            probs, preds = get_predicted_classes(preds, thresholds=_thresholds_arr)
            nclasses = probs.shape[1]

    # ----------------------------------------------------------------------------------------------------------------------------
    # Report accuracy & other metrics
    # ----------------------------------------------------------------------------------------------------------------------------

    if mes:
        display(Markdown(f"*Model*: **{est_name}**, {mes}"))

    # ----------------------------------------------------------------------------------------------------------------------------
    # Compute additional metrics & visualisations
    # ----------------------------------------------------------------------------------------------------------------------------

    if is_classification or (classification_thresholds is not None):

        if "classes_" in dir(est):
            labels_to_use = est.classes_
            target_names_to_use = {key: value for key, value in target_names.items() if key in labels_to_use}
        else:
            labels_to_use = None
            target_names_to_use = target_names

        # Ordered target-name list for the fast report/plot (their kernels index by
        # class 0..nclasses-1). target_names_to_use is a {label: display-name} dict.
        _tn = _evaluate_estimator_class_nclasses_target_names(target_names_to_use, nclasses)

        classification_report_dict, classification_report_text = _evaluate_estimator_show_classification_report(show_classification_report, y_test_test, preds, nclasses, _tn, results_log, classification_report_dict, classification_report_text)

        if show_confusion_matrix:

            cm, _cm_labels = confusion_matrix_counts(y_test_test, preds, labels=labels_to_use)
            fig_cm, ax_cm = plot_confusion_matrix(
                y_test_test,
                preds,
                labels=labels_to_use,
                display_labels=display_labels,
                normalize=cfm_normalize,
                cmap=cfm_cmap,
                ax=cfm_ax,
                values_format=cfm_values_format,
                colorbar=cfm_colorbar,
                include_values=cfm_include_values,
                xticks_rotation=cfm_xticks_rotation,
            )

            ax_cm.grid(visible=None)
            try:
                if confusion_matrix_file:
                    fig_cm.savefig(ensure_parent_dir(confusion_matrix_file), dpi=dpi, bbox_inches="tight")
            finally:
                # Library code must not leave figures open (memory leak under repeated evaluation) nor block on plt.show().
                plt.close(fig_cm if fig_cm is not None else plt.gcf())

        _evaluate_estimator_library_code_must_leave(show_calibration_plot, use_sklearn_calibration, nclasses, probs, y_test_test, calibration_nbins, figsize, est_name, display_labels, competing_probs, X_test_test)
    return classification_report_dict, classification_report_text, cm


def _is_catboost_pool_or_path(obj) -> bool:
    """True for a CatBoost ``Pool`` or a ``str`` path, the inputs ``pipe.fit`` must receive without a separate ``y``."""
    return isinstance(obj, str) or (type(obj).__name__ == "Pool" and type(obj).__module__.startswith("catboost"))


def _named_estimator_pipe(est, pre_pipeline, target_wrapper):
    """``(est_name, est, pipe)`` for one entry of the estimator list: a ``(name, estimator)`` tuple or a bare estimator, wrapped in the pre-pipeline."""
    est_name = type(est).__name__
    if type(est) is tuple:
        est_name, est = est
    wrapped = target_wrapper(est) if target_wrapper else est
    return est_name, est, Pipeline([*pre_pipeline, ("est", wrapped)])


def _evaluate_estimator_block(val_size, est, X_test, y_test, shuffle, stratify, groups, baseline_model, X_train, pipe, plot, init_model, y_train, random_state=None):
    """Block of evaluate_estimators starting at ``if val_size is not None and (("CatBoost" in type(est).__name__) or ('T``."""
    if val_size is not None and (("CatBoost" in type(est).__name__) or ('TransformedTargetRegressor' in type(est).__name__ and ("CatBoost" in type(est.regressor).__name__))):

        # ----------------------------------------------------------------------------------------------------------------------------
        # Just a classifier with early stopping... Need to get early stopping set for it...
        # ----------------------------------------------------------------------------------------------------------------------------

        if type(val_size) is float and groups is not None and np.unique(np.asarray(groups)).size >= 2:
            # keep each group whole: a row-wise split puts one group on both sides and the early-stopping set then leaks
            from sklearn.model_selection import GroupShuffleSplit

            _tr, _va = next(GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state).split(X_test, groups=np.asarray(groups)))
            X_test_test = X_test.iloc[_tr, :] if hasattr(X_test, "iloc") else X_test[_tr]
            X_test_val = X_test.iloc[_va, :] if hasattr(X_test, "iloc") else X_test[_va]
            y_test_test = y_test.iloc[_tr] if hasattr(y_test, "iloc") else y_test[_tr]
            y_test_val = y_test.iloc[_va] if hasattr(y_test, "iloc") else y_test[_va]
        elif type(val_size) is float:
            X_test_test, X_test_val, y_test_test, y_test_val = train_test_split(X_test, y_test, test_size=val_size, shuffle=shuffle, stratify=stratify, random_state=random_state)  # group-blind-ok: no groups, or a single group that cannot be split
        else:
            _split = train_test_split_from_generator(gen=val_size, X=X_test, groups=groups)
            if _split is None:
                raise ValueError("val_size generator produced no train/test split")
            train_indices, test_indices = _split

            X_test_test = X_test.iloc[train_indices, :]
            X_test_val = X_test.iloc[test_indices, :]
            y_test_test = y_test.iloc[train_indices] if hasattr(y_test, "iloc") else y_test[train_indices]
            y_test_val = y_test.iloc[test_indices] if hasattr(y_test, "iloc") else y_test[test_indices]

        if baseline_model is not None:
            Pool = import_optional("catboost", "boosting", "CatBoost eval sets").Pool
            eval_set = Pool(X_test_val, y_test_val)
            # CatBoost's set_baseline expects a raw-margin score per row, not necessarily an
            # integer -- `.astype(int)` used to TRUNCATE any continuous baseline (e.g. a
            # regressor/probability-emitting baseline_model) down to 0/1 instead of raising,
            # silently discarding the baseline's informativeness. A hard-label classifier's
            # predict() (already 0.0/1.0-valued) is unaffected by dropping the cast.
            eval_set.set_baseline(np.asarray(baseline_model.predict(X_test_val), dtype=np.float64))
        else:
            eval_set = (X_test_val, y_test_val)

        if _is_catboost_pool_or_path(X_train):
            pipe.fit(X_train, est__eval_set=eval_set, est__plot=plot, est__init_model=init_model)
        else:
            pipe.fit(X_train, y_train, est__eval_set=eval_set, est__plot=plot, est__init_model=init_model)
    else:
        if _is_catboost_pool_or_path(X_train):
            pipe.fit(X_train)
        else:
            pipe.fit(X_train, y_train)
        X_test_test = X_test
        y_test_test = y_test
    return X_test_test, y_test_test


def _evaluate_estimator_nclasses(nclasses, threshold, probs, pos_label):
    """Block of evaluate_estimators starting at ``if nclasses == 2:``."""
    if nclasses == 2:
        if threshold is None:
            threshold = 1 / nclasses
        # Previous: `(probs > threshold).astype(int8)[:, pos_label]` returned a
        # 0/1 vector that was "1 iff prob of pos_label > threshold" — which is a
        # per-column thresholding semantic distinct from argmax. When pos_label=1
        # that collapses to the intended behavior; for pos_label=0 it silently
        # inverted the threshold's meaning. Use an explicit column threshold:
        # Emit the CLASS LABEL: pos_label when its probability clears the threshold, the other class otherwise (audit 03-F10). A bare 0/1 mask is
        # inverted relative to y_test for pos_label=0.
        preds = np.where(probs[:, pos_label] > threshold, pos_label, 1 - pos_label).astype(np.int8)
    else:
        # nan-safe argmax.
        from mlframe.utils.nan_safe import argmax_classes_safe
        preds = argmax_classes_safe(probs, context="evaluation.reports")
    return preds


def _evaluate_estimator_class_nclasses_target_names(target_names_to_use, nclasses):
    """Block of evaluate_estimators starting at ``if isinstance(target_names_to_use, dict):``."""
    if isinstance(target_names_to_use, dict):
        _tn = [target_names_to_use.get(i, str(i)) for i in range(nclasses)]
    elif target_names_to_use is not None:
        _tn = list(target_names_to_use)
    else:
        _tn = None
    return _tn


def _evaluate_estimator_show_classification_report(show_classification_report, y_test_test, preds, nclasses, _tn, results_log, classification_report_dict, classification_report_text):
    """Block of evaluate_estimators starting at ``if show_classification_report:``."""
    if show_classification_report:

        classification_report_text = format_classification_report(y_test_test, preds, nclasses=nclasses, target_names=_tn)
        logger.info("classification report:\n%s", classification_report_text)

        if results_log:
            _hits, _misses, accuracy, balanced_accuracy, supports, precisions, recalls, f1s, macro_avgs, weighted_avgs = fast_classification_report(
                y_test_test, preds, nclasses=nclasses
            )
            total_support = int(supports.sum())
            classification_report_dict = {
                str(_tn[i] if _tn else i): {
                    "precision": float(precisions[i]),
                    "recall": float(recalls[i]),
                    "f1-score": float(f1s[i]),
                    "support": int(supports[i]),
                }
                for i in range(nclasses)
            }
            classification_report_dict["accuracy"] = float(accuracy)
            # balanced_accuracy/macro_avgs/weighted_avgs were computed by fast_classification_report
            # but pre-fix silently dropped here (only accuracy + per-class rows reached the dict) --
            # mirror sklearn.metrics.classification_report's "macro avg"/"weighted avg" summary rows.
            classification_report_dict["balanced_accuracy"] = float(balanced_accuracy)
            classification_report_dict["macro avg"] = {
                "precision": float(macro_avgs[0]), "recall": float(macro_avgs[1]),
                "f1-score": float(macro_avgs[2]), "support": total_support,
            }
            classification_report_dict["weighted avg"] = {
                "precision": float(weighted_avgs[0]), "recall": float(weighted_avgs[1]),
                "f1-score": float(weighted_avgs[2]), "support": total_support,
            }

            log_result(results_log, "classification_report_dict", classification_report_dict)
            log_result(results_log, "classification_report_text", classification_report_text)
            _log_classification_report_to_active_mlflow_run(classification_report_dict)
    return classification_report_dict, classification_report_text


def _log_classification_report_to_active_mlflow_run(report: dict) -> None:
    """Mirror a classification report onto the MLflow run the caller already has open, if there is one.

    Nothing is imported here: the check only runs when ``mlflow`` is already loaded, so environments without MLflow pay nothing and never fail.
    The ``accuracy`` and ``balanced_accuracy`` scalars are passed as separate metrics because they are not per-class dicts.
    """
    mlflow_module = sys.modules.get("mlflow")
    if mlflow_module is None or mlflow_module.active_run() is None:
        return
    from mlframe.integrations.mlflow import log_classification_report_to_mlflow

    log_classification_report_to_mlflow(report, step=0, separate_metrics=("accuracy", "balanced_accuracy"))


def _evaluate_estimator_library_code_must_leave(show_calibration_plot, use_sklearn_calibration, nclasses, probs, y_test_test, calibration_nbins, figsize, est_name, display_labels, competing_probs, X_test_test):
    """Block of evaluate_estimators starting at ``if show_calibration_plot:``."""
    if show_calibration_plot:

        if use_sklearn_calibration:

            """Standard sklearn code"""

            # `_calib_class_label` (NOT `pos_label`) -- a plain `for` loop has no block
            # scope, so reusing the function's own `pos_label` parameter name here would
            # silently overwrite it (Python has no loop-local scoping); every later
            # estimator's `preds = (probs[:, pos_label] > threshold)...` above would then
            # see the LAST class index this loop reached instead of the caller's requested
            # `pos_label`, corrupting threshold predictions for every subsequent estimator.
            for _calib_class_label in range(nclasses):
                prob_pos = probs[:, _calib_class_label]
                prob_true, prob_pred = calibration_curve(y_test_test == _calib_class_label, prob_pos, n_bins=calibration_nbins)

                plt.figure(figsize=figsize)
                ax1 = plt.subplot2grid((3, 1), (0, 0), rowspan=2)
                ax2 = plt.subplot2grid((3, 1), (2, 0))

                ax1.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")

                ax1.plot(prob_pred, prob_true, "s-", label="%s" % (est_name,))

                ax2.hist(prob_pos, range=(0, 1), bins=10, label=est_name, histtype="step", lw=2)

                ax1.set_ylabel("Fraction of positives")
                ax1.set_ylim((-0.05, 1.05))
                ax1.legend(loc="lower right")
                ax1.set_title(f"Calibration plot for {display_labels[_calib_class_label] if _calib_class_label < len(display_labels) else _calib_class_label}")

                ax2.set_xlabel("Mean predicted value")
                ax2.set_ylabel("Count")
                ax2.legend(loc="upper center", ncol=2)

                plt.tight_layout()
                # Close instead of show: library code must not leak per-class figures nor block.
                plt.close()
        else:
            fig, _cal_metrics = make_custom_calibration_plot(
                y=y_test_test,
                probs=probs,
                nclasses=nclasses,
                nbins=calibration_nbins,
                display_labels=dict(enumerate(display_labels)) if display_labels is not None else None,
                figsize=figsize,
                competing_probs=competing_probs,
                X=X_test_test,
            )
            if fig is not None:
                # Close instead of show: library code must not leak the calibration figure nor block.
                plt.close(fig)
            if nclasses == 2:
                _plot_binary_pit_for_evaluation(probs, y_test_test, figsize, est_name)


def _plot_binary_pit_for_evaluation(probs: np.ndarray, y_test_test: np.ndarray, figsize, est_name: str) -> None:
    """Render the binary PIT histogram next to the calibration plot; skipped unless labels are coded 0/1."""
    labels = np.asarray(y_test_test)
    if not np.isin(np.unique(labels), (0, 1)).all():
        return
    plot_pit_diagram(predicted_probs=np.asarray(probs)[:, 1], true_labels=labels, title_prefix=f"{est_name}: ", figsize=figsize)


def evaluate_grouped(
    pipe: Any,
    X_test: Any,
    y_test: Any,
    by_column: str = "Вакансия_Должность",
    ntop: int = 100,
    min_population: int = 100,
    all_cats: Optional[dict] = None,
    count_col_name: str = "Откликов",
    precision_col_name: str = "Точность",
    recall_col_name: str = "Полнота",
) -> pd.DataFrame:
    """
    Показать точность обученной простой модели в разбивке по Должностям (job-recruiting-domain
    diagnostic; ``by_column`` defaults to a Russian column name for that original use case, but is
    already a plain parameter -- pass any grouping column).

    ``count_col_name``/``precision_col_name``/``recall_col_name`` override the 3 hardcoded Russian output
    labels ("Откликов"/"Точность"/"Полнота" -- "responses"/"precision"/"recall"); defaults preserve the
    exact pre-existing output shape for callers who don't pass them.
    """
    if all_cats is None:
        all_cats = {}

    def _report_dict(y_true, y_pred) -> dict:
        """output_dict-style report (per-label + 'balanced_accuracy'/'macro avg'/'weighted avg') via our fast kernel.

        Remaps the observed labels to 0..K-1 (fast_classification_report indexes by
        contiguous class id), computes per-class precision/recall/f1/support, and
        assembles the sklearn-shaped dict the callers below read ('support', 'precision',
        'recall' per label plus the 'accuracy'/'balanced_accuracy'/'macro avg'/'weighted avg' aggregates)."""
        yt = np.asarray(y_true)
        yp = np.asarray(y_pred)
        labels_arr = np.unique(np.concatenate([yt.ravel(), yp.ravel()])) if yt.size or yp.size else np.array([])
        K = len(labels_arr)
        if K == 0:
            return {}
        pos = {lab: i for i, lab in enumerate(labels_arr)}
        yt_pos = np.array([pos[v] for v in yt.ravel()], dtype=np.int64)
        yp_pos = np.array([pos[v] for v in yp.ravel()], dtype=np.int64)
        (_hits, _misses, accuracy, balanced_accuracy, supports, precisions,
         recalls, f1s, macro_avgs, weighted_avgs) = fast_classification_report(yt_pos, yp_pos, nclasses=K)
        out: dict = {}
        for i, lab in enumerate(labels_arr):
            out[str(lab)] = {
                "precision": float(precisions[i]),
                "recall": float(recalls[i]),
                "f1-score": float(f1s[i]),
                "support": int(supports[i]),
            }
        out["accuracy"] = float(accuracy)
        # balanced_accuracy/macro_avgs were computed but pre-fix silently dropped here (only
        # accuracy + per-class rows + weighted avg reached the dict).
        out["balanced_accuracy"] = float(balanced_accuracy)
        out["macro avg"] = {
            "precision": float(macro_avgs[0]),
            "recall": float(macro_avgs[1]),
            "f1-score": float(macro_avgs[2]),
            "support": int(supports.sum()),
        }
        out["weighted avg"] = {
            "precision": float(weighted_avgs[0]),
            "recall": float(weighted_avgs[1]),
            "f1-score": float(weighted_avgs[2]),
            "support": int(supports.sum()),
        }
        return out

    res = []
    _install_report_warning_filters()
    with nullcontext():  # keeps this body's indentation; see _install_report_warning_filters

        for position, qty in tqdmu(X_test[by_column].value_counts().head(ntop).to_dict().items()):
            idx = X_test[by_column] == position

            preds = pipe.predict(X_test[idx])
            rp = _report_dict(y_test[idx], preds)

            failed = False
            for stats in rp.values():
                if type(stats) is dict:
                    if stats.get("support", 0) < min_population:
                        failed = True
                        break
            if not failed:
                stats = rp["weighted avg"]
                if stats:
                    res.append({by_column: position, count_col_name: qty, precision_col_name: stats["precision"], recall_col_name: stats["recall"]})

    by_position = pd.DataFrame(res)

    return by_position.sort_values(by=precision_col_name, ascending=False).reset_index(drop=True)


# ****************************************************************************************************************************
# Salvaged legacy evaluation helpers (copied from training_old.py / OldEnsembling.py)
# ****************************************************************************************************************************


def predictions_beautify_linear(preds: np.ndarray, known_outcomes: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """
    Adjust probabilities linearly toward ground-truth labels by mixing weight alpha.

    preds: 1D array of floats in [0,1]
    known_outcomes: 1D array of ints {0,1}
    alpha: mixing weight toward truth (0=no change, 1=fully corrected)

    Business use case: visualise the business-lift effect of a more accurate
    forecast without actually improving the model — useful for sensitivity /
    counterfactual analysis on thresholded decisions.

    Returns the adjusted probabilities as a numpy float array.
    """
    preds = np.asarray(preds, dtype=float)
    y = np.asarray(known_outcomes, dtype=float)
    return (1 - alpha) * preds + alpha * y


def _precision_at_top_decile(y_true: np.ndarray, preds: np.ndarray) -> float:
    """Fraction of positives among the top-10%-by-predicted-score rows (ties broken by original row position)."""
    y_true = np.asarray(y_true)
    preds = np.asarray(preds, dtype=float)
    n = len(preds)
    if n == 0:
        return 0.0
    k = max(1, n // 10)
    # lexsort with row-position tiebreak so tied
    # predictions don't make the top-decile pick depend on input row order.
    idx = np.lexsort((np.arange(n), -preds))[:k]
    return float(np.mean(y_true[idx]))


def plot_beautified_lift(
    preds: np.ndarray,
    y: np.ndarray,
    alphas: Sequence[float] = (0.0, 0.01, 0.05, 0.1, 0.2),
    metric: str = "precision_at_top_decile",
    ax: Optional["plt.Axes"] = None,
) -> Figure:
    """Plot metric(preds_beautified, y) as a function of alpha mixing weight.

    Supported metrics: 'auroc', 'auprc', 'precision_at_top_decile', 'brier'.
    Returns the matplotlib Figure (does not call plt.show()).
    """
    from mlframe.metrics.core import fast_roc_auc, fast_brier_score_loss, average_precision_score

    y = np.asarray(y)
    preds = np.asarray(preds, dtype=float)

    _score: Callable[[np.ndarray, np.ndarray], float]
    if metric == "auroc":
        _score = fast_roc_auc
    elif metric == "auprc":
        _score = average_precision_score
    elif metric == "brier":
        _score = fast_brier_score_loss
    elif metric == "precision_at_top_decile":
        _score = _precision_at_top_decile
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    xs = list(alphas)
    ys = [_score(y, predictions_beautify_linear(preds, y, alpha=a)) for a in xs]

    fig: Any
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    ax.plot(xs, ys, marker="o")
    ax.set_xlabel("alpha (mixing weight toward truth)")
    ax.set_ylabel(metric)
    ax.set_title(f"Beautified-lift: {metric} vs alpha")
    return cast(Figure, fig)


def _decimate_curve_vertices(arrays: tuple, max_points: int = 2000) -> tuple:
    """Uniform-stride decimation of parallel curve-vertex arrays for plotting; both endpoints are always kept.
    Display-only: metrics (AP / AUC / Brier) stay computed on the full data."""
    n = len(arrays[0])
    if n <= max_points:
        return arrays
    idx = np.linspace(0, n - 1, max_points).round().astype(np.int64)
    return tuple(a[idx] for a in arrays)


def plot_pr_curve(
    y: np.ndarray,
    preds: np.ndarray,
    show_calibration: bool = False,
    save_as: Optional[str] = None,
    thresh: float = 0.5,
    ax: Optional["plt.Axes"] = None,
) -> Figure:
    """Dual PR + ROC on same axes with PR baseline and classification_report logged at thresh.

    Standalone axes-based shim (returns a Figure; no production suite caller). The canonical
    binary curve charts in the suite are the FigureSpec panels in reporting/charts/binary.py
    (ROC / PR / SCORE_DIST / KS / THRESHOLD / GAIN); this helper stays for direct notebook use.
    Curve vertices are decimated to ~2000 points for plotting; all displayed metrics use full data.
    """
    from sklearn.metrics import precision_recall_curve, auc
    from mlframe.metrics.core import fast_brier_score_loss, average_precision_score, fast_roc_curve

    y = np.asarray(y)
    preds = np.asarray(preds, dtype=float)

    # A single-class y makes PR/ROC degenerate (prevalence 0 or 1, undefined AUC) and the baseline misleading. Refuse explicitly.
    if np.unique(y).size < 2:
        raise ValueError(f"plot_pr_curve: y must contain both classes; got a single class {np.unique(y).tolist()}.")

    precision, recall, _ = precision_recall_curve(y, preds)
    recall, precision = _decimate_curve_vertices((recall, precision))
    # The dummy (constant-prediction) PR baseline is analytic: a single threshold gives precision [prevalence, 1], recall [1, 0],
    # and AP = positive-class prevalence. Running precision_recall_curve on np.full(n, mode) wasted a full-n pass for 2 points.
    _classes, counts = np.unique(y, return_counts=True)
    prevalence = float(counts[-1]) / float(counts.sum())
    dummy_precision = np.array([prevalence, 1.0])
    dummy_recall = np.array([1.0, 0.0])
    pr_auc = average_precision_score(y, preds)
    dummy_pr_auc = prevalence

    fig: Any
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()

    ax.set_title("PRC/ROC, BrierLoss=%.3f" % fast_brier_score_loss(y, preds))
    ax.step(recall, precision, color="b", alpha=0.4, label="PR AUC=%.2f/%.2fR" % (pr_auc, dummy_pr_auc), where="post")
    ax.fill_between(recall, precision, alpha=0.2, color="b", step="post")
    ax.step(dummy_recall, dummy_precision, color="r", alpha=0.1, where="post")
    ax.fill_between(dummy_recall, dummy_precision, alpha=0.1, color="r", step="post")
    ax.set_xlabel("Recall/Fall-out")
    ax.set_ylabel("Precision/Recall")
    ax.set_ylim((0.0, 1.05))
    ax.set_xlim((0.0, 1.0))

    fpr, tpr, _ = fast_roc_curve(y, preds)
    roc_auc = auc(fpr, tpr)
    fpr_d, tpr_d = _decimate_curve_vertices((fpr, tpr))
    ax.plot(fpr_d, tpr_d, "b", label="ROC AUC=%0.3f" % roc_auc)
    ax.plot([0, 1], [0, 1], "r--")
    ax.legend(loc="lower right")

    if show_calibration:
        try:
            fraction_of_positives, mean_predicted_value = calibration_curve(y, preds, n_bins=50)
            ax.plot(mean_predicted_value, fraction_of_positives, "--g")
        except Exception as exc:  # best-effort: a calibration overlay is optional cosmetic decoration, never worth failing the chart over
            logger.warning("calibration overlay failed: %s", exc)

    if save_as:
        fig.savefig(ensure_parent_dir(save_as), bbox_inches="tight")

    try:
        logger.info("classification report at thresh=%s:\n%s", thresh, format_classification_report(y, (preds > thresh).astype(np.int64), nclasses=2))
    except Exception as exc:  # best-effort: the classification-report log line is optional diagnostic output
        logger.warning("classification_report failed: %s", exc)

    return cast(Figure, fig)


def plot_roc_curve(
    y: np.ndarray,
    preds: np.ndarray,
    show_calibration: bool = False,
    save_as: Optional[str] = None,
    ax: Optional["plt.Axes"] = None,
) -> Figure:
    """Simple ROC + diagonal, calibration overlay optional. Returns Figure.

    Source: OldEnsembling.plot_roc (preferred over the Models.py duplicate
    because it includes the calibration overlay).
    """
    from sklearn.metrics import auc
    from mlframe.metrics.core import fast_roc_curve

    y = np.asarray(y)
    preds = np.asarray(preds, dtype=float)

    fpr, tpr, _ = fast_roc_curve(y, preds)
    roc_auc = auc(fpr, tpr)
    fpr_d, tpr_d = _decimate_curve_vertices((fpr, tpr))

    fig: Any
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()

    ax.set_title("ROC")
    ax.plot(fpr_d, tpr_d, "b", label="AUC = %0.2f" % roc_auc)
    ax.plot([0, 1], [0, 1], "r--")
    ax.set_xlim((0.0, 1.0))
    ax.set_ylim((0.0, 1.0))
    ax.set_ylabel("Recall")
    ax.set_xlabel("Fall-out")
    ax.legend(loc="lower right")

    if show_calibration:
        try:
            fraction_of_positives, mean_predicted_value = calibration_curve(y, preds, n_bins=50)
            ax.plot(mean_predicted_value, fraction_of_positives)
        except Exception as exc:  # best-effort: a calibration overlay is optional cosmetic decoration, never worth failing the chart over
            logger.warning("calibration overlay failed: %s", exc)

    if save_as:
        fig.savefig(ensure_parent_dir(save_as), bbox_inches="tight")

    return cast(Figure, fig)
