"""Per-fold CV evaluator carved out of ``RFECV.fit``.

Holds ``_eval_fold_body`` - the function previously defined as a nested closure inside ``fit``. Closure-captured outer locals are now explicit kwargs; the four mutable containers (``scores``, ``feature_importances``, ``fitted_estimators``, ``dummy_scores``) are passed by reference so the parent's outer-loop state observes the worker-thread appends exactly as it did with the closure (GIL-atomic ``list.append`` / dict assignment).

Behavioural equivalence: the body is the verbatim pre-carve body. The signature is the union of every name the original closure resolved: 4 mutable containers + 25 readonly locals.
"""
from __future__ import annotations

import functools
import inspect
import logging
import threading
from typing import Any, Optional
from contextlib import nullcontext

import numpy as np
import pandas as pd

from pyutilz.pythonlib import suppress_stdout_stderr

from sklearn.base import clone

from mlframe.config import CATBOOST_MODEL_TYPES
from mlframe.core.helpers import has_early_stopping_support
# compute_cb_text_processing is imported lazily at its (CatBoost-text-only) call
# sites below: importing it eagerly pulls the whole mlframe.training.helpers
# module, which drags xgboost + lightgbm -> dask.distributed (~2s) onto every
# feature-selection import even though it is only needed for CatBoost text folds.
from mlframe.preprocessing.transforms import pack_val_set_into_fit_params
from mlframe.estimators.baselines import get_best_dummy_score

from .._helpers import (
    get_feature_importances,
    split_into_train_test,
)

from mlframe.utils.log_throttle import log_throttle
from ._fold_scores import add_fold_score
from ._prescreen import _fold_universe_key

logger = logging.getLogger("mlframe.feature_selection.wrappers.rfecv")

# Folds run concurrently under joblib(prefer="threads", require="sharedmem") in _fit_outer_loop; they all
# mutate the SAME shared containers (scores / feature_importances / fitted_estimators / dummy_scores) plus
# self._signed_importances. Individual list.append / dict-set are GIL-atomic, but a fold does several of
# them as a logical group; an explicit lock makes each fold's commit of its results atomic w.r.t. other
# folds so a reader (or a concurrent committer) never observes a half-written fold.
_FOLD_STATE_LOCK = threading.Lock()


def _apply_fold_prescreen(self, train_index, current_features):
    """Restrict the searched subset to the features that survive THIS fold's train-only prescreen.

    Nested prescreen: the universes are precomputed in fit, keyed by the pre-frac fold train-index bytes. A feature that
    survived the global prescreen only via this fold's test rows is dropped here, so the fold score is honest. If the
    mask would empty the subset, the fold keeps it unmasked rather than fit 0 features; a fold that matches no
    universe at all is announced (``_warn_unmatched_prescreen_fold``).
    """
    _pfu = getattr(self, "_prescreen_fold_universes", None)
    if _pfu is None:
        return current_features
    _fold_set = _pfu.get(_fold_universe_key(train_index))
    if _fold_set is None:
        _warn_unmatched_prescreen_fold()
        return current_features
    _masked = [f for f in current_features if f in _fold_set]
    if not _masked:
        log_throttle(
            logger, "rfecv_nested_prescreen_fold_mask_empty", logging.WARNING,
            "RFECV: no searched feature survives a fold's train-only prescreen; that fold keeps the unmasked subset, which includes features chosen with its test rows.",
        )
        return current_features
    return _masked


def _warn_unmatched_prescreen_fold() -> None:
    """Say, once, that a fold's rows matched no precomputed per-fold prescreen.

    Its score then uses the full-data prescreen, which saw the fold's own test rows - the leak the nested prescreen exists
    to remove. The usual cause is a splitter that repartitions on every call.
    """
    log_throttle(
        logger, "rfecv_nested_prescreen_fold_unmatched", logging.WARNING,
        "RFECV: a fold's train rows match no precomputed per-fold prescreen (a non-deterministic splitter?); that fold is "
        "scored on the full-data prescreen universe, which saw its test rows.",
    )


def _resolve_n_repeats(self) -> int:
    """Permutation repeats for a fold: the wide-data guard's ``_effective_n_repeats`` when set, else ``n_repeats``; a missing or zero value means 5."""
    n_rep = getattr(self, "_effective_n_repeats", None)
    if n_rep is None:
        n_rep = getattr(self, "n_repeats", 5)
    return int(n_rep) if n_rep else 5


@functools.lru_cache(maxsize=256)
def _fit_accepts_sample_weight(fit_func) -> bool:
    """Whether an estimator's ``fit`` accepts ``sample_weight`` (explicit param or **kwargs).

    ``inspect.signature`` was being re-introspected per estimator per fold per elimination step even
    though the answer depends only on the estimator class. Cache on the unbound fit function so every
    fold/step reuses one signature parse. Returns False on un-introspectable callables (matches the
    prior try/except (TypeError, ValueError) -> skip behaviour exactly)."""
    try:
        sig = inspect.signature(fit_func)
    except (TypeError, ValueError) as _exc:
        logger.debug("_fit_accepts_sample_weight fell back to its default after %s", type(_exc).__name__)
        return False
    params = sig.parameters
    return "sample_weight" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _subsample_train_index(train_index, frac, fold_seed):
    """A ``frac`` subsample of the fold's train rows in the fold's own row order: under a time-ordered CV ``train_index`` is chronological and the nested
    early-stopping split holds out its tail, which a shuffled subsample would turn into random rows. The RNG is per fold (no shared ``self._rng``) so parallel folds do not race."""
    if not frac:
        return train_index
    size = int(len(train_index) * frac)
    if size <= 10:
        return train_index
    local_rng = np.random.default_rng(fold_seed)
    return train_index[np.sort(local_rng.choice(len(train_index), size=size, replace=False))]


def _try_cached_border_fit(fitted, *, source, X_train, y_train, fit_features, fit_params, train_rows, sample_weight) -> bool:
    """CatBoost-only: fit through a Pool quantized with the fold's cached borders (bit-identical to the generic fit). ``False`` -> caller fits generically."""
    from ._cb_border_cache import fit_catboost_with_cached_borders, is_supported

    if not is_supported(fitted, fit_params):
        return False
    _kw = {k: v for k, v in fit_params.items() if k != "sample_weight"}
    _sw = fit_params.get("sample_weight", sample_weight)
    with suppress_stdout_stderr():
        return fit_catboost_with_cached_borders(
            fitted, source=source, X_train=X_train, y_train=y_train, fit_features=list(fit_features), fit_params=_kw, train_rows=train_rows, sample_weight=_sw,
        )


def _clone_with_cb_text_processing(est_proto, X_train, filtered_fit_params, early_stopping_supported):
    """Clone ``est_proto``; a CatBoost clone with text features on an early-stopping fold also gets ``text_processing`` sized to the fold's row count."""
    fitted = clone(est_proto)
    if not early_stopping_supported:
        return fitted
    if not (filtered_fit_params.get("text_features") or []) or "CatBoost" not in type(fitted).__name__:
        return fitted
    from mlframe.training.helpers import compute_cb_text_processing

    fold_rows = X_train.shape[0] if hasattr(X_train, "shape") else None
    tp = compute_cb_text_processing(fold_rows) if fold_rows is not None else None
    if tp is not None and hasattr(fitted, "set_params"):
        try:
            fitted.set_params(text_processing=tp)
        except Exception as e:  # nosec B110 - swallow converted to debug-log, non-fatal by design
            logger.debug("suppressed: %s", e)
    return fitted


def _score_with_optional_weight(scoring, fitted, X_test, y_test, test_sample_weight):
    """Score on the fold-test rows, forwarding ``sample_weight`` when the scorer accepts it (make_scorer callables do, bare callables may not)."""
    if test_sample_weight is None:
        return scoring(fitted, X_test, y_test)
    try:
        return scoring(fitted, X_test, y_test, sample_weight=test_sample_weight)
    except TypeError as _exc:
        log_throttle(
            logger, "rfecv_scorer_rejects_sample_weight", logging.WARNING,
            "RFECV: the scorer rejected sample_weight (%s); fold test rows are scored UNWEIGHTED while the estimator was fit weighted.", _exc,
        )
        return scoring(fitted, X_test, y_test)


def _split_early_stopping_val(
    *,
    val_cv: Any,
    groups: Any,
    train_index: Any,
    X_train: Any,
    y_train: Any,
    verbose: Any,
    fit_features: Any,
    cat_features: Any,
    estimator: Any,
    early_stopping_rounds: Any,
    current_features: Any,
    fit_params: dict,
    estimators_list: Any = None,
    per_type_fit_params: Optional[dict] = None,
) -> tuple[Any, Any, Any, Any, dict, dict]:
    """Carve the early-stopping validation split out of the fold's train rows and build the matching fit params.

    Returns ``(X_train, y_train, X_val, true_train_index, temp_fit_params, filtered_fit_params)``."""
    _filtered_fit_params: dict = {}
    # Additional early-stopping split from X_train.
    if groups is not None:
        if isinstance(groups, pd.Series):
            train_groups = groups.iloc[train_index]
        else:
            train_groups = groups[train_index]
    else:
        train_groups = None

    splits = list(val_cv.split(X=X_train, y=y_train, groups=train_groups))
    true_train_index, val_index = splits[-1]

    X_train, y_train, X_val, y_val = split_into_train_test(X=X_train, y=y_train, train_index=true_train_index, test_index=val_index)
    if verbose > 2:
        logger.debug("Val set size=%d, val idx sum=%d", len(y_val), val_index.sum())

    # If the estimator type is known, craft early-stopping fit params tailored to it.
    # Index cat features against fit_features (the ACTUAL X_train/X_val column
    # order = must_include_resolved + current_features), NOT current_features:
    # otherwise must_include's prepended columns shift every index by
    # len(must_include) and any categorical must_include column is dropped,
    # so CatBoost treats the wrong columns as categorical.
    temp_cat_features = [fit_features.index(var) for var in cat_features if var in fit_features] if cat_features else None

    temp_fit_params = pack_val_set_into_fit_params(
        model=estimator,
        X_val=X_val,
        y_val=y_val,
        early_stopping_rounds=early_stopping_rounds,
        cat_features=temp_cat_features,
    )
    # Filter feature-list keys (cat_features / text_features / embedding_features) coming in via fit_params to only columns present in the current selector iteration. Otherwise names from the outer call reference columns dropped by the current iteration and CB raises ``Error while processing column for feature 'cat_0'``.
    # cat_features: pack_val_set_into_fit_params above already injected index-based temp_cat_features IFF that list was non-empty. When empty (current_features doesn't intersect self.cat_features) we MUST still pass a name-list filtered to current_features so CB doesn't fall back to auto-detect on numerically-encoded category columns (target-encoded cats look like floats and trip CB's "Invalid type for cat_feature").
    # When current_features holds integer indices (ndarray X path), set-membership against string column names always misses; in that case the user-supplied lists pass through unfiltered (the inner estimator can deal with missing column references on its own).
    _features_are_integer = len(current_features) > 0 and isinstance(current_features[0], (int, np.integer))
    _current_set = set(current_features) if not _features_are_integer else None
    _filter_fold_fit_params(fit_params, temp_fit_params, _current_set, _filtered_fit_params)
    temp_fit_params.update(_filtered_fit_params)
    if per_type_fit_params is not None:
        # Multi-estimator: each estimator class gets early-stopping kwargs built for ITS fit signature (or none when it has no
        # early-stopping support), not the first estimator's.
        for _proto in estimators_list or ():
            _tname = type(_proto.steps[-1][1] if hasattr(_proto, "steps") else _proto).__name__
            if _tname in per_type_fit_params:
                continue
            if has_early_stopping_support(_tname):
                _own = pack_val_set_into_fit_params(
                    model=_proto, X_val=X_val, y_val=y_val, early_stopping_rounds=early_stopping_rounds, cat_features=temp_cat_features,
                )
                _own_filtered: dict = {}
                _filter_fold_fit_params(fit_params, _own, _current_set, _own_filtered)
                _own.update(_own_filtered)
                per_type_fit_params[_tname] = _own
            else:
                _plain: dict = {}
                _filter_fold_fit_params(fit_params, {}, _current_set, _plain)
                per_type_fit_params[_tname] = _plain
    return X_train, y_train, X_val, true_train_index, temp_fit_params, _filtered_fit_params


def _fold_slice_is_empty(
    nfold: Any,
    searched_n: int,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    scores: list,
    feature_importances: dict,
) -> bool:
    """True (after logging the error and recording a NaN score + empty FI run) when the fold's train or test slice has no rows."""
    # Empty-train guard: heavy upstream filtering (small n + outlier_detection + trainset_aging_limit) can collapse X_train / y_train to 0 rows on a CV fold; CatBoost then raises "Labels variable is empty" deep in C++ Pool init. Skip the fold cleanly with a NaN score; sklearn's RFECV does the same on degenerate inner folds.
    _x_n = X_train.shape[0] if hasattr(X_train, "shape") else None
    _y_n = len(y_train) if y_train is not None and hasattr(y_train, "__len__") else None
    if (_x_n is not None and _x_n == 0) or (_y_n is not None and _y_n == 0):
        # Always-on ERROR (not verbose-gated) so the operator sees the empty-fold collapse. Root cause is upstream filter aggression (OD + trainset_aging_limit together can shrink the inner-CV training fraction below cv splits) - fix that, not this guard.
        logger.error(
            "wrappers.fit: skipping fold %s - empty train slice "
            "(rows=%s, target_len=%s). Upstream filters reduced "
            "the train batch to zero. Investigate "
            "outlier_detection contamination + "
            "trainset_aging_limit interactions.",
            nfold, _x_n, _y_n,
        )
        with _FOLD_STATE_LOCK:
            add_fold_score(scores, nfold, np.nan)
            feature_importances[f"{searched_n}_{nfold}"] = {}
        return True
    # Empty-TEST guard (symmetric to the empty-train guard above): the same upstream filtering can collapse the
    # TEST slice to 0 rows on a fold, and scoring(...) on a 0-row slice then raises and ABORTS the whole
    # sequential fit instead of skipping. Skip the fold with a NaN score, matching the train-side behaviour.
    _xt_n = X_test.shape[0] if hasattr(X_test, "shape") else None
    _yt_n = len(y_test) if y_test is not None and hasattr(y_test, "__len__") else None
    if (_xt_n is not None and _xt_n == 0) or (_yt_n is not None and _yt_n == 0):
        logger.error(
            "wrappers.fit: skipping fold %s - empty test slice (rows=%s, target_len=%s); scoring cannot run. "
            "Upstream filters reduced the test batch to zero.",
            nfold, _xt_n, _yt_n,
        )
        with _FOLD_STATE_LOCK:
            add_fold_score(scores, nfold, np.nan)
            feature_importances[f"{searched_n}_{nfold}"] = {}
        return True
    return False


def _fit_score_one_estimator(
    self: Any,
    *,
    est_idx: int,
    est_proto: Any,
    first_fitted: Any,
    nfold: Any,
    fold_seed: Any,
    train_index: Any,
    true_train_index: Any,
    fit_features: Any,
    current_features: Any,
    X: Any,
    X_estimator: Any,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    X_val: Any,
    temp_fit_params: dict,
    filtered_fit_params: dict,
    per_type_fit_params: Optional[dict] = None,
    fold_train_sw: Any,
    fold_test_sw: Any,
    frac: Any,
    val_cv: Any,
    estimator_type: Any,
    scoring: Any,
    importance_getter: Any,
    must_include_resolved: Any,
    n_estimators: int,
    current_features_n: Optional[int] = None,
    keep_estimators: Any,
    fitted_estimators: dict,
) -> tuple[Any, Optional[tuple[str, dict]]]:
    """Fit one estimator of the fold, score it and compute its importances.

    Returns ``(score, fi_run)`` where ``fi_run`` is ``(key, importances)`` or None when a NaN score drops the run from the voting pool."""
    _fi_run: Optional[tuple[str, dict]] = None
    if est_idx == 0:
        # First estimator was already cloned + text_processing tuned above as ``first_fitted``.
        _fitted = first_fitted
    else:
        _fitted = _clone_with_cb_text_processing(est_proto, X_train, filtered_fit_params, val_cv and has_early_stopping_support(estimator_type))

    _model_type_name = type(_fitted).__name__
    _ctx = suppress_stdout_stderr() if _model_type_name in CATBOOST_MODEL_TYPES else nullcontext()
    # Build per-call fit kwargs: only attach sample_weight when the estimator's fit signature accepts it. CatBoost / LGBM / sklearn estimators all accept it; some custom shims may not, so introspect.
    _own_params = (per_type_fit_params or {}).get(_model_type_name) if est_idx > 0 else None
    _per_est_fit_params = dict(temp_fit_params if _own_params is None else _own_params)
    if fold_train_sw is not None and "sample_weight" not in _per_est_fit_params:
        # Key the cached signature lookup on the UNBOUND fit function (same per estimator class); the bound
        # method object differs per fold instance and would never cache-hit. Fall back to introspecting the
        # bound method directly if __func__ is unavailable (C-level / functools-wrapped callables).
        _fit_key = getattr(_fitted.fit, "__func__", _fitted.fit)
        if _fit_accepts_sample_weight(_fit_key):
            _per_est_fit_params["sample_weight"] = fold_train_sw
        else:
            log_throttle(
                logger, "rfecv_estimator_fit_lacks_sample_weight", logging.WARNING,
                "RFECV: %s.fit does not accept sample_weight; the folds are fit UNWEIGHTED while the scorer is weighted.", _model_type_name,
            )
    _fast_done = getattr(self, "cb_cached_borders", True) and frac is None and _try_cached_border_fit(
        _fitted, source=X_estimator if X_estimator is not None else X, X_train=X_train, y_train=y_train, fit_features=fit_features,
        fit_params=_per_est_fit_params, train_rows=(train_index if true_train_index is None else train_index[true_train_index]),
        sample_weight=fold_train_sw,
    )
    if not _fast_done:
        with _ctx:
            _fitted.fit(X=X_train, y=y_train, **_per_est_fit_params)
    _score = _score_with_optional_weight(scoring, _fitted, X_test, y_test, fold_test_sw)

    # FI is computed on the actual fit_features.
    # F4/F5/F10/F11: pass through the rescale-source
    # and aggregation knobs so coef_ uses train-side stds (not test) and
    # multiclass collapses via max (not sum); CPI uses min_samples_leaf
    # instead of a fixed depth cap.
    _fi_full = get_feature_importances(
        model=_fitted, current_features=fit_features,
        data=X_test, reference_data=X_val, target=y_test,
        train_data=X_train, train_target=y_train,
        importance_getter=importance_getter,
        multiclass_coef_aggregation=getattr(self, "multiclass_coef_aggregation", "max"),
        coef_scale_source=getattr(self, "coef_scale_source", "train"),
        cpi_max_depth=getattr(self, "cpi_max_depth", None),
        cpi_min_samples_leaf=int(getattr(self, "cpi_min_samples_leaf", 10)),
        # Prefer the wide-data-guard's effective n_repeats (set in RFECV.fit) over the user-facing self.n_repeats.
        n_repeats=_resolve_n_repeats(self),
        # W3: get_feature_importances' own default (random_state=0) was never overridden here, so
        # every permutation/CPI FI computation across every fold of every outer iteration drew
        # from the identical RNG seed - the fold-voting ensemble's cross-fold permutation-noise
        # component was less independent than it appeared. fold_seed is already deterministic
        # (derived from self._rng per fold) and distinct per fold, matching the pattern the
        # frac-subsampling local_rng above already uses.
        random_state=int(fold_seed),
    )
    if must_include_resolved:
        must_set = set(must_include_resolved)
        _fi = {k: v for k, v in _fi_full.items() if k not in must_set}
    else:
        _fi = _fi_full

    _est_suffix = f"_e{est_idx}" if n_estimators > 1 else ""
    # F7: key by the SEARCHED N (unmasked), not the per-fold prescreen-masked length.
    _key = f"{current_features_n if current_features_n is not None else len(current_features)}_{nfold}{_est_suffix}"
    # F14: if THIS estimator's score on THIS fold was NaN, drop its FI from the voting pool. A failed/degenerate
    # estimator-fold pair should not contribute to the next-subset rank vote. Keep the score in _est_scores so the across-estimator
    # aggregation (min) still sees it (and propagates NaN to the score curve, which is the diagnostic signal). Opt-out via
    # drop_nan_score_fi=False.
    _drop_nan_fi = getattr(self, "drop_nan_score_fi", True)
    if not (_drop_nan_fi and isinstance(_score, float) and np.isnan(_score)):
        _fi_run = (_key, _fi)
        # Sign-harmony aggregation (importance_agg='dispatched'): also stash the SIGNED, scale-corrected
        # coef for the linear family so the cross-fold aggregator can detect sign flips. Tree / kernel
        # families and the legacy path skip this (None / no native coef -> no-op).
        _record_signed_linear_coef(self, _fitted, fit_features, X_train, must_include_resolved, _key)
    if keep_estimators:
        with _FOLD_STATE_LOCK:
            fitted_estimators[_key] = _fitted
    return _score, _fi_run


def _commit_fold_scores(est_scores: list, est_fi_runs: list, scores: list, feature_importances: dict, nfold: Any = None) -> float:
    """Aggregate the per-estimator scores into the fold score, publish it and every FI run under the fold-state lock; returns the score."""
    # Aggregate fold score via worst-case (min) across estimators given sklearn's "higher is better". Mean would let one strong estimator (e.g. RF on 2 informative features) mask the fact that another (e.g. LR) needs more features to converge; worst-case forces N to be where ALL estimators agree it's sufficient. For the singular path (len-1 list), min == mean.
    # Worst case over estimators: an estimator that produced no score is unknown, not a pass, so a NaN makes the fold NaN rather than
    # dropping the failing estimator and letting the rest decide the fold.
    if est_scores and not any(np.isnan(s) for s in est_scores):
        score = float(np.min(est_scores))
    else:
        score = float("nan")
    with _FOLD_STATE_LOCK:
        add_fold_score(scores, nfold, score)
        # Persist every estimator's FI run.
        feature_importances.update({_k: _fi for _k, _fi in est_fi_runs})
    return score


def _append_fold_dummy_score(
    self: Any,
    *,
    score: float,
    estimator: Any,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    scoring: Any,
    fold_train_sw: Any,
    fold_test_sw: Any,
    dummy_scores: list,
) -> None:
    """Compute the N=0 dummy baseline for this fold and append it to ``dummy_scores``."""
    # Dummy baselines serve as fitness @ 0 features.
    if not self.nofeatures_dummy_scoring:
        # Sign-direction-agnostic "worse than model" placeholder. ``score/10`` silently put the dummy ABOVE the model when _sign==+1 and score was negative (e.g. R^2 < 0). Subtracting a positive number always makes the score worse under both sklearn conventions; use a magnitude-relative fudge so it scales with the metric in play (log-loss ~0.5, MSE ~1e6, R^2 ~1).
        fudge = max(abs(score), 1e-3) * 9.0
        _dummy = score - fudge
    else:
        # Computed OUTSIDE the lock (it can be slow); only the append is guarded.
        # W5: thread the SAME fold train/test weights the real per-N scores already use, so the
        # N=0 anchor (early-exit "dummy already beats this subset" check, cv_results_ diagnostic
        # row) is directly comparable to the weighted real-N scores instead of an apples-to-oranges
        # unweighted-vs-weighted comparison.
        _dummy = get_best_dummy_score(
            estimator=estimator, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, scoring=scoring,
            train_sample_weight=fold_train_sw, test_sample_weight=fold_test_sw,
        )
    with _FOLD_STATE_LOCK:
        dummy_scores.append(_dummy)


def _eval_fold_body(
    nfold,
    train_index,
    test_index,
    fold_seed,
    *,
    # readonly captures
    self,
    current_features,
    frac,
    must_include_resolved,
    X,
    y,
    X_estimator,
    col_pos,
    val_cv,
    estimator_type,
    groups,
    verbose,
    cat_features,
    early_stopping_rounds,
    fit_params,
    estimators_list,
    estimator,
    scoring,
    importance_getter,
    keep_estimators,
    evaluated_scores_mean,
    # mutable containers (passed by reference; mutations observable in caller)
    scores: list,
    feature_importances: dict,
    fitted_estimators: dict,
    dummy_scores: list,
):
    """Per-fold evaluation. Returns a dict or None on skip. Fold-local state (RNG, estimator clone, fit_params) is built fresh inside.

    Under ``n_jobs_effective > 1`` the per-fold ``scores.append`` calls happen from worker threads concurrently. The GIL makes ``list.append`` atomic so the result is order-INDEPENDENT for ``np.min(...)``-style aggregation, but per-fold log line ordering is best-effort. Don't rely on log order for fold attribution; emit ``nfold`` explicitly when needed.
    """
    if self.min_train_size and len(train_index) < self.min_train_size:
        return None

    _searched_n = len(current_features)
    current_features = _apply_fold_prescreen(self, train_index, current_features)

    train_index = _subsample_train_index(train_index, frac, fold_seed)

    # Actual fit/score uses must_include + optimiser's pick. current_features already lives in the search-universe complement (must_include filtered out at fit entry), so concatenation never duplicates.
    if must_include_resolved:
        fit_features = list(must_include_resolved) + list(current_features)
    else:
        fit_features = current_features
    X_train, y_train, X_test, y_test = split_into_train_test(
        X=X, y=y, train_index=train_index, test_index=test_index, features_indices=np.asarray(fit_features, dtype=object),
        X_estimator=X_estimator, col_pos=col_pos,
    )
    if verbose > 2:
        logger.debug("Train set size=%d, train idx sum=%d", len(y_train), train_index.sum())

    _filtered_fit_params: dict = {}
    _per_type_fit_params: Optional[dict] = {} if len(estimators_list) > 1 else None
    # Records the early-stopping val re-split (assigned inside the block below).
    # Stays None when no re-split runs, so the per-fold sample_weight slicing
    # knows whether X_train was narrowed to true_train_index.
    true_train_index = None
    if val_cv and has_early_stopping_support(estimator_type):
        X_train, y_train, X_val, true_train_index, temp_fit_params, _filtered_fit_params = _split_early_stopping_val(
            val_cv=val_cv, groups=groups, train_index=train_index, X_train=X_train, y_train=y_train, verbose=verbose,
            fit_features=fit_features, cat_features=cat_features, estimator=estimator, early_stopping_rounds=early_stopping_rounds,
            current_features=current_features, fit_params=fit_params,
            estimators_list=estimators_list, per_type_fit_params=_per_type_fit_params,
        )

    else:
        # No early-stopping split, but the constructor fit_params (cat/text features, estimator kwargs) must still reach the fit.
        _features_are_integer = len(current_features) > 0 and isinstance(current_features[0], (int, np.integer))
        temp_fit_params = {}
        _filter_fold_fit_params(fit_params, {}, None if _features_are_integer else set(current_features), temp_fit_params)
        _filtered_fit_params = dict(temp_fit_params)
        X_val = None

    # Per-fold sample_weight slicing. Estimator-side: pass via temp_fit_params only when the estimator's fit signature accepts sample_weight (sklearn convention). Scorer-side: detected at score-call time below (sklearn's _BaseScorer.__call__ accepts sample_weight=).
    _fold_train_sw = None
    _fold_test_sw = None
    if self._fit_sample_weight_ is not None:
        _full_train_sw = self._fit_sample_weight_[train_index]
        # When val_cv re-split X_train down to true_train_index above, the train
        # weights MUST follow the same re-slice - otherwise sample_weight is
        # longer than the (narrowed) X_train and estimator.fit() raises a
        # length-mismatch. true_train_index is None when no early-stopping val
        # re-split ran (both indices are positional; _fit_sample_weight_ is an
        # ndarray per _rfecv_fit_init).
        _fold_train_sw = _full_train_sw if true_train_index is None else _full_train_sw[true_train_index]
        _fold_test_sw = self._fit_sample_weight_[test_index]

    # Always clone per fold via sklearn.base.clone. copy.copy is a SHALLOW copy that shares mutable state (cat_features list, set_params side effects, warm_start buffers) across folds. clone() returns an unfitted estimator with the same constructor params and NO fitted state.
    fitted_estimator = clone(estimator)

    # Dynamic CB ``text_processing`` calibration for THIS fold's clone (not the outer estimator). RFECV folds are typically much smaller than the outer training set; with CB's default ``occurrence_lower_bound=50`` words that occur < 50 times in the fold are pruned, leaving an empty dictionary and HANGING CB's C++ ``_train`` loop. ``compute_cb_text_processing`` returns a config that scales the floor proportionally to fold rows, or None when the fold is large enough.
    _calibrate_catboost_text_processing(val_cv, estimator_type, _filtered_fit_params, fitted_estimator, X_train)

    # Empty train/test slice guard: skips the fold with a NaN score (see ``_fold_slice_is_empty``).
    if _fold_slice_is_empty(nfold, _searched_n, X_train, y_train, X_test, y_test, scores, feature_importances):
        return None
    # Multi-estimator: fit ALL estimators (singular case is a len-1 list). Score per fold = mean across estimators; FI runs stored under separate keys ("{N}_{fold}" for singular, "{N}_{fold}_e{idx}" for multi) so the voting layer treats each estimator's importances as an independent run.
    _est_scores = []
    _est_fi_runs = []  # list of (key, fi_dict)
    for _est_idx, _est_proto in enumerate(estimators_list):
        _score, _fi_run = _fit_score_one_estimator(
            self, est_idx=_est_idx, est_proto=_est_proto, first_fitted=fitted_estimator, nfold=nfold, fold_seed=fold_seed,
            train_index=train_index, true_train_index=true_train_index, fit_features=fit_features, current_features=current_features, current_features_n=_searched_n,
            X=X, X_estimator=X_estimator, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, X_val=X_val,
            temp_fit_params=temp_fit_params, filtered_fit_params=_filtered_fit_params, per_type_fit_params=_per_type_fit_params, fold_train_sw=_fold_train_sw,
            fold_test_sw=_fold_test_sw, frac=frac, val_cv=val_cv, estimator_type=estimator_type, scoring=scoring,
            importance_getter=importance_getter, must_include_resolved=must_include_resolved, n_estimators=len(estimators_list),
            keep_estimators=keep_estimators, fitted_estimators=fitted_estimators,
        )
        _est_scores.append(_score)
        if _fi_run is not None:
            _est_fi_runs.append(_fi_run)

    score = _commit_fold_scores(_est_scores, _est_fi_runs, scores, feature_importances, nfold)

    if 0 not in evaluated_scores_mean:

        _append_fold_dummy_score(
            self, score=score, estimator=estimator, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
            scoring=scoring, fold_train_sw=_fold_train_sw, fold_test_sw=_fold_test_sw, dummy_scores=dummy_scores,
        )


def _filter_fold_fit_params(fit_params, temp_fit_params, _current_set, _filtered_fit_params):
    """Filter the fit parameters down to those valid for this fold clone."""
    for _k, _v in fit_params.items():
        if _k == "cat_features":
            if "cat_features" in temp_fit_params:
                # temp's index-based cat_features wins; drop outer name list.
                continue
            if _v and _current_set is not None:
                _filtered = [c for c in _v if c in _current_set]
                _filtered_fit_params[_k] = _filtered or None
            elif _v:
                _filtered_fit_params[_k] = _v
            continue
        if _k in ("text_features", "embedding_features") and _v:
            if _current_set is not None:
                _filtered = [c for c in _v if c in _current_set]
                _filtered_fit_params[_k] = _filtered or None
            else:
                _filtered_fit_params[_k] = _v
            continue
        _filtered_fit_params[_k] = _v


def _calibrate_catboost_text_processing(val_cv, estimator_type, _filtered_fit_params, fitted_estimator, X_train):
    """Scale the CatBoost text-processing floor to the row count of this fold."""
    if val_cv and has_early_stopping_support(estimator_type):
        _temp_text_feats = _filtered_fit_params.get("text_features") or []
        if _temp_text_feats and "CatBoost" in type(fitted_estimator).__name__:
            from mlframe.training.helpers import compute_cb_text_processing

            _fold_rows = X_train.shape[0] if hasattr(X_train, "shape") else None
            _tp = compute_cb_text_processing(_fold_rows) if _fold_rows is not None else None
            if _tp is not None and hasattr(fitted_estimator, "set_params"):
                try:
                    fitted_estimator.set_params(text_processing=_tp)
                except Exception as _tp_exc:
                    logger.warning(
                        "RFECV inner fold: failed to set CB text_processing "
                        "(fold_rows=%s, exc=%s).", _fold_rows, _tp_exc,
                    )


def _record_signed_linear_coef(self, _fitted, fit_features, X_train, must_include_resolved, _key):
    """Record the signed linear coefficients for the dispatched importance aggregation."""
    if getattr(self, "importance_agg", "legacy") == "dispatched" and getattr(self, "_fi_family", None) == "linear":
        try:
            from mlframe.feature_selection.wrappers._helpers_importance_agg import get_signed_linear_coef
            _signed_full = get_signed_linear_coef(
                model=_fitted, current_features=fit_features, train_data=X_train,
                multiclass_coef_aggregation=getattr(self, "multiclass_coef_aggregation", "max"),
                coef_scale_source=getattr(self, "coef_scale_source", "train"),
            )
        except Exception as e:
            logger.warning("signed-coefficient extraction failed for this fold: %s", e)
            _signed_full = None
        if _signed_full is not None:
            if must_include_resolved:
                _mset = set(must_include_resolved)
                _signed = {k: v for k, v in _signed_full.items() if k not in _mset}
            else:
                _signed = _signed_full
            _store = getattr(self, "_signed_importances", None)
            if _store is not None:
                with _FOLD_STATE_LOCK:
                    _store[_key] = _signed
