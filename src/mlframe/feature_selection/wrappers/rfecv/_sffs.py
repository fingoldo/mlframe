"""Feature selection within ML pipelines. Wrappers methods. Currently includes recursive feature elimination."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pyutilz.numbalib import set_numba_random_seed  # noqa: F401
from sklearn.base import (
    clone,
)
from sklearn.dummy import DummyClassifier, DummyRegressor  # noqa: F401
from sklearn.model_selection import (
    GroupShuffleSplit,  # noqa: F401
    StratifiedShuffleSplit,  # noqa: F401
)
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)


def _mean_importance(feature_importances: dict) -> dict:
    """Mean of the non-NaN importances of every feature across all runs (a value that is not a number is skipped)."""
    from collections import defaultdict

    fi_acc = defaultdict(list)
    for _fi in feature_importances.values():
        for feat, val in _fi.items():
            try:
                if val is not None and not (isinstance(val, float) and np.isnan(val)):
                    fi_acc[feat].append(float(val))
            except (TypeError, ValueError):  # noqa: PERF203 - per-iteration fault isolation is intentional, not a hoisting candidate
                continue
    return {f: float(np.mean(v)) for f, v in fi_acc.items() if v}


def _take_rows(a, idx):
    """Row-subset ``a`` by positional ``idx`` for pandas objects and arrays alike."""
    return a.iloc[idx] if hasattr(a, "iloc") else np.asarray(a)[idx]


def _weighted_cv_scores(estimator, X, y, cv, scoring, sample_weight, groups) -> np.ndarray:
    """Per-fold scores where the estimator is fit with ``sample_weight`` AND the scorer receives the fold-test weights.

    ``cross_val_score`` only forwards the weights to ``fit``; the main CV path also weights the scorer, so the swap trials do the same here.
    """
    from sklearn.metrics import check_scoring

    from ._fit_fold import _score_with_optional_weight

    sw = np.asarray(sample_weight)
    # cross_val_score resolves a scoring name (or None) itself; this loop calls the scorer directly, so it resolves it the same way first:
    # a bare "accuracy" here raised inside every weighted trial and the swap pass silently evaluated nothing.
    scorer = check_scoring(estimator, scoring=scoring)
    scores = []
    for train_idx, test_idx in cv.split(X, y, groups):
        fitted = clone(estimator)
        fitted.fit(_take_rows(X, train_idx), _take_rows(y, train_idx), sample_weight=sw[train_idx])
        scores.append(float(_score_with_optional_weight(scorer, fitted, _take_rows(X, test_idx), _take_rows(y, test_idx), sw[test_idx])))
    return np.asarray(scores, dtype=float)


def _sffs_swap_pass(
    self, X, y, estimator, cv, scoring,
    best_nfeatures: int, best_score_ref: float,
    selected_features_per_nfeatures: dict, feature_importances: dict,
    original_features, evaluated_scores_mean: dict,
    evaluated_scores_std: dict, verbose: int, ndigits: int,
    X_estimator=None, col_pos=None,
) -> None:
    """Replace each of the K worst-FI kept features with each of the K best-FI dropped features and accept any swap that improves the CV score. Mutates
    selected_features_per_nfeatures / evaluated_scores_* in place. Cost: O(K) extra CV evaluations executed via sklearn.model_selection.cross_val_score.
    """
    from sklearn.model_selection import cross_val_score

    K = int(self.swap_top_k)
    best_set = list(selected_features_per_nfeatures.get(best_nfeatures, []))
    if len(best_set) < 1:
        return

    fi_mean = _mean_importance(feature_importances)

    # Worst K kept (features with no FI history get 0). Add feature name as deterministic tiebreaker - many features tie at fi_mean=0 (no FI history); without the
    # tiebreak, which feature wins the swap depends on Python set/list iteration order, silently flipping selection across runs.
    kept_sorted = sorted(best_set, key=lambda f: (fi_mean.get(f, 0.0), str(f)))
    swap_out = kept_sorted[:K]
    # Best K dropped.
    not_in_set = [f for f in original_features if f not in set(best_set)]
    # For the reverse-desc side, negate score then ascend alphabetically so the deterministic tiebreaker is uniform-direction.
    not_sorted = sorted(not_in_set, key=lambda f: (-fi_mean.get(f, 0.0), str(f)))
    swap_in = not_sorted[:K]

    # W6: thread the caller's sample_weight into the swap pass's own cross_val_score calls, matching the main CV-elimination path's weighting - was previously always
    # unweighted with no disclosure (the existing docstring/call-site comment only names fit_params/val_cv/early-stopping as skipped, sample_weight is a distinct code
    # path). sklearn 1.8's cross_val_score only accepts the metadata-routing `params=` kwarg (the old `fit_params=` was removed), and with enable_metadata_routing at
    # its default False, params={"sample_weight": full_length_array} still auto-slices per CV fold exactly like the old fit_params did.
    _sw = getattr(self, "_fit_sample_weight_", None)
    _cv_score_kwargs: dict = {}
    _groups = getattr(self, "_fit_groups_", None)
    if _groups is not None:
        _cv_score_kwargs["groups"] = _groups
    _mean_w = float(getattr(self, "mean_perf_weight", 1.0))
    _std_w = float(getattr(self, "std_perf_weight", 0.0))

    _pins = list(getattr(self, "_must_include_resolved", None) or [])
    cur_set = list(best_set)
    cur_score = float(best_score_ref)
    n_swaps_accepted = 0
    for out_f, in_f in zip(swap_out, swap_in):
        trial_set = [in_f if f == out_f else f for f in cur_set]
        # 32-F10: the main loop scores ``must_include + subset``; the CV here must include the pins too, but the stored subset stays pin-less.
        _fit_cols = list(_pins) + trial_set
        try:
            if X_estimator is not None and col_pos is not None:
                # All-numeric fast path: feed the estimator numpy column-subsets by integer position so cross_val_score's inner fits/predicts skip the per-call pandas
                # reconversion. float64 mirror -> bit-identical to ``X[trial_set]`` for the all-numeric case.
                pos = [col_pos[f] for f in _fit_cols]
                trial_X = X_estimator[:, pos]
            elif isinstance(X, pd.DataFrame):
                trial_X = X[_fit_cols]
            else:
                _of = list(original_features)
                idx = [_of.index(f) if f in _of else f for f in _fit_cols]
                trial_X = X[:, idx]
            if _sw is not None:
                trial_scores = _weighted_cv_scores(estimator, trial_X, y, cv, scoring, _sw, _groups)
            else:
                trial_scores = cross_val_score(
                    clone(estimator), trial_X, y, cv=cv,
                    scoring=scoring, n_jobs=1,
                    **_cv_score_kwargs,
                )
        except Exception as _exc:
            if verbose:
                log_throttle(
                    logger,
                    "rfecv_sffs_swap_evaluation_failed",
                    logging.WARNING,
                    "SFFS swap %s -> %s evaluation failed (%s); skipping pair.",
                    out_f, in_f, _exc,
                )
            else:
                logger.debug("SFFS swap %s -> %s evaluation failed (%s); skipping pair.", out_f, in_f, _exc)
            continue
        if trial_scores is None or len(trial_scores) == 0:
            continue
        trial_mean = float(np.nanmean(trial_scores))
        trial_std = float(np.nanstd(trial_scores))
        # ``cur_score`` is the main loop's objective (mean * w - std * w'), so the trial is scored by the same formula.
        trial_final = trial_mean * _mean_w - trial_std * _std_w
        if trial_final > cur_score:
            if verbose:
                logger.info(
                    "SFFS swap accepted: %s -> %s improved %.*f -> %.*f",
                    out_f, in_f, ndigits, cur_score, ndigits, trial_final,
                )
            cur_set = trial_set
            cur_score = trial_final
            n_swaps_accepted += 1
            # |trial_set| == |best_set|, so this overwrites the entry for that nfeatures count.
            _n = len(trial_set)
            selected_features_per_nfeatures[_n] = trial_set
            evaluated_scores_mean[_n] = trial_mean
            evaluated_scores_std[_n] = trial_std

    if verbose:
        logger.info(
            "SFFS swap pass: %d/%d paired swaps accepted (best score %.*f).",
            n_swaps_accepted, min(len(swap_out), len(swap_in)), ndigits, cur_score,
        )

# sklearn 1.6 deprecated _get_tags / _more_tags in favour of __sklearn_tags__, which returns a sklearn.utils.Tags dataclass carrying
# classifier/regressor type info, input contract, and request metadata. Without overriding it, downstream sklearn helpers
# (estimator_html_repr, check_is_fitted, set_config(transform_output=...)) see RFECV as a generic transformer with no estimator-type
# tag and may mis-route routing requests. Delegate to the wrapped estimator's tags.
