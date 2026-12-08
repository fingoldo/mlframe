"""Aims at giving overfitting detection capability to models that do not support it natively.

``EarlyStoppingWrapper`` adds held-out-validation early stopping to estimators that do NOT expose it
natively. Three backends, picked automatically in priority order (cheapest correct path first):

  1. ``partial_fit`` -- drive the estimator's own incremental fit loop one mini-epoch at a time
     (SGD*/Perceptron/PassiveAggressive*/MLP*/NB...).
  2. ``staged_predict`` -- a single fit, then evaluate the val metric at EVERY boosting stage and pick
     the best stage (GradientBoosting* expose ``staged_predict``/``staged_predict_proba``). This is the
     efficient form of the warm-start "dichotomy": one fit yields the whole score-vs-stage curve, so no
     refitting is needed -- far cheaper than re-growing the ensemble step by step.
  3. ``warm_start`` incremental -- for estimators with a settable ``warm_start`` flag plus an incremental
     count attribute (``n_estimators`` for ensembles/boosters, ``max_iter`` for linear/MLP) but no
     ``staged_predict`` (RandomForest/ExtraTrees/Bagging...). Grow the count in batches, refit (warm-start
     reuses the already-built estimators), score the val fold each step, snapshot the best, stop on patience.

The capability is PROBED on attributes (never a hardcoded class list), mirroring
``training/diagnostics/learning_curve._supports_warm_start`` so lgb/xgb/sklearn wrappers and future
learners with the same API work automatically. The public contract -- ``fit`` /
``predict`` / ``predict_proba`` / ``best_model_`` / ``best_score_`` -- is identical across all backends.

Classifiers and regressors are both supported: ``partial_fit``'s ``classes=`` kwarg is dropped for
regressors, and the default scorer becomes NEGATIVE RMSE (greater-is-better, so maximising it minimises
RMSE) instead of accuracy. The same greater-is-better improvement rule drives all three backends.

This is a thin control loop (a handful of fits + scores), not a numeric kernel, so the cProfile /
acceleration-ladder rule does not apply -- the cost is entirely inside the wrapped estimator's fit.
"""

from __future__ import annotations

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

import copy
import time

from typing import Callable, Optional

import numpy as np
from sklearn.base import BaseEstimator, is_regressor, clone
from sklearn.utils.validation import check_is_fitted
from sklearn.linear_model import SGDClassifier
from mlframe.metrics.core import accuracy_ratio, fast_root_mean_squared_error

from pyutilz.pythonlib import store_params_in_object, get_parent_func_args

from .early_stopping_monotonic import MonotonicDeclineStopper
from mlframe.utils.log_throttle import log_throttle

# Incremental-count attributes a warm-start learner uses to grow capacity, in probe order: boosters/ensembles
# expose ``n_estimators``, linear/MLP expose ``max_iter``. Mirrors learning_curve._WARM_START_N_ATTRS.
_WARM_START_N_ATTRS = ("n_estimators", "max_iter")


def _truncate_fitted_stages(model, best_stage: int) -> None:
    """Cut the FITTED ensemble of ``model`` to its first ``best_stage`` stages.

    sklearn's gradient boosting ``predict`` walks ``estimators_`` and never consults ``n_estimators`` after the fit, and HistGradientBoosting walks ``_predictors``
    (one entry per iteration) and has no ``estimators_`` at all, so the fitted lists are what has to be sliced, not the hyperparameter; setting only the parameter left
    the snapshot predicting with every stage it had grown and early stopping had no effect.
    """
    fitted = getattr(model, "estimators_", None)
    if fitted is not None and len(fitted) > best_stage:
        model.estimators_ = fitted[:best_stage]
        if hasattr(model, "n_estimators_"):
            model.n_estimators_ = best_stage
    predictors = getattr(model, "_predictors", None)
    if predictors is not None and len(predictors) > best_stage:
        model._predictors = predictors[:best_stage]
    params = model.get_params()
    if "n_estimators" in params:
        model.set_params(n_estimators=best_stage)
    elif "max_iter" in params and predictors is not None:
        model.set_params(max_iter=best_stage)


class EarlyStoppingWrapper(BaseEstimator):
    """sklearn-compatible meta-estimator adding held-out-validation early stopping (see module docstring for the three backends).

    ``max_iter`` must be set: the constructor accepts ``None`` (the sklearn ``clone`` convention), and ``fit`` rejects it with a ValueError.
    """

    # __init__ params are set on self dynamically via store_params_in_object(); fit()-time state is
    # set the same way / directly on self without a preceding class-scope assignment. Declared here
    # so mypy can type-check the reads in _resolve_scoring() / partial_fit() that run before fit().
    _is_regressor: bool
    best_score_: float
    n_iterations_: int
    _monotonic_stopper: MonotonicDeclineStopper

    def __init__(
        self,
        base_model: object,
        start_iter: int = 1,
        max_iter: Optional[int] = None,
        # stopping conditions
        max_runtime_mins: Optional[float] = None,
        patience: int = 5,
        # Monotonic strict-decline overfitting stop, COMPLEMENTARY to ``patience``: stop once the val
        # score has STRICTLY worsened for this many CONSECUTIVE iterations since the global best (a
        # confident overfitting signal). A new best, a plateau, or a bounce-up resets the run. Training
        # stops when EITHER patience OR this streak fires. Default-on at 7 (per CLAUDE.md "enable
        # corrective mechanisms by default"; the bench_worsening_vs_monotonic_stop.py calibration was run at N=5,
        # which ties patience-level holdout accuracy while stopping ~3.6x earlier than the full budget).
        # Set to ``None`` to disable.
        monotonic_decline_patience: int = 7,
        tolerance: float = 0.0,
        # CV
        validation_fraction: float = 0.1,
        scoring: Callable = accuracy_ratio,
        warm_start_step: Optional[int] = None,
        random_state: Optional[int] = None,
    ):
        store_params_in_object(obj=self, params=get_parent_func_args(), postfix="")

    # ------------------------------------------------------------------ helpers

    def _resolve_scoring(self):
        """Pick the scorer: caller-supplied, else accuracy (classifier) / negative-RMSE (regressor).

        The improvement rule is greater-is-better (``score > best_score_``), so maximising ``-RMSE``
        minimises RMSE. RMSE is preferred over R^2 -- R^2's variance denominator is unstable on the small
        validation folds the wrapper holds out (a low-variance val slice inflates/explodes it). Only swapped
        in when the caller left the default scorer in place.
        """
        scoring = self.scoring
        if self._is_regressor and scoring is accuracy_ratio:
            scoring = lambda _yt, _yp: -float(fast_root_mean_squared_error(_yt, _yp))  # noqa: E731
        return scoring

    def _validate_params(self) -> None:
        """Refuse settings that would return an unfitted-looking result: a zero iteration budget, an expired deadline, a patience that stops at once, a validation fraction outside (0, 1)."""
        if self.max_iter is None:
            raise ValueError("EarlyStoppingWrapper requires max_iter to bound the iteration / growth schedule.")
        if int(self.max_iter) < 1:
            raise ValueError(f"EarlyStoppingWrapper: max_iter must be at least 1, got {self.max_iter}")
        if int(self.start_iter) < 1:
            raise ValueError(f"EarlyStoppingWrapper: start_iter must be at least 1, got {self.start_iter}")
        if int(self.patience) < 1:
            raise ValueError(f"EarlyStoppingWrapper: patience must be at least 1, got {self.patience}")
        if self.max_runtime_mins is not None and not float(self.max_runtime_mins) > 0.0:
            raise ValueError(f"EarlyStoppingWrapper: max_runtime_mins must be positive or None, got {self.max_runtime_mins}")
        if not 0.0 < float(self.validation_fraction) < 1.0:
            raise ValueError(f"EarlyStoppingWrapper: validation_fraction must be in (0, 1), got {self.validation_fraction}")

    def _split(self, X, y):
        """Shuffle + (for classifiers) stratify a ``validation_fraction`` holdout; guard against a zero-row split.

        Previously this held out the LAST rows with no shuffle/stratify/seed, which on data sorted by class
        (the common case) produced a degenerate single-class validation fold and a biased early-stopping signal.
        Mirrors ``base.SplitFitEstimator`` (shuffled, stratified, seeded train/val split) for a representative fold.
        """
        # int(len(X) * frac) could round down to 0 on small X (e.g. len=9, frac=0.1 -> int(0.9)=0); clamp to >=1.
        n_val_samples = max(1, int(len(X) * self.validation_fraction))
        if n_val_samples >= len(X):
            raise ValueError(
                f"early-stopping: validation_fraction={self.validation_fraction} with len(X)={len(X)} leaves "
                f"zero training rows (n_val_samples={n_val_samples}). Use a smaller validation_fraction or more samples."
            )
        from sklearn.model_selection import train_test_split

        # Stratify only when classification AND every class has >=2 rows AND the val fold can hold at least one
        # row per class (StratifiedShuffleSplit rejects test_size < n_classes and a stratify vector with a
        # singleton class). When the requested val size is too small to stratify, fall back to a plain shuffled
        # split rather than crashing -- a 1-row val on a 2-class target is a legitimate tiny-fraction request.
        stratify = None
        if not self._is_regressor:
            classes, counts = np.unique(np.asarray(y), return_counts=True)
            if counts.min() >= 2 and n_val_samples >= classes.size:
                stratify = y
        return train_test_split(
            X, y, test_size=n_val_samples, random_state=self.random_state, shuffle=True, stratify=stratify,
        )

    def _capability(self, model):
        """Return the early-stopping backend for ``model``: 'partial_fit' | 'staged' | ('warm_start', attr) | None.

        Probed on attributes, not class identity. ``partial_fit`` wins first (cheapest -- the estimator's own
        incremental loop). Else ``staged_predict``/``staged_predict_proba`` (one fit, whole score curve). Else a
        settable ``warm_start`` flag plus an incremental count attr (``n_estimators``/``max_iter``).
        """
        if hasattr(model, "partial_fit"):
            return "partial_fit"
        staged = "staged_predict_proba" if hasattr(model, "predict_proba") else "staged_predict"
        if hasattr(model, staged):
            return "staged"
        if hasattr(model, "set_params") and hasattr(model, "get_params"):
            try:
                params = model.get_params()
            except Exception as e:
                # A get_params() failure for a reason OTHER than "no warm_start protocol" (e.g. a buggy
                # get_params override on a custom estimator) would otherwise silently fall through to the
                # generic "cannot be early-stopped" TypeError below, misreporting a config bug as a missing backend.
                logger.warning("get_params() raised while probing %s for warm_start support: %s", type(model).__name__, e)
                params = {}
            if "warm_start" in params:
                for attr in _WARM_START_N_ATTRS:
                    if attr in params:
                        return ("warm_start", attr)
        return None

    def _deadline(self):
        """Wall-clock deadline from ``max_runtime_mins`` (None -> +inf). Checked at the top of each iteration."""
        if self.max_runtime_mins is None:
            return np.inf
        return time.monotonic() + self.max_runtime_mins * 60.0

    def _consider(self, score, model_provider):
        """Apply the greater-is-better improvement rule; snapshot a deep copy of the best model.

        ``model_provider`` is a zero-arg callable returning the model to snapshot -- deferred so we only
        deep-copy when the score actually improves. Returns True once EITHER patience is exhausted OR the
        monotonic strict-decline streak fires (whichever first). Patience only starts counting at/after
        ``start_iter`` (the warm-up grace window).
        """
        if score > self.best_score_ + self.tolerance:
            self.best_score_ = score
            # Snapshot AT the best iteration: a live reference would keep mutating in later iterations, so
            # best_model_ would hold the FINAL (often degraded) weights -- silently defeating ES.
            # ``None`` means the caller snapshots once itself after the loop (staged backend: every improving stage would copy the whole grown ensemble).
            if model_provider is not None:
                self.best_model_ = copy.deepcopy(model_provider())
            self.no_improvement_count_ = 0
        else:
            self.no_improvement_count_ += 1
        # Count every scored iteration so callers / tests can see the work the stop saved.
        self.n_iterations_ += 1
        # Monotonic strict-decline streak (greater-is-better -- the wrapper's scorer is always
        # greater-is-better: accuracy or negative-RMSE). Fires independently of patience; best_model_
        # already holds the global-best snapshot so a streak-stop keeps the right model.
        monotonic_stop = self._monotonic_stopper.update(score)
        return (self.no_improvement_count_ >= self.patience) or monotonic_stop

    # ------------------------------------------------------------------ backends

    def _fit_partial(self, X_train, y_train, X_val, y_val, y, scoring, deadline):
        """Drive ``partial_fit`` one mini-epoch at a time, scoring the val fold after each call and stopping via ``_consider``."""
        pf_kwargs = {} if self._is_regressor else {"classes": np.unique(y)}
        for i in range(1, self.max_iter + 1):
            if time.monotonic() > deadline:
                logger.info("Early stopping (max_runtime) at iteration %d", i)
                break
            self.estimator_.partial_fit(X_train, y_train, **pf_kwargs)
            score = scoring(y_val, self.estimator_.predict(X_val))
            if i >= self.start_iter and self._consider(score, lambda: self.estimator_):
                logger.info("Early stopping at iteration %d", i)
                break

    def _fit_staged(self, X_train, y_train, X_val, y_val, scoring, deadline=None):
        """One fit, then evaluate the val metric at every boosting stage; keep the best-scoring prefix.

        ``staged_predict*`` yields the prediction after each added stage from a SINGLE fit, so the whole
        score-vs-stage curve costs one fit. We snapshot the estimator truncated to the best stage by copying
        it and setting ``n_estimators`` to that stage (the fast variant of the warm-start dichotomy).

        ``max_runtime_mins`` bounds the STAGE-SCORING loop only. The initial full-budget fit above is a single
        opaque call into the base estimator and cannot be interrupted, so a 5000-stage budget can still overrun
        the cap inside that one fit; the deadline then stops the scoring sweep at the next stage boundary and
        keeps the best prefix found so far. The other two backends bound their growth as well as their scoring.
        """
        # Grow to the full budget first: staged_predict yields one prediction per existing stage, so the
        # estimator must be built with max_iter stages for the curve to span the whole search range.
        _params = self.estimator_.get_params()
        if "n_estimators" in _params:
            self.estimator_.set_params(n_estimators=self.max_iter)
        elif "max_iter" in _params:
            # HistGradientBoosting* grows ``max_iter`` iterations and has no ``n_estimators``
            self.estimator_.set_params(max_iter=self.max_iter)
        self.estimator_.fit(X_train, y_train)
        if not self._is_regressor and hasattr(self.estimator_, "staged_predict_proba"):
            classes = self.estimator_.classes_
            stages = (classes[np.argmax(p, axis=1)] for p in self.estimator_.staged_predict_proba(X_val))
        else:
            stages = self.estimator_.staged_predict(X_val)
        best_stage = 0
        self.best_model_ = None
        for stage, y_pred in enumerate(stages, start=1):
            score = scoring(y_val, y_pred)
            stop = stage >= self.start_iter and self._consider(score, None)
            if self.no_improvement_count_ == 0:
                best_stage = stage
            if stop:
                logger.info("Early stopping at stage %d", stage)
                break
            if deadline is not None and time.monotonic() >= deadline:
                logger.info("max_runtime_mins reached at stage %d; keeping the best prefix found so far.", stage)
                break
        # Truncate the snapshot to the winning stage so predict() uses exactly that prefix of estimators.
        #
        # The FITTED ensemble is what has to be cut, not the hyperparameter. sklearn's gradient-boosting
        # ``predict`` walks ``estimators_`` and never consults ``n_estimators`` after the fit, so the previous
        # ``set_params(n_estimators=best_stage)`` left the snapshot predicting with every stage it had grown --
        # early stopping had NO effect at all on this backend, while ``best_score_`` and ``n_iterations_`` went
        # on reporting a plausible stop. Slicing ``estimators_`` is what the staged curve was measuring.
        if best_stage <= 0:
            return
        # ONE deep copy of the grown ensemble, after the sweep (a copy per improving stage was O(stages^2)).
        self.best_model_ = copy.deepcopy(self.estimator_)
        _truncate_fitted_stages(self.best_model_, best_stage)

    def _fit_warm(self, X_train, y_train, X_val, y_val, scoring, n_attr, deadline):
        """Warm-start incremental: grow ``n_attr`` in batches, refit (reusing prior estimators), score, snapshot.

        ``warm_start=True`` makes each ``fit`` continue from the previous one (adds trees / runs more
        iterations) instead of starting over, so the loop costs ~one full fit of incremental work total.
        """
        self.estimator_.set_params(warm_start=True)
        step = self.warm_start_step
        if step is None:
            try:
                base_n = int(self.estimator_.get_params().get(n_attr) or 0)
            except Exception as e:
                log_throttle(logger, "early_stopping._fit_warm", logging.WARNING, "could not resolve base %s from estimator params: %s", n_attr, e)
                base_n = 0
            step = max(1, base_n // 10) if base_n else 10
        if int(step) < 1:
            # A step of 0 keeps n at 0 for ever, so the loop below would refit without end when no runtime limit is set (HNG4-2).
            raise ValueError(f"warm_start_step must be at least 1, got {step}")
        i = 0
        n = 0
        prev_n = 0
        while n < self.max_iter:
            if time.monotonic() > deadline:
                logger.info("Early stopping (max_runtime) at count %d", n)
                break
            i += 1
            n = min(self.max_iter, i * step)
            # ``max_iter`` is the iterations of ONE fit call on a warm-started learner, so each refit gets only the increment; ensemble
            # sizes (``n_estimators``) are totals and get the running count.
            self.estimator_.set_params(**{n_attr: (n - prev_n) if n_attr == "max_iter" else n})
            prev_n = n
            self.estimator_.fit(X_train, y_train)
            score = scoring(y_val, self.estimator_.predict(X_val))
            if i >= self.start_iter and self._consider(score, lambda: self.estimator_):
                logger.info("Early stopping at count %d", n)
                break

    # ------------------------------------------------------------------ public API

    def fit(self, X, y):
        """Clone ``base_model``, hold out a validation fold, pick an early-stopping backend, and fit ``best_model_``.

        Never mutates ``base_model`` itself (see the inline note below); on completion ``best_model_`` holds the
        best-scoring snapshot found and ``best_score_`` / ``n_iterations_`` record the outcome.
        """
        # sklearn contract: never mutate the caller-supplied ``base_model``. Under clone / GridSearchCV every
        # clone shares the SAME ``base_model`` object, so fitting it in place would train an already-fitted
        # estimator on a later fold (and leave the user's instance fitted). Operate on a fresh clone instead.
        if self.base_model is None:
            raise ValueError("EarlyStoppingWrapper: base_model is required; pass the estimator to wrap.")
        self.estimator_ = clone(self.base_model)
        _shape = getattr(X, "shape", None)
        if _shape is not None and len(_shape) >= 2:
            self.n_features_in_ = int(_shape[1])
        self.best_score_ = -np.inf
        self.best_model_ = None
        self.no_improvement_count_ = 0
        self.n_iterations_ = 0
        # Scorer is always greater-is-better here, so the monotonic detector runs in mode="max".
        self._monotonic_stopper = MonotonicDeclineStopper(self.monotonic_decline_patience, mode="max")

        # ``is_regressor`` on a base model that does not inherit ``BaseEstimator`` raises under recent
        # sklearn (no ``__sklearn_tags__`` in the MRO). The wrapper supports any duck-typed partial_fit /
        # warm_start object, so fall back to "not a regressor" (classifier scoring) when tags are absent.
        # Determined BEFORE the split so ``_split`` can stratify on classification targets.
        try:
            self._is_regressor = is_regressor(self.estimator_)
        except AttributeError:
            self._is_regressor = False
        # Validate / build the train/val split (shuffled + stratified, see ``_split``) so a degenerate
        # validation_fraction raises the clear "zero training rows" error rather than failing later.
        self._validate_params()
        X_train, X_val, y_train, y_val = self._split(X, y)
        scoring = self._resolve_scoring()
        deadline = self._deadline()

        cap = self._capability(self.estimator_)
        if cap == "partial_fit":
            self._fit_partial(X_train, y_train, X_val, y_val, y, scoring, deadline)
        elif cap == "staged":
            self._fit_staged(X_train, y_train, X_val, y_val, scoring, deadline)
        elif isinstance(cap, tuple) and cap[0] == "warm_start":
            self._fit_warm(X_train, y_train, X_val, y_val, scoring, cap[1], deadline)
        else:
            raise TypeError(
                f"{type(self.estimator_).__name__} cannot be early-stopped: it exposes neither partial_fit, nor "
                f"staged_predict, nor a warm_start flag with an incremental count attribute "
                f"({' / '.join(_WARM_START_N_ATTRS)})."
            )

        if self.best_model_ is None:
            # No iteration produced a finite score (e.g. max_iter exhausted before start_iter, or all-NaN scores).
            # Fall back to the last-fit model so predict() still works rather than raising on a None snapshot.
            self.best_model_ = copy.deepcopy(self.estimator_)
        return self

    @property
    def classes_(self):
        """Class labels of the fitted best model (raises AttributeError before ``fit`` or for a regressor, as sklearn estimators do)."""
        check_is_fitted(self, "best_model_")
        return self.best_model_.classes_

    def __sklearn_tags__(self):
        """Report the wrapped model's estimator type (classifier / regressor) so sklearn utilities treat the wrapper like it."""
        tags = super().__sklearn_tags__()
        try:
            from sklearn.utils import get_tags

            tags.estimator_type = get_tags(self.base_model).estimator_type
        except Exception as exc:
            logger.debug("EarlyStoppingWrapper: no estimator type from base_model (%s: %s)", type(exc).__name__, exc)
        return tags

    def predict(self, X):
        """Delegate to ``best_model_`` (the best-scoring snapshot found during ``fit``), not the final-iteration estimator."""
        check_is_fitted(self, "best_model_")
        return self.best_model_.predict(X)

    def predict_proba(self, X):
        """Delegate to ``best_model_`` (the best-scoring snapshot found during ``fit``), not the final-iteration estimator."""
        check_is_fitted(self, "best_model_")
        return self.best_model_.predict_proba(X)


# Demo / smoke test kept for reference. Guarded behind __main__ so it no longer
# trains a model + prints to stdout at import time.
if __name__ == "__main__":
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42)

    base_model = SGDClassifier(max_iter=1, tol=None)  # max_iter=1 so partial_fit drives iteration
    early_stopping_model = EarlyStoppingWrapper(base_model, patience=5, max_iter=100)

    early_stopping_model.fit(X_train, y_train)
    y_pred = early_stopping_model.predict(X_test)

    print(f"Accuracy: {accuracy_ratio(y_test, y_pred)}")  # noqa: T201 -- __main__ demo/smoke block, not library code
