"""Outer while-loop body of ``RFECV.fit`` carved out of ``_rfecv_fit.py``.

The outer while-loop in the original ``fit`` body owned ~13 mutable locals + 6 break conditions + the checkpoint persistence + the Optimizer.submit_evaluations calls + the RAM-aware GC hook. This sibling packages those mutables in ``OuterLoopState`` (a plain dataclass) and exposes ``run_outer_loop_iteration`` which executes ONE iteration and returns an ``IterationOutcome`` signaling whether the parent should continue, break, or raise.

Behavioural equivalence: every named local that crossed an iteration boundary in the original is now a dataclass field; every break path in the original is now a ``ShouldBreak`` outcome value the parent translates back to ``break``; the consecutive-NaN raise is preserved verbatim. The four shared mutable containers (``scores`` per iter is fresh; ``evaluated_scores_mean`` / ``evaluated_scores_std`` / ``feature_importances`` / ``fitted_estimators`` / ``selected_features_per_nfeatures`` / ``dummy_scores`` survive across iterations and are owned by the state).
"""
from __future__ import annotations

from mlframe.utils.budgets import active_budget

import functools
import logging
import textwrap
from dataclasses import dataclass, field
from enum import Enum
from os.path import exists
from timeit import default_timer as timer
from typing import Any, Callable, Optional

import numpy as np

from .._enums import OptimumSearch, VotesAggregation
from .._helpers import get_next_features_subset, store_averaged_cv_scores
from ._fold_scores import FoldOrderedScores
from ._fit_fold import _eval_fold_body
from ._futility_stop import check_futility_stop, record_evaluation
from ._knobs import effective_knob
from ._outer_loop_bookkeeping import runtime_budget_exhausted, update_best_and_noimprove

logger = logging.getLogger("mlframe.feature_selection.wrappers.rfecv")


class IterationOutcome(Enum):
    """Outcome of a single outer-loop iteration.

    Mirrors the original branching: an early ``break`` inside the iter body becomes a ``ShouldBreak`` return; a normal end-of-iter becomes ``ShouldContinue``. The 5-consecutive-NaN raise is still a raise (RuntimeError surfaces to the caller exactly as before).
    """

    CONTINUE = "continue"
    BREAK = "break"


@dataclass
class OuterLoopState:
    """Outer-while-loop mutable state for ``RFECV.fit``.

    Every name in this dataclass crossed an iteration boundary in the pre-carve body. Fresh-per-iter locals (``current_features``, ``splitter``, ``_fold_args``, ``scores``) are NOT stored here; they live as iteration-local variables inside ``run_outer_loop_iteration``.

    The mutable containers (``evaluated_scores_mean``, ``evaluated_scores_std``, ``feature_importances``, ``fitted_estimators``, ``selected_features_per_nfeatures``, ``dummy_scores``) are owned by the state object; ``_finalize_fit_results`` reads them directly from the state at end-of-fit, so the parent passes ``state.evaluated_scores_mean`` etc forward into finalize unchanged.
    """

    nsteps: int = 0
    prev_score: float = -np.inf
    prev_nfeatures: int = 0
    n_noimproving_iters: int = 0
    best_nfeatures: int = 0
    best_iter: int = 0
    # -inf is the only safe initial value for an argmax-style accumulator: any finite floor (e.g. -1e6) is breached routinely by negative-MSE scorers on noisy regression, leaving ``final_score > best_score`` False forever and tripping max_noimproving_iters prematurely.
    best_score: float = -np.inf
    nofeatures_score: float = float("nan")
    ran_out_of_time: bool = False
    # Wall seconds of every completed outer iteration; their mean predicts whether one more iteration still fits in max_runtime_mins.
    iter_durations: list = field(default_factory=list)
    # Human-readable reason the outer loop ended, surfaced in the end-of-fit summary log.
    stop_reason: Optional[str] = None

    evaluated_scores_mean: dict = field(default_factory=dict)
    evaluated_scores_std: dict = field(default_factory=dict)
    feature_importances: dict = field(default_factory=dict)
    fitted_estimators: dict = field(default_factory=dict)
    selected_features_per_nfeatures: dict = field(default_factory=dict)
    dummy_scores: list = field(default_factory=list)
    # sklearn-parity: per-fold scores keyed by N, for cv_results_["splitK_test_score"] schema.
    per_fold_scores: dict = field(default_factory=dict)  # dict[N -> list[float] of length n_splits]
    # Every evaluated subset as (N, per-fold scores), in iteration order; feeds the futility stop and is published as ``eval_trace_``.
    eval_trace: list = field(default_factory=list)
    # The latest futility verdict (None until the stop has been evaluated); published as ``futility_verdict_``.
    futility_verdict: Any = None
    # convergence_tol sliding window of recent final_scores (see run_outer_loop_iteration).
    _recent_finals: list = field(default_factory=list)

    Optimizer: Any = None

    ram_baseline_mb: float = 0.0
    ram_df_size_mb: float = 0.0


def _stop_without_progress(self, state, max_noimproving_iters, n_total, max_refits, max_runtime_mins, elapsed_s, verbose) -> bool:
    """Stop on too many iterations without a new best, else on the futility verdict; records ``state.stop_reason`` and returns True when it stops."""
    if max_noimproving_iters and state.n_noimproving_iters >= max_noimproving_iters:
        if verbose:
            logger.info("Max # of noimproved iters reached: %s", state.n_noimproving_iters)
        state.stop_reason = f"max_noimproving_iters={max_noimproving_iters} reached"
        return True
    return check_futility_stop(self, state, n_total, max_refits, max_runtime_mins, elapsed_s, verbose)


def _iteration_description(state: OuterLoopState, prefix: str, n_current: int, ndigits: int) -> str:
    """Progress-bar caption for the iteration about to run: the subset size plus the previous and best scores once any exist."""
    desc = f"{prefix} trying {n_current:_}F"
    if state.nsteps > 0:
        desc += f", had {state.prev_nfeatures:_}F with score {state.prev_score:.{ndigits}f}, best was {state.best_nfeatures:_}F with score {state.best_score:.{ndigits}f} @iter={state.best_iter:_} "
    return desc


def run_outer_loop_iteration(
    self,
    state: OuterLoopState,
    *,
    X: Any,
    y: Any,
    X_estimator: Any,
    col_pos: Any,
    groups: Any,
    cv: Any,
    val_cv: Any,
    original_features: list[Any],
    must_include_resolved: Any,
    estimators_list: list[Any],
    estimator: Any,
    estimator_type: Any,
    scoring: Any,
    importance_getter: Any,
    cat_features: Any,
    fit_params: dict[str, Any] | None,
    keep_estimators: bool,
    early_stopping_rounds: int | None,
    frac: float,
    n_jobs_effective: int,
    _is_multithreaded: bool,
    use_all_fi_runs: bool,
    use_last_fi_run_only: bool,
    use_one_freshest_fi_run: bool,
    use_fi_ranking: bool,
    top_predictors_search_method: Any,
    votes_aggregation_method: VotesAggregation,
    max_runtime_mins: float | None,
    max_refits: Any,
    best_desired_score: float | None,
    max_noimproving_iters: int,
    verbose: int,
    ndigits: int,
    progressbar_prefix: str,
    iters_pbar: Any,
    start_time: float,
    signature: Any,
    maybe_clean_ram_and_gpu: Callable[..., float],
    pin_threads_to_one: Callable[..., Any],
) -> IterationOutcome:
    """Run ONE iteration of the outer while-loop and return the outcome.

    Mutates ``state`` in place. Returns ``IterationOutcome.BREAK`` when any break condition fires (no more features, stop_file, dummy-beats-first-explored, max_runtime_mins, max_refits, best_desired_score, max_noimproving_iters, convergence_tol, special_feature_indices already covered) and records why in ``state.stop_reason``; returns ``IterationOutcome.CONTINUE`` otherwise. Raises RuntimeError on 5-consecutive-NaN (verbatim pre-carve behaviour).

    ``max_runtime_mins`` is enforced between iterations, never inside one (a half-evaluated subset has no usable CV score): the loop stops once the
    elapsed fit time exceeds the budget, and also refuses to START an iteration when the mean duration of the completed ones predicts it would end past
    the budget. The overshoot is therefore bounded by how much one iteration can exceed the running mean, rather than by a whole iteration.
    """
    _iter_t0 = timer()

    # RAM-aware GC: ``maybe_clean_ram_and_gpu`` checks RSS-vs-baseline and free-vs-frame BEFORE invoking gc.collect, so the ~290ms cost is paid only when something actually accumulated. The old unconditional ``clean_ram()`` every-5-iters trigger fired even on small problems where no garbage existed, dominating wall.
    state.ram_baseline_mb = maybe_clean_ram_and_gpu(
        state.ram_baseline_mb, state.ram_df_size_mb, verbose=False, reason=f"RFECV iter {state.nsteps}",
    )

    current_features = _select_candidate_features(self, votes_aggregation_method, state, estimators_list, original_features, use_all_fi_runs, use_last_fi_run_only, use_one_freshest_fi_run, use_fi_ranking, top_predictors_search_method)

    if current_features is None or len(current_features) == 0:
        state.stop_reason = "the search proposed no further candidate subset"
        return IterationOutcome.BREAK
    if self.stop_file and exists(self.stop_file):
        logger.warning("Stop file %s detected, quitting.", self.stop_file)
        state.stop_reason = f"stop file {self.stop_file!r} detected"
        return IterationOutcome.BREAK

    iters_pbar.set_description(_iteration_description(state, progressbar_prefix, len(current_features), ndigits), refresh=True)

    # Defer the selected_features_per_nfeatures write until after we know whether this exploration's score beats the existing best at the same N. An unconditional write silently downgrades a winning subset whenever MBH revisits the same N with a worse one.

    scores: list = FoldOrderedScores()

    _fold_args = _materialize_fold_args(self, cv, X, y, groups)

    # F9: snapshot FI keys BEFORE the fold loop so we
    # can roll the just-added runs back if store_averaged_cv_scores rejects
    # the new subset at this N as worse than the previously-stored one.
    # Without rollback, the loser-subset's FI runs remain in
    # ``state.feature_importances`` forever and contaminate voting - a
    # contemporary RFECV vote sums a mix of winning-subset and
    # losing-subset importances at the same N, biasing the next subset pick.
    # Opt-out via self.keep_loser_subset_fi (default False = new behaviour).
    _fi_keys_before = set(state.feature_importances.keys())
    # 32-F6: a revisit of the same N overwrites the SAME "{N}_{fold}[_e{i}]" keys, so also snapshot their previous values for restore on rejection.
    _fi_prefix = f"{len(current_features)}_"
    _fi_values_before = {k: v for k, v in state.feature_importances.items() if isinstance(k, str) and k.startswith(_fi_prefix)}

    # ``current_features`` and ``scores`` are bound here to the current outer-iter values; the evaluator is created fresh each outer iter and consumed within that iter (sequentially or via joblib.Parallel).
    # Evaluates a single CV fold at this outer iteration, forwarding the current subset/state to ``_eval_fold_body``.
    _eval_fold = functools.partial(
        _eval_fold_body,
        self=self, current_features=current_features, frac=frac, must_include_resolved=must_include_resolved, X=X, y=y,
        X_estimator=X_estimator, col_pos=col_pos, val_cv=val_cv, estimator_type=estimator_type, groups=groups, verbose=verbose,
        cat_features=cat_features, early_stopping_rounds=early_stopping_rounds, fit_params=fit_params, estimators_list=estimators_list,
        estimator=estimator, scoring=scoring, importance_getter=importance_getter, keep_estimators=keep_estimators,
        evaluated_scores_mean=state.evaluated_scores_mean, scores=scores, feature_importances=state.feature_importances,
        fitted_estimators=state.fitted_estimators, dummy_scores=state.dummy_scores,
    )

    # Dispatch _eval_fold sequentially or in parallel. n_jobs>1 uses prefer="threads" so we don't pickle X/y across workers (datasets stay in shared memory) and the closure can keep mutating outer state under the GIL. When n_jobs>1 AND the estimator is multi-threaded AND force_parallel=True, pin inner threads to 1.
    _fold_runner: Callable = _eval_fold
    if n_jobs_effective > 1 and _is_multithreaded and self.force_parallel:
        _pin_estimator_threads_once(estimator, pin_threads_to_one)

    _run_folds_parallel(n_jobs_effective, _fold_args, _fold_runner, verbose)

    _store_dummy_baseline_scores(self, state, verbose, ndigits, top_predictors_search_method)

    scores_mean, scores_std, final_score, was_stored = store_averaged_cv_scores(
        pos=len(current_features),
        scores=scores,
        evaluated_scores_mean=state.evaluated_scores_mean,
        evaluated_scores_std=state.evaluated_scores_std,
        self=self,
    )
    # Only commit selected_features when this run actually won at its N.
    _commit_winning_subset(self, was_stored, current_features, state, scores, _fi_keys_before, _fi_values_before)

    _align_mbh_optimizer_target(self, top_predictors_search_method, scores_mean, final_score, state, current_features, verbose, ndigits, scores_std)

    record_evaluation(state, len(current_features), scores)
    state.prev_nfeatures, state.prev_score = len(current_features), final_score
    iters_pbar.update(1)

    state.nsteps += 1

    update_best_and_noimprove(self, state, final_score, len(current_features), was_stored)

    # Persist outer-loop state so a crash mid-run is recoverable. fitted_estimators is intentionally NOT pickled (CB / RF ensembles dominate file size); they are re-fit on resume when needed. Save errors are logged but do not abort the fit.
    _save_outer_loop_checkpoint(self, signature, state, verbose)

    if _outer_loop_should_stop(
        self, state, final_score, len(current_features), _iter_t0, start_time, max_runtime_mins, max_refits, best_desired_score,
        max_noimproving_iters, len(original_features), verbose, ndigits,
    ):
        return IterationOutcome.BREAK

    # Abort early if every iter so far produced a NaN final_score. The most common cause is a custom scorer returning NaN on every fold (e.g. ROC AUC on single-class CV folds). Without this, the noimproving counter would consume max_noimproving_iters worth of useless CV fits. Detect 5 consecutive NaN iters and bail.
    _abort_on_consecutive_nan_scores(self, final_score)

    if self.special_feature_indices is not None:
        if verbose:
            logger.info("Quitting as special_feature_indices were checked.")
        state.stop_reason = "special_feature_indices evaluated"
        return IterationOutcome.BREAK

    return IterationOutcome.CONTINUE


def _outer_loop_should_stop(
    self: Any,
    state: OuterLoopState,
    final_score: float,
    n_current: int,
    iter_t0: float,
    start_time: float,
    max_runtime_mins: float | None,
    max_refits: Any,
    best_desired_score: float | None,
    max_noimproving_iters: int,
    n_original: int,
    verbose: int,
    ndigits: int,
) -> bool:
    """Evaluate the post-iteration stop conditions in order; True (with ``state.stop_reason`` set) when the outer loop must break."""
    if len(state.evaluated_scores_mean) == 2:
        # If the first explored subset (whatever MBH seeded; default seed = 2 features) is already worse than the dummy at 0 features, there's no point continuing.
        if final_score < state.nofeatures_score:
            logger.info(
                "Stopping RFECV early: dummy baseline at 0 features (%s) already beats the first "
                "explored subset of %d features (%s). The model can't learn anything from this data.",
                f"{state.nofeatures_score:.{ndigits}f}",
                n_current,
                f"{final_score:.{ndigits}f}",
            )
            state.stop_reason = "the dummy baseline at 0 features beat the first explored subset"
            return True

    if runtime_budget_exhausted(state, max_runtime_mins, start_time, iter_t0, timer(), verbose):
        return True

    if active_budget(max_refits) is not None and state.nsteps >= max_refits:
        if verbose:
            logger.info("max_refits=%s reached.", f"{max_refits:_}")
        state.stop_reason = f"max_refits={max_refits:_} reached"
        return True

    if best_desired_score is not None and final_score > best_desired_score:
        if verbose:
            logger.info("best_desired_score %s reached.", f"{best_desired_score:_.{ndigits}f}")
        state.stop_reason = f"best_desired_score={best_desired_score} reached"
        return True

    if _stop_without_progress(self, state, max_noimproving_iters, n_original, max_refits, max_runtime_mins, timer() - start_time, verbose):
        return True

    # S7: tolerance-based convergence. ``n_noimproving_iters``
    # resets on ANY new-best even when the improvement is CV noise (e.g. 1e-6
    # bump). On noisy scoring the counter rarely hits max_noimproving_iters
    # and budget is spent grinding the plateau. tol+tol_window break-condition:
    # "stop when max(last K scores) - min(last K) < tol * |best_score|".
    # Default tol=None disables the check (legacy behaviour).
    _tol = effective_knob(self, "convergence_tol")
    if _tol is not None and _tol > 0 and not np.isnan(final_score):
        _tol_window = max(2, int(getattr(self, "convergence_tol_window", 10)))
        state._recent_finals.append(final_score)
        if len(state._recent_finals) > _tol_window:
            state._recent_finals = state._recent_finals[-_tol_window:]
        if len(state._recent_finals) >= _tol_window:
            _spread = max(state._recent_finals) - min(state._recent_finals)
            _scale = max(abs(state.best_score), 1e-12) if state.best_score != -np.inf else 1.0
            if _spread < float(_tol) * _scale:
                if verbose:
                    logger.info(
                        "convergence_tol reached: spread %.6f < tol*|best| (%.6g * %.6f); stopping.",
                        _spread, _tol, _scale,
                    )
                state.stop_reason = f"convergence_tol={_tol} reached"
                return True
    return False


def _materialize_fold_args(self: Any, cv: Any, X: Any, y: Any, groups: Any) -> list:
    """Pre-materialise ``(nfold, train_idx, test_idx, fold_seed)`` tuples for every CV split of this iteration."""
    # Each split must be different: even with a fixed random_state, the per-iter CV random_state is derived deterministically.
    splitter = cv.split(X=X, y=y, groups=groups)

    # Pre-materialise fold args so we can dispatch sequentially or in parallel from the same code path. Each fold gets its own pre-derived RNG seed rather than sharing self._rng, which would race in a parallel context.
    _fold_args: list = []
    for _nfold, (_tr_idx, _te_idx) in enumerate(splitter):
        _fold_seed = int(self._rng.integers(0, 2**31 - 1))
        _fold_args.append((_nfold, _tr_idx, _te_idx, _fold_seed))

    return _fold_args


def _pin_estimator_threads_once(estimator: Any, pin_threads_to_one: Callable[..., Any]) -> None:
    """Pin the shared outer estimator to one inner thread before the folds are dispatched."""
    # Pin ONCE, before dispatch -- not from inside the per-fold closure. joblib's threaded folds would
    # otherwise all call pin_threads_to_one(estimator) concurrently on the single shared outer estimator;
    # today every thread writes the identical value so it happens to be harmless, but that's an unguarded
    # concurrent-mutation pattern with no lock, fragile to any future change that makes the pinned value
    # fold-dependent. The closure clones the estimator inside its body so we can't reach in; clone()
    # preserves params so each fold's clone inherits thread_count=1 / n_jobs=1 from this single pin.
    pin_threads_to_one(estimator)


def _commit_winning_subset(self, was_stored, current_features, state, scores, _fi_keys_before, _fi_values_before=None):
    """Commit the selected features when this run won at its feature count."""
    if was_stored:
        state.selected_features_per_nfeatures[len(current_features)] = current_features
        # Per-fold scores for cv_results_["splitK_test_score"] schema.
        state.per_fold_scores[len(current_features)] = list(scores)
    else:
        # F9 rollback: this iter's FI got added to state.feature_importances inside
        # _eval_fold_body; if the subset lost the gate it must not poison voting.
        if not getattr(self, "keep_loser_subset_fi", False):
            _new_fi_keys = set(state.feature_importances.keys()) - _fi_keys_before
            for _k in _new_fi_keys:
                state.feature_importances.pop(_k, None)
            # Restore the winner's FI for keys the loser overwrote (same-N revisit).
            for _k, _v in (_fi_values_before or {}).items():
                state.feature_importances[_k] = _v


def _abort_on_consecutive_nan_scores(self, final_score):
    """Abort the search after consecutive NaN final scores."""
    if np.isnan(final_score):
        if not hasattr(self, "_consecutive_nan_iters"):
            self._consecutive_nan_iters = 0
        self._consecutive_nan_iters += 1
        if self._consecutive_nan_iters >= 5:
            raise RuntimeError(
                "RFECV: scoring returned NaN on 5 consecutive iters. "
                "Likely cause: custom scorer NaN-ing on degenerate folds, "
                "or single-class fold with a binary-only metric. Switch "
                "to a NaN-safe scorer or pass cv=StratifiedKFold(...)."
            )
    else:
        self._consecutive_nan_iters = 0


def _select_candidate_features(self, votes_aggregation_method, state, estimators_list, original_features, use_all_fi_runs, use_last_fi_run_only, use_one_freshest_fi_run, use_fi_ranking, top_predictors_search_method):
    """Select the feature set evaluated in this iteration."""
    if self.special_feature_indices is not None and len(self.special_feature_indices) > 0:
        current_features = self.special_feature_indices
    else:
        # F6: coerce votes_aggregation to Borda when multi-estimator + AM/GM and not allow_unsafe.
        _vam = votes_aggregation_method
        # fi_run_order is consumed by get_next_features_subset only under fi_decay_rate>0 (age-weighted voting); materialising list(...keys()) every outer iter on the growing feature_importances dict is O(steps^2) over the run, so skip it when decay is off.
        _fi_decay_rate = float(effective_knob(self, "fi_decay_rate", 0.0))
        _fi_run_order = list(state.feature_importances.keys()) if _fi_decay_rate > 0.0 else None
        if estimators_list and len(estimators_list) > 1 and not getattr(self, "allow_unsafe_aggregation", False):
            if _vam in (VotesAggregation.AM, VotesAggregation.GM):
                _vam = VotesAggregation.Borda
        current_features = get_next_features_subset(
            nsteps=state.nsteps,
            original_features=original_features,
            feature_importances=state.feature_importances,
            evaluated_scores_mean=state.evaluated_scores_mean,
            evaluated_scores_std=state.evaluated_scores_std,
            use_all_fi_runs=use_all_fi_runs,
            use_last_fi_run_only=use_last_fi_run_only,
            use_one_freshest_fi_run=use_one_freshest_fi_run,
            use_fi_ranking=use_fi_ranking,
            top_predictors_search_method=top_predictors_search_method,
            votes_aggregation_method=_vam,
            Optimizer=state.Optimizer,
            fi_missing_policy=getattr(self, "fi_missing_policy", "worst"),
            dichotomic_epsilon=float(getattr(self, "dichotomic_epsilon", 0.0)),
            dichotomic_step=str(getattr(self, "dichotomic_step", "midpoint")),
            rng=getattr(self, "_rng", None),
            fi_decay_rate=_fi_decay_rate,
            fi_run_order=_fi_run_order,
            importance_agg=getattr(self, "importance_agg", "legacy"),
            fi_family=getattr(self, "_fi_family", None),
            signed_importances=getattr(self, "_signed_importances", None),
            importance_agg_k_cv=float(getattr(self, "importance_agg_k_cv", 1.0)),
            elimination_rule=getattr(self, "elimination_rule", "importance"),
        )
    return current_features


def _run_folds_parallel(n_jobs_effective, _fold_args, _fold_runner, verbose):
    """Run the folds in parallel threads when more than one job is effective."""
    if n_jobs_effective > 1 and len(_fold_args) > 1:
        from joblib import Parallel, delayed
        # prefer="threads": sklearn / CB / LGB / XGB all release GIL during fit, so threads give true parallelism without the serialisation cost of multiprocessing. require="sharedmem" HARDENS the design - under loky the closure-state mutations would happen in worker process copies and the main-process state silently stays empty -> ``final_score = nan`` with no exception; require= makes joblib RAISE if it can't satisfy threading, surfacing the misconfiguration loud.
        Parallel(n_jobs=n_jobs_effective, prefer="threads", require="sharedmem")(delayed(_fold_runner)(*a) for a in _fold_args)
    else:
        if verbose:
            from pyutilz.system import tqdmu
            _iter = tqdmu(_fold_args, desc="CV folds", leave=False, total=len(_fold_args))
        else:
            _iter = _fold_args
        for a in _iter:
            _fold_runner(*a)


def _store_dummy_baseline_scores(self, state, verbose, ndigits, top_predictors_search_method):
    """Store the dummy baseline scores at position zero when absent."""
    if 0 not in state.evaluated_scores_mean:
        scores_mean, scores_std, final_score, _ = store_averaged_cv_scores(
            pos=0, scores=state.dummy_scores, evaluated_scores_mean=state.evaluated_scores_mean, evaluated_scores_std=state.evaluated_scores_std, self=self,
        )
        state.nofeatures_score = final_score
        if verbose:
            logger.info(
                "Baseline with 0 features, score=%s +/- %s ~ %s",
                f"{scores_mean:.{ndigits}f}", f"{scores_std:.{ndigits}f}", f"{final_score:.{ndigits}f}",
            )
        # The N=0 dummy is submitted to the MBH surrogate by default (``submit_dummy_to_optimizer=True``). On imbalanced accuracy/F1 the
        # prior-strategy DummyClassifier scores close to the model and anchors the surrogate's score-vs-N curve at the steep (0, dummy)
        # point, steering the optimizer toward small N. Set ``submit_dummy_to_optimizer=False`` to keep the dummy in cv_results_ for
        # reporting only, without influencing acquisition.
        if top_predictors_search_method == OptimumSearch.ModelBasedHeuristic and effective_knob(self, "submit_dummy_to_optimizer", False):
            state.Optimizer.submit_evaluations(candidates=[0], evaluations=[final_score], durations=[None])


def _align_mbh_optimizer_target(self, top_predictors_search_method, scores_mean, final_score, state, current_features, verbose, ndigits, scores_std):
    """Align the model-based-heuristic optimizer target with the one-SE rule."""
    if top_predictors_search_method == OptimumSearch.ModelBasedHeuristic:
        # S8: align optimizer target with the 1-SE
        # rule semantics in select_optimal_nfeatures_, which threshold on
        # RAW cv_mean_perf. The optimizer used to maximise
        # final_score = mean*w_mean - std*w_std - feature_cost*N
        # (a UCB-of-noise scalar). Post-processing then picked 1-SE on
        # the raw mean -> two criteria that can disagree, especially when
        # the user keeps default std_perf_weight=0.1 and feature_cost=0.0
        # but switches the rule.
        # Default: optimizer maximises ``scores_mean`` (consistent with
        # both 'argmax' (after multiplying by mean_perf_weight=1 default)
        # and 'one_se_*' (raw mean threshold)). Opt-out via
        # ``optimizer_target='final_score'`` (legacy).
        _target_name = getattr(self, "optimizer_target", "mean")
        if _target_name == "mean":
            _target_value = scores_mean
        elif _target_name == "final_score":
            _target_value = final_score
        else:
            raise ValueError(f"optimizer_target must be 'mean' or 'final_score'; got {_target_name!r}")
        state.Optimizer.submit_evaluations(candidates=[len(current_features)], evaluations=[_target_value], durations=[None])

        if verbose:
            logger.info(
                "Tried %s features (%s), score=%s +/- %s ~ %s",
                f"{len(current_features):_}",
                textwrap.shorten(', '.join(map(str, current_features[:40])), 150),
                f"{scores_mean:.{ndigits}f}", f"{scores_std:.{ndigits}f}", f"{final_score:.{ndigits}f}",
            )


def _save_outer_loop_checkpoint(self, signature, state, verbose):
    """Persist the outer-loop state to the checkpoint file when a checkpoint path is configured."""
    if self.checkpoint_path is not None:
        try:
            self._save_checkpoint({
                "version": self._CHECKPOINT_VERSION,
                "signature": signature,
                "nsteps": state.nsteps,
                "evaluated_scores_mean": dict(state.evaluated_scores_mean),
                "evaluated_scores_std": dict(state.evaluated_scores_std),
                "feature_importances": dict(state.feature_importances),
                "selected_features_per_nfeatures": dict(state.selected_features_per_nfeatures),
                "prev_score": state.prev_score,
                "prev_nfeatures": state.prev_nfeatures,
                "n_noimproving_iters": state.n_noimproving_iters,
                "best_nfeatures": state.best_nfeatures,
                "best_iter": state.best_iter,
                "best_score": state.best_score,
                "dummy_scores": list(state.dummy_scores),
                "optimizer": state.Optimizer,
                # The no-features baseline, the per-split scores and the signed coefficients are part of the outer state too: without them a
                # resumed run compares against NaN, loses its per-split columns and mixes two importance scales (audit 15-F3/F4/F5).
                "nofeatures_score": state.nofeatures_score,
                "per_fold_scores": {int(k): list(v) for k, v in state.per_fold_scores.items()},
                "signed_importances": getattr(self, "_signed_importances", None),
            })
        except Exception as _ckpt_exc:
            if verbose:
                logger.warning(
                    "RFECV: checkpoint save at nsteps=%d failed: %s",
                    state.nsteps, _ckpt_exc,
                )
            else:
                logger.debug(
                    "RFECV: checkpoint save at nsteps=%d failed: %s",
                    state.nsteps, _ckpt_exc,
                )
