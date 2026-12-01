"""Rule-based hyperparameter-candidate filtering DSL, sampling helpers, and ``ParamsOptimizer``
(the base ML-guided trial suggestion class). Carved out of ``tuning.py`` (monolith split, CLAUDE.md
"sibling re-export" convention) to keep that module under the 1000 LOC budget -- re-exported from
``tuning.py`` unchanged.

Imports only from ``._tuning_types`` (never from ``.tuning`` or ``.tuning_catboost``), so both
``tuning.py`` and ``tuning_catboost.py`` can depend on this module without an import cycle: this
module needs ``ParamsOptimizer`` to exist alongside the rule functions it calls, and
``CatboostParamsOptimizer`` needs ``ParamsOptimizer`` as a base class, so a ``tuning_rules -> tuning``
or ``tuning_rules -> tuning_catboost`` back-edge would cycle either sibling straight back here.
"""

from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)

from typing import Optional, Union, Any
from scipy.stats import randint

from scipy.stats._distn_infrastructure import rv_continuous_frozen, rv_discrete_frozen
from sklearn.model_selection import ParameterSampler, train_test_split, cross_validate, KFold

import random as _stdlib_random
import pandas as pd, numpy as np
from mlframe._optional_imports import import_optional
from sklearn.metrics import check_scoring

from ._tuning_types import HashableDict

__all__ = [
    "trained_models",
    "check_condition",
    "value_by_key",
    "check_rules",
    "double_check_dist_params",
    "generate_valid_candidates",
    "preprocess_df",
    "prepare_trials_dataset",
    "normalize_probs",
    "objective_to_sampling_weights",
    "favorize_unexplored",
    "get_model",
    "justify_estimator",
    "create_ctr_params",
    "ParamsOptimizer",
]

trained_models: dict = {}
_TRAINED_MODELS_LOCK = threading.RLock()


def check_condition(condition: Any, params: dict) -> bool:
    """Evaluate a single rule condition against a candidate ``params`` dict.

    If ``condition`` is a (Hashable)dict, it maps field names to expected values (or lists of expected values);
    the condition holds (returns True) as soon as ANY field/expected-value pair matches ``params`` (OR semantics
    across fields, and OR semantics across a list of expected values for one field). If ``condition`` is not a
    dict, it is treated as a plain boolean (e.g. a precomputed flag like ``GPU_ENABLED``).
    """
    if isinstance(condition, (dict, HashableDict)):
        # Holds when ANY listed condition matches (OR across fields and values, the first match returns True) (25-F62).
        for cond_field, cond_value in condition.items():
            if isinstance(cond_value, list):
                for sub_value in cond_value:
                    if value_by_key(dct=params, key=cond_field, expected_value=sub_value):
                        return True
            else:
                if value_by_key(dct=params, key=cond_field, expected_value=cond_value):
                    return True
        return False
    else:
        return bool(condition)


def value_by_key(dct: dict, key: Any, expected_value: Any) -> bool:
    """Return True if ``dct[key]`` equals ``expected_value`` (False if ``key`` is missing)."""
    return bool(dct.get(key) == expected_value)


def _skip_if_values_or_vetoes(skip_if_values_or, params):
    """True when a veto in ``skip_if_values_or`` rejects the candidate: a gate holds and a field condition also holds."""
    for conditions, fields in skip_if_values_or.items():
        skip = False
        skip = _check_rules_condition_conditions(conditions, params, skip)
        if not skip:
            for field_cond in fields:
                if check_condition(field_cond, params):
                    return True
                else:
                    pass
    return False


def _allow_if_values_or_vetoes(allow_if_values_or, params):
    """True when a gated ``allow_if_values_or`` rule rejects the candidate: its gate holds and no field condition does."""
    for conditions, fields in allow_if_values_or.items():
        skip = False
        for condition in conditions:
            if not check_condition(condition, params):
                skip = True
                break
        if not skip:
            # `skip is False` already means every gate condition in `conditions` held (or `conditions`
            # was empty) -- no need to re-check any single condition here. A prior version re-checked
            # the loop's leftover `condition` variable, which was dead code (re-testing an already-true
            # condition) when `conditions` was non-empty, and raised NameError when `conditions` was an
            # empty tuple (a legal DSL input meaning "no gate, always evaluate the field conditions").
            any_triggered = False
            for field_cond in fields:
                if check_condition(field_cond, params):
                    any_triggered = True
                    break
            if not any_triggered:
                return True
    return False


def _allow_if_values_and_vetoes(allow_if_values_and, params):
    """True when a gated ``allow_if_values_and`` rule rejects the candidate: its gate holds and some field condition does not."""
    for conditions, fields in allow_if_values_and.items():
        skip = False
        for condition in conditions:
            if not check_condition(condition, params):
                skip = True
                break
        if not skip:
            for field_cond in fields:
                if not check_condition(field_cond, params):
                    return True
            # (HashableDict({"posterior_sampling": True}),): [
            # {"model_shrink_mode": "Constant"},  # Posterior Sampling requires Сonstant Model Shrink Mode
            # {"langevin": True},  # Posterior Sampling requires Langevin boosting],
    return False

def check_rules(
    params: dict,
    drop_if_rules: Any = None,
    drop_if_not_rules: Any = None,
    skip_if_values_or: Any = None,
    allow_if_values_or: Any = None,
    allow_if_values_and: Any = None,
) -> bool:
    """Apply the constraint-filtering rule DSL to a single candidate ``params`` dict, mutating it and/or vetoing it.

    Encodes the real inter-parameter compatibility constraints of an estimator (e.g. CatBoost) that
    ``ParameterSampler`` cannot express on its own:

    - ``drop_if_rules``: for each rule, if ANY of its ``conditions`` holds (per ``check_condition``), delete
      each of the rule's ``fields`` from ``params`` (in place). Used when a field is simply irrelevant/invalid
      under some other setting.
    - ``drop_if_not_rules``: same, but deletes the fields when the condition does NOT hold (the field is only
      meaningful in the presence of some other setting).
    - ``skip_if_values_or``: maps a tuple of gating ``conditions`` (all must hold, AND) to a list of ``fields``
      conditions; if the gate holds and ANY field condition also holds (OR), the whole candidate is rejected
      (returns False) - encodes "value X is forbidden when gate Y is active".
    - ``allow_if_values_or``: same gating (AND), but the candidate is rejected unless AT LEAST ONE of the field
      conditions holds (OR) - encodes "when gate Y is active, field must be one of these values".
    - ``allow_if_values_and``: same gating (AND), but the candidate is rejected unless ALL of the field
      conditions hold (AND) - encodes "when gate Y is active, all of these companion settings must also hold".

    Returns False as soon as any veto rule rejects the candidate; True if the candidate survives all rules
    (params may still have been mutated by the drop rules along the way).
    """
    _check_rules_drop_rules(drop_if_rules, params)
    _apply_drop_if_not_rules(drop_if_not_rules, params)
    if skip_if_values_or and _skip_if_values_or_vetoes(skip_if_values_or, params):
        return False
    if allow_if_values_or and _allow_if_values_or_vetoes(allow_if_values_or, params):
        return False
    if allow_if_values_and and _allow_if_values_and_vetoes(allow_if_values_and, params):
        return False
    return True


def _check_rules_drop_rules(drop_if_rules, params):
    """Block of check_rules starting at ``if drop_if_rules:``."""
    if drop_if_rules:
        for rule in drop_if_rules:
            for condition in rule.get("conditions", []):
                if check_condition(condition, params):
                    for field in rule.get("fields"):
                        if field in params:
                            del params[field]


def _check_rules_condition_conditions(conditions, params, skip):
    """Block of check_rules starting at ``for condition in conditions:``."""
    for condition in conditions:
        if not check_condition(condition, params):
            skip = True
            break
    return skip


def _apply_drop_if_not_rules(drop_if_not_rules, params):
    """Apply the drop-if-not rules to the candidate parameters."""
    if drop_if_not_rules:
        for rule in drop_if_not_rules:
            for condition in rule.get("conditions", []):
                if not check_condition(condition, params):
                    for field in rule.get("fields"):
                        if field in params:
                            del params[field]


def double_check_dist_params(cand: dict, rng: Optional[np.random.Generator] = None) -> dict:
    """If some of params were not resolved by the first ParameterSampler call,
    try on a deeper level.
    """
    if rng is None:
        rng = np.random.default_rng(0)  # fixed default seed: resampled parameters must be reproducible
    nchanged = 1
    while nchanged > 0:
        nchanged = 0
        for key, value in cand.copy().items():
            if isinstance(value, (rv_continuous_frozen, rv_discrete_frozen)):
                cand[key] = value.rvs(random_state=rng)  # list(ParameterSampler({key: value}, n_iter=1))[0][key]
                nchanged += 1
    return cand


def generate_valid_candidates(
    params: dict,
    drop_if_rules: Any = None,
    drop_if_not_rules: Any = None,
    skip_if_values_or: Any = None,
    allow_if_values_or: Any = None,
    allow_if_values_and: Any = None,
    n: int = 1,
    max_iters: int = 1000,
    random_state: Union[int, np.random.Generator, None] = None,
) -> list:
    """Rejection-sample ``n`` valid hyperparameter candidates from ``params`` via sklearn's ``ParameterSampler``.

    Repeatedly draws batches from ``ParameterSampler``, resolves any nested distributions via
    ``double_check_dist_params``, and keeps only candidates that pass ``check_rules`` (the drop/skip/allow rule
    DSL). If a whole batch yields zero approvals, the next batch size is doubled (capped at
    ``max(n * 8, 64)``) so the search doesn't stall on a sparsely-valid space. Stops once ``n`` candidates are
    approved or ``max_iters`` total draws have been attempted; returns whatever was approved so far in the
    latter case (may be fewer than ``n``).
    """
    rng = np.random.default_rng(random_state)
    logger.info("Generating %s valid candidates...", n)
    approved = []
    attempts = 0
    inner_n = n
    while attempts < max_iters:
        sklearn_seed = int(rng.integers(0, 2**32 - 1))
        params_samples = list(ParameterSampler(params, n_iter=inner_n, random_state=sklearn_seed))

        approvals_this_batch = 0
        for sample in params_samples:
            attempts += 1
            double_check_dist_params(sample, rng=rng)
            if check_rules(
                sample,
                drop_if_rules=drop_if_rules,
                drop_if_not_rules=drop_if_not_rules,
                skip_if_values_or=skip_if_values_or,
                allow_if_values_or=allow_if_values_or,
                allow_if_values_and=allow_if_values_and,
            ):
                approved.append(sample)
                approvals_this_batch += 1
                if len(approved) == n:
                    return approved
            if attempts >= max_iters:
                return approved
        if approvals_this_batch == 0:
            inner_n = min(inner_n * 2, max(n * 8, 64))
    return approved


def preprocess_df(df: pd.DataFrame, cat_features: list) -> None:
    """Fill NaN with an empty string in each of ``cat_features`` columns of ``df`` (in place); CatBoost requires categorical columns to have no missing values."""

    for var in cat_features:
        df[var] = df[var].fillna("")


def prepare_trials_dataset(experiment_name: str, objective_name: str) -> tuple[pd.DataFrame, list]:
    """Load historical trial params + results for one experiment/objective from the DB and build a training dataframe.

    Fetches every trial row for ``experiment_name`` whose ``results`` include ``objective_name``, attaches the
    objective value as a ``target`` column, and returns a dataframe of the raw params (one row per trial) plus
    the list of its categorical feature columns. Constant columns (same value across all trials) and a few
    known-noisy CatBoost params (``grow_policy``, ``model_shrink_mode``, ``verbose``, ``boost_from_average``)
    are dropped, and categorical columns are NaN-filled via ``preprocess_df``. Returns an empty dataframe and
    empty cat_features list when no matching trials exist yet.
    """
    from pyutilz import db  # needs the database extra (sqlalchemy); only this DB-backed path pays for it

    logger.info("Getting trials for experiment %s...", experiment_name)
    res = []
    for _id, _node, params, results in db.safe_execute("select id,node,params,results from experiments where  project=%s", (experiment_name,)):
        if objective_name in results:
            params["target"] = results[objective_name]
            res.append(params)

    df = pd.DataFrame(res)
    cat_features = []

    if len(df) > 0:
        # The target column is exempt: a constant objective across all trials must not drop it (get_model reads trials["target"]).
        varying = (df != df.iloc[0]).any()
        varying["target"] = True
        df = df.loc[:, varying]

        for var in "grow_policy model_shrink_mode verbose boost_from_average".split():
            if var in df:
                del df[var]

        cat_features = df.select_dtypes(include=["object", "string"]).columns.values.tolist()

        preprocess_df(df, cat_features)

    return df, cat_features


def normalize_probs(probs: np.ndarray) -> None:
    """Normalize ``probs`` in place to sum to 1; falls back to a uniform distribution when the sum is non-positive or non-finite."""
    total = probs.sum()
    if total <= 0 or not np.isfinite(total):
        probs[:] = 1.0 / len(probs)
        return
    np.divide(probs, total, out=probs)


def objective_to_sampling_weights(predictions: np.ndarray, y: np.ndarray, minimize: bool, improving_by_atleast: float) -> np.ndarray:
    """Turn model-predicted candidate objectives into non-negative sampling weights.

    Shifts predictions to be non-negative; when minimizing, rank-inverts so low-objective candidates carry the most weight.
    When ``improving_by_atleast`` is set, zeroes the weight of candidates not predicted to improve on the observed band:
    minimize keeps candidates at/below ``y.min() + range*frac``, maximize keeps those at/above ``y.max() - range*frac``.
    """
    predictions = np.asarray(predictions, dtype=np.float64)

    if predictions.min() < 0:
        probs = predictions - predictions.min()
    else:
        probs = predictions.copy()

    if minimize:
        probs = probs.max() - probs

    if improving_by_atleast:
        if minimize:
            desired_objective = y.min() + (y.max() - y.min()) * improving_by_atleast
            bad_indices = np.where(predictions >= desired_objective)[0]
            logger.info(
                "Best and worst observed trial's objectives: %s, %s. Skipping %s candidates with predicted objective over %s",
                y.min(), y.max(), len(bad_indices), desired_objective,
            )
        else:
            desired_objective = y.max() - (y.max() - y.min()) * improving_by_atleast
            bad_indices = np.where(predictions <= desired_objective)[0]
            logger.info(
                "Best and worst observed trial's objectives: %s, %s. Skipping %s candidates with predicted objective under %s",
                y.max(), y.min(), len(bad_indices), desired_objective,
            )
        probs[bad_indices] = 0.0

    return np.asarray(probs)


def favorize_unexplored(candidates: list, probs: np.ndarray, trials: pd.DataFrame, cat_features: list, order: int = 1) -> None:
    """
    Assign higher select probabilities to combinations of order N that were never chosen yet in the trials object.

    ``order=1`` (the default) favorizes single categorical VALUES not yet seen in ``trials`` -- e.g. a
    ``grow_policy`` value never tried before. ``order=N>1`` instead favorizes co-occurrences of N
    categorical fields' values seen together -- e.g. ``(grow_policy=X, bootstrap_type=Y)`` never tried
    together, even if X and Y individually already appeared (with other companions) in ``trials``. Every
    size-``order`` combination of ``cat_features`` is scored independently and multiplicatively, same as
    the order=1 single-field case (this is exactly the order=1 case with singleton combinations).
    """
    if len(cat_features) == 0 or len(trials) == 0:
        return
    if order < 1:
        raise ValueError(f"favorize_unexplored: order must be >= 1, got {order}.")
    order = min(order, len(cat_features))

    logger.info("Favorizing unexplored trials (order=%s)...", order)

    from itertools import combinations

    feature_combos = list(combinations(cat_features, order))
    already_sampled = {combo: set(trials[list(combo)].itertuples(index=False, name=None)) for combo in feature_combos}
    newly_seen: dict = {combo: set() for combo in feature_combos}

    # Iterate cat_features combos directly instead of walking every candidate key and testing membership
    # (a list -> O(len(cat_features)) per key). Candidates also carry many numeric params the
    # favorization ignores, so a per-key scan is pure waste. order=1 is bit-identical to the prior
    # single-field body: same first-occurrence-wins order, same multiplicative factor, same
    # favorized_items count gating normalize_probs.
    _MISS = object()
    favorized_items = []
    for i in range(len(probs)):
        candidate = candidates[i]
        novel_factor = 1.0
        for combo in feature_combos:
            values = tuple(candidate.get(param, _MISS) for param in combo)
            if _MISS in values:
                continue
            seen = newly_seen[combo]
            if values not in already_sampled[combo] and values not in seen:
                novel_factor *= 2.0
                favorized_items.append(dict(zip(combo, values)))
                seen.add(values)
        if novel_factor > 1.0:
            probs[i] *= novel_factor

    if len(favorized_items) > 0:
        normalize_probs(probs)
        if len(favorized_items) < 5:
            logger.info("Favorized %s previously unexplored candidates: %s", f"{len(favorized_items):_}", favorized_items)
        else:
            logger.info("Favorized %s previously unexplored candidates", f"{len(favorized_items):_}")


def get_model(experiment_name: str, trials: pd.DataFrame, cat_features: list, cv: int, scoring: str, min_score: float, max_new_trials: int = 10, random_state: Union[int, np.random.Generator, None] = None) -> tuple[Any, list, Any]:
    """Fit (or reuse a cached) CatBoost surrogate model predicting trial objectives from trial params.

    Caches by ``(experiment_name, cat_features, feature_cols)`` in the module-level ``trained_models`` dict.
    A cached model is reused as-is only if: the scoring metric matches, its cross-validated score was already
    >= ``min_score`` AND fewer than ``max_new_trials`` new trials have arrived since it was fit; or its score
    was below ``min_score`` AND no new trials have arrived at all (retrying would be pointless without new
    data). Otherwise the model is refit on the current ``trials`` via ``justify_estimator``. Returns
    ``(fitted_model_or_None, model_columns, y)`` where ``fitted_model`` is None if the CV gate rejected it.
    """
    # trained_models[cache_key]=[fitted_model,len(trials),ml_scoring,expected_performance]
    # Include a signature of the trial feature columns (the columns the surrogate is actually fit on) in the
    # cache key. Keying on experiment_name + cat_features alone let two callers that share an experiment name
    # but optimise DIFFERENT param spaces (different feature columns) silently hit / overwrite each other's
    # fitted model -- the cached model_columns would not match the new trials, producing wrong predictions.
    feature_cols = tuple(c for c in trials.columns if c != "target")
    cache_key = (experiment_name, tuple(cat_features), feature_cols)
    with _TRAINED_MODELS_LOCK:
        should_retrain = True
        cached_entry = trained_models.get(cache_key)
        if cached_entry is not None:
            fitted_model, num_trials, prev_scoring, expected_score, model_columns = cached_entry
            if prev_scoring == scoring:

                if expected_score >= min_score:
                    if len(trials) - num_trials > max_new_trials:
                        logger.info("Model for experiment %s found, but it needs updating with new data", experiment_name)
                    else:
                        logger.info("Passing model for experiment %s found ;-)", experiment_name)
                        should_retrain = False
                else:
                    if len(trials) == num_trials:
                        logger.info("Model for experiment %s found, but score was bad, and since then no new trials data arrived (", experiment_name)
                        should_retrain = False
                    else:
                        logger.info("Model for experiment %s found, score was bad, but since then new trials data has arrived!", experiment_name)

        # Do NOT mutate the caller's DataFrame: ``pop`` would drop the "target" column in place, corrupting
        # the frame for any later reuse. Read the target as a view and build X from the remaining columns.
        y = trials["target"].values
        if should_retrain:
            CatBoostRegressor = import_optional("catboost", "boosting", "the CatBoost surrogate model").CatBoostRegressor
            model = CatBoostRegressor(iterations=100, task_type="CPU", cat_features=cat_features, verbose=False)

            X = trials.drop(columns=["target"])
            model_columns = X.columns

            fitted_model, expected_score = justify_estimator(
                model, X, y, refit=True, test_size=0.1, cv=cv, scoring=scoring,
                min_score=min_score, random_state=random_state, early_stopping_rounds=50,
            )

            trained_models[cache_key] = [fitted_model, len(trials), scoring, expected_score, model_columns]

    return fitted_model, model_columns, y


def justify_estimator(
    est: Any,
    X: Any,
    y: Any,
    cv: int = 3,
    refit: bool = True,
    scoring: str = "r2",
    min_score: float = 0.6,
    test_size: float = 0.1,
    plot: bool = False,
    random_state: Union[int, np.random.Generator, None] = None,
    early_stopping_rounds: Optional[int] = 50,
) -> tuple[Any, float]:
    """Cross-validate ``est`` on ``(X, y)`` as a gate on whether there is enough signal to use ML-guided sampling; refit on full data if the gate passes.

    Runs ``cross_validate`` with ``cv`` folds (an int ``cv`` is turned into a seeded shuffled ``KFold`` so the
    whole function is reproducible under one ``random_state``) and takes the nanmean of the fold scores
    (robust to occasional degenerate folds returning NaN, e.g. under class imbalance). If the mean score is
    >= ``min_score``, ML is deemed usable: when ``refit`` is True the estimator is fit on the full data (for
    CatBoost, with an early-stopping eval split) and returned fitted; otherwise ``est`` is returned unfitted.
    If the mean score is below ``min_score``, returns ``(None, mean_score)`` - the caller should fall back to
    random sampling. Always returns ``(estimator_or_None, mean_score)``.
    """

    logger.info("Checking if ML gains some predictive power already on %s samples...", f"{len(y):_}")

    # Seed the gate's CV splitter from the same RNG that seeds the refit split below, so the whole function is
    # reproducible under one ``random_state``. An int ``cv`` would otherwise build an unseeded (shuffle=False)
    # KFold -- deterministic only by accident of fold order, and inconsistent with the seeded refit split.
    cv_splitter = cv
    if isinstance(cv, int):
        _gate_rng = np.random.default_rng(random_state)
        cv_splitter = KFold(n_splits=cv, shuffle=True, random_state=int(_gate_rng.integers(0, 2**32 - 1)))
    cv_results = cross_validate(est, X, y, cv=cv_splitter, scoring=scoring)
    # use np.nanmean so a single degenerate fold (e.g. all-one-
    # class y, sklearn returns NaN) doesn't make mean_score == NaN; pre-fix
    # the >= gate then returned False and the function silently reported
    # "ML can't be used" + returned None, even when most folds were fine.
    _test_scores = np.asarray(cv_results["test_score"], dtype=float)
    _n_nan = int(np.sum(~np.isfinite(_test_scores)))
    if _n_nan > 0:
        logger.warning(
            "ml_check_min_dataset_size: %d/%d CV folds returned non-finite "
            "scores; using nanmean over surviving folds. If most folds are "
            "degenerate, the gate may still reject; check for class "
            "imbalance / leaky split.", _n_nan, len(_test_scores),
        )
    mean_score = float(np.nanmean(_test_scores))

    if mean_score >= min_score:
        logger.info("OOS mean %s=%s, so ML can be used.", scoring, mean_score)
        if refit:
            logger.info("Fitting a model")

            is_catboost = "catboost" in est.__class__.__module__.lower()
            if is_catboost:
                rng = np.random.default_rng(random_state)
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=int(rng.integers(0, 2**32 - 1)))
                fit_kwargs = {"eval_set": (X_test, y_test), "plot": plot, "verbose": False}
                if early_stopping_rounds is not None:
                    fit_kwargs["early_stopping_rounds"] = early_stopping_rounds
                est.fit(X_train, y_train, **fit_kwargs)
                # The CV gate's mean_score is estimated on DIFFERENT folds than this refit's held-out split, so
                # caching mean_score as expected_score let the surrogate's cached "quality" silently drift from
                # what this actual fitted_model scores on its own eval split. Re-score the refit model on its own
                # X_test/y_test and use THAT as expected_score, so callers gating future reuse on expected_score
                # (get_model) see the real fitted model's quality, not an unrelated random split's CV estimate.
                try:
                    scorer = check_scoring(est, scoring=scoring)
                    refit_score = float(scorer(est, X_test, y_test))
                except Exception as e:
                    logger.warning("Could not compute refit held-out %s score (%s); keeping CV mean %s as expected_score.", scoring, e, mean_score)
                else:
                    if np.isfinite(refit_score):
                        logger.info(
                            "Refit eval-set %s=%s (CV gate mean was %s); using the lower of the two as expected_score.",
                            scoring, refit_score, mean_score,
                        )
                        # The refit stopped (and kept its best iteration) on this very X_test, so its score there is optimistic; the CV mean is out-of-sample. Report the
                        # lower of the two so the cached quality never exceeds what the unbiased estimate supports.
                        mean_score = min(mean_score, refit_score)
            else:
                est.fit(X, y)
        # `refit=False` returns `est` UNFITTED, which is what the docstring promises. Returning None here made a
        # passing gate indistinguishable from the below-threshold rejection below, so a caller branching on
        # `if fitted_model is None: fall back to random sampling` abandoned ML-guided sampling despite the gate
        # passing -- and `get_model` caches the return value, so the None poisoned the cache entry too.
    else:
        logger.info("OOS mean %s=%s, so ML can't be used (yet).", scoring, mean_score)
        est = None
    return est, mean_score


# GPU_ENABLED default is False here to match CatboostParamsOptimizer.__init__ (the primary public entry): a
# mismatched default silently emitted GPU-only ctr vocab (FeatureFreq / FloatTargetMeanValue / Median borders)
# into params destined for a CPU CatBoost fit, which CatBoost then rejects or silently reinterprets.
def create_ctr_params(GPU_ENABLED: bool = False, params: Optional[dict] = None, stdlib_rng: Optional[_stdlib_random.Random] = None, random_state: Union[int, np.random.Generator, None] = None) -> Optional[list]:
    """Randomly generate CatBoost's ``simple_ctr``/``combinations_ctr`` categorical-feature-encoding config strings.

    For each applicable CTR type (device-dependent: ``Borders Buckets BinarizedTargetMeanValue Counter`` on
    CPU, ``Borders Buckets FeatureFreq FloatTargetMeanValue`` on GPU), with 50% probability samples valid
    border-count/border-type sub-options (via ``generate_valid_candidates``, itself GPU/CPU-gated) and appends
    them as a colon-separated ``"Type:Key=Value:..."`` string, skipping target-border options that are
    unsupported for ``Counter``/``FeatureFreq`` or for the ``CrossEntropy`` loss function. Returns None if no
    lines were generated (matching CatBoost's "unset" convention), else the list of config strings.
    """
    if params is None:
        params = {}
    if stdlib_rng is None:
        _rng_tmp = np.random.default_rng(random_state)
        stdlib_rng = _stdlib_random.Random(int(_rng_tmp.integers(0, 2**32 - 1)))  # nosec B311 - non-crypto sampling/jitter, not used for tokens/secrets
    res: list = []
    for main_type in (
        "Borders Buckets BinarizedTargetMeanValue Counter".split() if not GPU_ENABLED else "Borders Buckets FeatureFreq FloatTargetMeanValue".split()
    ):  # The method for transforming categorical features to numerical features.
        if stdlib_rng.random() > 0.5:
            cands = generate_valid_candidates(
                params={
                    "CtrBorderCount": [1, randint(1, 255)],
                    "CtrBorderType": ["Uniform"] if not GPU_ENABLED else "Median Uniform".split(),
                    "TargetBorderCount": [1, randint(1, 255)],
                    "TargetBorderType": ["Uniform"] if not GPU_ENABLED else "Median Uniform UniformAndQuantiles MaxLogSum MinEntropy GreedyLogSum".split(),
                },
                random_state=random_state,
            )
            if not cands:
                raise ValueError(
                    f"create_ctr_params: generate_valid_candidates returned no candidates for main_type={main_type!r}; "
                    "the supplied rule kwargs are too restrictive to satisfy.",
                )
            line = main_type
            for key, val in next(iter(cands)).items():
                # "Counter:TargetBorderType=Uniform:TargetBorderCount=1: Target borders options are unsupported for counter ctr
                if main_type in ("Counter", "FeatureFreq"):
                    if "Target" in key:
                        continue
                if key == "TargetBorderCount":  # Setting TargetBorderCount is not supported for loss function CrossEntropy
                    _loss_function = params.get("loss_function", [])
                    # A bare string is iterable char-by-char, so "in" on it is a SUBSTRING test rather than a
                    # membership test -- "CrossEntropy" in "QueryCrossEntropy" would wrongly match. Normalize
                    # a bare string to a single-element list first so "in" is always exact-value membership.
                    if isinstance(_loss_function, str):
                        _loss_function = [_loss_function]
                    if "CrossEntropy" in _loss_function:
                        continue
                line += ":" + key + "=" + str(val)
            if line != main_type:
                res.append(line)
    if res == []:
        return None
    return res


class ParamsOptimizer:
    """Base class for ML-guided (or random) hyperparameter trial suggestion.

    Subclasses (e.g. ``CatboostParamsOptimizer``) set ``self.params`` (the sklearn-distribution search space)
    and the rule-DSL attributes (``drop_if_rules``, ``drop_if_not_rules``, ``skip_if_values_or``,
    ``allow_if_values_or``, ``allow_if_values_and``) in their ``__init__``. ``suggest_trials`` is the main
    entry point; ``create_study``/``report_trial_results`` are no-op extension-point stubs for a future study/
    result persistence backend.
    """

    # Set by subclasses (e.g. CatboostParamsOptimizer) in their __init__, not here.
    params: dict
    drop_if_rules: list
    drop_if_not_rules: list
    skip_if_values_or: dict
    allow_if_values_or: dict
    allow_if_values_and: dict

    def __init__(self, random_state: Union[int, np.random.Generator, None] = None):
        # ,db_name:str=None,db_host:str=None,db_port:int=None,db_username:str=None,db_pwd:str=None,db_schema:str="public"
        self._rng = np.random.default_rng(random_state)
        self._stdlib_rng = _stdlib_random.Random(int(self._rng.integers(0, 2**32 - 1)))  # nosec B311 - non-crypto sampling/jitter, not used for tokens/secrets
        self._random_state = random_state
        # (removed a dead ``if False:`` db.connect_to_db block that referenced
        # commented-out constructor params db_name/db_host/...; it never executed
        # and the names were undefined -- surfaced by the star-import removal.)

    def create_study(self, task_id: str, stydy_type: str = "ml_estimator_hyperparameters"):
        """STUB / no-op. Study persistence is not implemented; this method intentionally does nothing and
        returns None. It exists as an extension point for a future persistence backend. Callers must not rely
        on any study being created or stored."""
        logger.warning("ParamsOptimizer.create_study is a no-op stub; no study was persisted for task_id=%s.", task_id)
        return None

    def suggest_trials(
        self,
        experiment_name: str,
        objective_name: str,
        minimize: bool = False,
        n: int = 1,
        sampler: str = "ml",
        search_space_multiplier: int = 2,
        search_space_minsize: int = 50,
        favor_unexplored: bool = True,
        max_attempts=10,
        min_samples_for_ml: int = 30,
        improving_by_atleast: float = 0.0,
        ml_cv: int = 3,
        ml_scoring: str = "r2",
        ml_min_score: float = 0.6,
    ):
        """Suggest ``n`` hyperparameter candidates, either uniformly at random or scored/reweighted by a fitted ML surrogate.

        With ``sampler='random'``, simply returns ``n`` valid candidates from ``generate_valid_candidates``.
        With ``sampler='ml'`` (default): loads historical trials for ``experiment_name``/``objective_name``; if
        there are none, falls back to random. Otherwise, up to ``max_attempts`` times, it draws a much larger
        pool of valid candidates (``max(n * search_space_multiplier, search_space_minsize)``), and if there are
        enough historical trials (``>= min_samples_for_ml``), scores that pool with a fitted CatBoost surrogate
        (``get_model``) turning predictions into sampling weights (``objective_to_sampling_weights`` +
        ``normalize_probs``) - biased toward ``minimize``, and optionally zeroing out candidates not predicted
        to improve on the observed band by at least ``improving_by_atleast``. When ``favor_unexplored`` is set,
        ``favorize_unexplored`` further boosts weight on candidates touching yet-unseen categorical values.
        Finally samples ``n`` candidates from the pool without replacement according to the resulting
        probabilities. Raises ``ValueError`` if ``sampler`` is not ``'random'`` or ``'ml'``.
        """

        # assert -> ValueError. Pre-fix typo
        # silently skipped both branches under -O.
        if sampler not in ("random", "ml"):
            raise ValueError(f"sampler must be 'random' or 'ml'; got {sampler!r}.")

        def get_n_cands(n):
            """Closure over ``self``'s search space + rule-DSL attributes: generate ``n`` valid candidates."""
            return generate_valid_candidates(
                params=self.params,
                drop_if_rules=self.drop_if_rules,
                drop_if_not_rules=self.drop_if_not_rules,
                skip_if_values_or=self.skip_if_values_or,
                allow_if_values_or=self.allow_if_values_or,
                allow_if_values_and=self.allow_if_values_and,
                n=n,
                random_state=self._rng,
            )

        if sampler == "random":
            return get_n_cands(n)
        elif sampler == "ml":

            # ---------------------------------------------------------------------------------------------
            # get all known trials for the experiment
            # ---------------------------------------------------------------------------------------------

            trials, cat_features = prepare_trials_dataset(experiment_name=experiment_name, objective_name=objective_name)

            # if we have too few samples yet, return random, but favor yet unexplored individual cat values

            if len(trials) == 0:
                return get_n_cands(n)

            for _ in range(max_attempts):

                # ---------------------------------------------------------------------------------------------
                # sample much more valid candidates
                # ---------------------------------------------------------------------------------------------

                candidates = get_n_cands(n=max(n * search_space_multiplier, search_space_minsize))

                if len(candidates) <= 1:
                    logger.warning("Nothing to sample for experiment %s", experiment_name)
                    return candidates

                probs = np.ones(len(candidates), np.float64) / len(candidates)
                if len(candidates) > n:

                    if len(trials) >= min_samples_for_ml:

                        # ---------------------------------------------------------------------------------------------
                        # score them with the ML model
                        # ---------------------------------------------------------------------------------------------

                        fitted_model, model_columns, y = get_model(
                            experiment_name=experiment_name, trials=trials, cat_features=cat_features, cv=ml_cv, scoring=ml_scoring, min_score=ml_min_score,
                            random_state=self._rng,
                        )

                        if fitted_model is not None:

                            # ---------------------------------------------------------------------------------------------
                            # score them with the ML model
                            # ---------------------------------------------------------------------------------------------

                            candidates_df = pd.DataFrame(candidates)
                            for col in model_columns:
                                if col not in candidates_df:
                                    candidates_df[col] = np.nan
                            candidates_df = candidates_df[model_columns]

                            preprocess_df(candidates_df, cat_features)
                            predictions = fitted_model.predict(candidates_df)

                            probs = objective_to_sampling_weights(predictions=predictions, y=y, minimize=minimize, improving_by_atleast=improving_by_atleast)
                            normalize_probs(probs)

                    # ---------------------------------------------------------------------------------------------
                    # give more weights to yet unexplored individual values of cat params
                    # ---------------------------------------------------------------------------------------------

                    if favor_unexplored:
                        favorize_unexplored(candidates=candidates, probs=probs, trials=trials, cat_features=cat_features, order=1)

                    # ---------------------------------------------------------------------------------------------
                    # return potentially most promising
                    # ---------------------------------------------------------------------------------------------

                    # Fewer non-zero entries in p than size
                    n = min(n, len(np.where(probs > 0)[0]))
                    return self._rng.choice(candidates, n, replace=False, p=probs)

            if len(candidates) > n:
                # The ML pool was skipped (too few trials, no fitted model), so this is an UNWEIGHTED head of the pool. Say so, instead of
                # returning it as if the surrogate had ranked it (audit 25-F29).
                logger.warning("Experiment %s: ML scoring skipped, returning the first %d of %d candidates unweighted", experiment_name, n, len(candidates))
            return candidates[:n]

    def report_trial_results(self, objectives: dict):
        """STUB / no-op. Result persistence is NOT implemented: the passed ``objectives`` are silently dropped.
        This method exists as an extension point for a future persistence backend; do not rely on it to store
        anything. A warning is emitted so callers notice the results are not being saved."""
        logger.warning("ParamsOptimizer.report_trial_results is a no-op stub; %d objective(s) were NOT persisted.", len(objectives) if objectives else 0)
        return None
