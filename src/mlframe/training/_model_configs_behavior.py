"""Behaviour / dispatch / LTR / quantile config models carved out of ``_model_configs.py`` to keep that file under the 1k-LOC monolith ceiling. The parent re-exports these from its bottom so existing ``from mlframe.training._model_configs import X`` and ``from mlframe.training.configs import X`` imports keep resolving."""

from __future__ import annotations

from mlframe._coverage_defaults import DEFAULT_COVERAGE_PAIRS

import logging
from typing import Any, Callable, Dict, List, Literal, Optional, Union

from typing import ClassVar
from pydantic import Field, model_validator
from ._inert_fields import InertFieldsWarningMixin
from .calibration_params.configs import IsotonicRiskConfig, ThresholdOptimizerConfig

from ._configs_base import (
    DEFAULT_CALIBRATION_BINS,
    DEFAULT_FAIRNESS_MIN_POP_CAT_THRESH,
    BaseConfig,
)

logger = logging.getLogger(__name__)


class TrainingBehaviorConfig(BaseConfig):
    """Training behavior flags and control settings.

    Replaces the legacy untyped ``control_params`` / ``control_params_override`` dicts.
    Controls *how* training runs (GPU, calibration, fairness, verbosity) rather than
    model hyperparameters.

    Parameters
    ----------
    prefer_gpu_configs : bool
        Whether to prefer GPU model configurations.
    prefer_cpu_for_lightgbm : bool
        Force LightGBM to CPU even when GPU is available.
    prefer_calibrated_classifiers : bool
        Use calibrated classifier variants (CalibratedClassifierCV wrappers).
    use_robust_eval_metric : bool
        Use robust evaluation metrics.
    nbins : int
        Number of bins for calibration reports.
    xgboost_verbose : int
        Verbosity level for XGBoost training.
    rfecv_model_verbose : int
        Verbosity level for RFECV models.
    fairness_features : list of str, optional
        Feature names for fairness analysis.
    fairness_min_pop_cat_thresh : int
        Minimum population per category for fairness analysis.
    metamodel_func : Callable, optional
        Function to wrap models (e.g., for target transformation).
    default_classification_scoring : dict, optional
        Custom classification scoring configuration.
    default_regression_scoring : dict, optional
        Custom regression scoring configuration.
    callback_params : dict, optional
        Parameters for training callbacks (patience, verbose).
    live_trainperf_plot : bool
        Draw the live per-iteration training-performance widget in a notebook (per-metric tabs, one curve per
        eval split, RAM on a secondary axis, a star on the running optimum, and a two-step stop button).
        Default True; self-disables to a hard no-op headless / without plotly+ipywidgets, so it is safe to
        leave on in code that also runs in CI. The curves are recorded either way -- see
        ``live_trainperf_report`` for the log side.
    live_trainperf_report : bool
        Also emit the periodic per-iteration progress LINE to the log
        (``iter=126, validation ICE: current=..., best=... @126. RAM usage 57.2GB.``). Default False: on a long
        fit that line is pure noise once the same trajectory is on a chart and in the run metadata, and it
        crowds out the messages an operator actually needs to see. Turning it off does NOT suppress the
        start / auto-selected-metric / early-stop-reason messages, and does not affect what is recorded.
    prefer_cpu_for_xgboost : bool
        Force XGBoost to CPU even when GPU is available.
    cont_nbins : int
        Number of bins for continuous features in fairness subgroups.
    cb_fit_params : dict, optional
        Extra kwargs passed to CatBoost .fit() (e.g. early_stopping_rounds, custom callbacks).
    enable_crash_reporting : bool
        Default True. At suite start, enable faulthandler (SIGSEGV /
        SIGABRT -> Python traceback) and on Windows suppress the
        "Python has stopped working" WER popup so Jupyter kernels exit
        cleanly instead of hanging. No-op if already enabled in the
        process.
    continue_on_model_failure : bool
        If True, catch exceptions from individual per-model training
        (e.g. XGBoost ``bad_malloc`` on too-large frames) and continue
        the suite with the next model/weighting instead of aborting
        the whole run. Crashes that kill the process at the OS level
        (access violation in a worker thread that faulthandler can't
        catch) will still terminate -- for true isolation use subprocess
        training, which this flag does NOT provide.
    target_null_policy : {"raise", "drop_rows"}
        What a target with missing labels (NaN / null) does. ``"drop_rows"`` (default) trains and scores each target
        on its labelled rows only, keeping the one split shared by all targets: rows without that target's label leave
        its train, val, test and calib. ``"raise"`` refuses it before any training instead, naming every such target.
    min_labelled_train_rows, min_labelled_val_rows, min_labelled_test_rows, min_labelled_calib_rows : int
        Under ``"drop_rows"``, the fewest labelled rows a target needs in each split. Too few train rows skips the
        target; too few val rows trains it without a val split (no early stopping); too few test rows marks its test
        metrics ``low_n``; too few calib rows skips its calibration.
    """

    prefer_gpu_configs: bool = True
    # Opt-in (B): after each regression model trains, evaluate TTA predictive-uncertainty quality on the
    # model-ready transformed test frame (live in the per-target body) and stamp metrics into
    # metadata["uncertainty_eval"] (TTA-vs-point RMSE, spread<->error corr). Numeric features only; default OFF.
    uncertainty_eval: bool = False
    # Opt-in (E3): when the target-distribution analyzer flags a heavy-tail / skew / multi-modal target, train the
    # matching composite estimator (TailComposite / CompositeDistribution) alongside the requested models so it is
    # actually fit/evaluated, not merely advised. Regression-only; the base column is auto-picked (max |corr| to y).
    # Default OFF -- it adds one extra model per regression target. Requires ``enable_target_distribution_analyzer``.
    distribution_driven_estimator: bool = False
    # When a regression target sits on a point mass at its minimum for at least half its train rows (a zero-inflated
    # amount), also train a HurdleRegressor for that target: a classifier for whether the event happened and a regressor
    # for its magnitude. Against a plain LightGBM on raw y it ranks rows better and never predicts a negative amount, at
    # equal RMSE (test_biz_val_hurdle_suite); against log-scale fits, which collapse on this shape, it keeps the spread.
    # Default ON: it adds one model, and only for targets of that shape.
    hurdle_for_zero_inflated: bool = True
    prefer_cpu_for_lightgbm: bool = True
    prefer_cpu_for_xgboost: bool = False
    prefer_calibrated_classifiers: bool = True
    use_robust_eval_metric: bool = True
    nbins: int = Field(default=DEFAULT_CALIBRATION_BINS, ge=2)  # MetricsConfig needs >= 2; checked here so the bad value fails at construction
    xgboost_verbose: int = 0
    rfecv_model_verbose: int = 0
    fairness_features: Optional[List[str]] = None
    fairness_min_pop_cat_thresh: int = DEFAULT_FAIRNESS_MIN_POP_CAT_THRESH
    cont_nbins: int = 6
    metamodel_func: Optional[Callable] = None
    default_classification_scoring: Optional[Dict[str, Any]] = None
    default_regression_scoring: Optional[Dict[str, Any]] = None
    callback_params: Optional[Dict[str, Any]] = None
    # Live training-performance surfaces. The trajectory is ALWAYS recorded onto the callback (and harvested
    # into the run metadata); these two only choose how it is surfaced while the fit runs -- as a chart
    # (default on) and/or as periodic log lines (default off, because they bury everything else on a long fit).
    live_trainperf_plot: bool = True
    live_trainperf_report: bool = False
    cb_fit_params: Optional[Dict[str, Any]] = None
    # Default True: faulthandler + Windows WER suppression are pure diagnostics -- they don't change training behavior, only replace the "Python has stopped working" modal with a Python traceback. Users who rely on the WER popup (rare) can opt out.
    enable_crash_reporting: bool = True
    # Default False: silently skipping a failed model is a semantic shift that users must opt into explicitly.
    continue_on_model_failure: bool = False
    target_null_policy: Literal["raise", "drop_rows"] = "drop_rows"
    min_labelled_train_rows: int = Field(default=100, ge=1)
    min_labelled_val_rows: int = Field(default=50, ge=1)
    min_labelled_test_rows: int = Field(default=50, ge=1)
    min_labelled_calib_rows: int = Field(default=50, ge=1)
    # Per-target binary decision-threshold tuning on val/OOF (NEVER test), maximising ``tune_decision_threshold_metric``; the tuned value is stamped into ``metadata["decision_thresholds"]`` so predict reuses it (0.5 stays the leak-safe fallback). Affects only hard-label ``preds``; probabilities are untouched.
    # Tri-state: "auto" (default) tunes only when the val target is imbalanced (minority fraction < DECISION_THRESHOLD_IMBALANCE_FRACTION) and leaves 0.5 on balanced targets where val-tuning only adds variance; True always tunes; False forces 0.5. bool kept for back-compat.
    tune_decision_threshold: Union[bool, str] = "auto"
    # "balanced_accuracy" (default) recovers the Bayes-optimal operating point ~10x closer than "f1" and wins test balanced-accuracy in 29/30 imbalance x seed cells (bench_threshold_objective.py); F1 chases precision/recall trade and drifts the threshold high under imbalance.
    tune_decision_threshold_metric: Literal["f1", "balanced_accuracy", "mcc", "youden", "accuracy", "cost"] = "balanced_accuracy"  # mirrors THRESHOLD_METRICS
    # Default ON: when a binary model's threshold was tuned, log a second classification report per split at that threshold next to the 0.5 one printed at train time (val is labelled optimistic, test honest). Reporting only; set False to keep the 0.5 block alone.
    report_at_tuned_threshold: bool = True

    # Default ON: run ``mlframe.calibration.threshold_optimizer.optimize_decision_threshold`` on the
    # binary classification calib slice (fit on calib probs/target, disjoint from test) after finalize, storing
    # ``best_threshold`` (+ optional per-group thresholds / cv stability report, per ``threshold_optimizer_kwargs``)
    # into ``metadata["decision_threshold"]``. Distinct from ``tune_decision_threshold`` above (which only tunes a
    # single scalar via a simpler internal sweep and never touches metadata); this is the full extension surface
    # (per-cohort thresholds via ``groups=``, cv stability via ``cv=``), a superset that ships enabled so every
    # binary-classification suite run gets the richer threshold report without an explicit opt-in.
    auto_optimize_threshold: bool = True
    # Arguments of ``optimize_decision_threshold`` (``metric_fn``, ``groups``, ``min_group_size``, ``cv``, ...): a ``ThresholdOptimizerConfig`` or a dict of its fields; an unknown name raises here.
    threshold_optimizer_kwargs: Optional[ThresholdOptimizerConfig] = None

    # Default ON: after ``calibrate_namespace_model`` fits a binary isotonic post-hoc calibrator on
    # the calib slice, run ``mlframe.calibration.isotonic_risk.isotonic_overfit_risk`` on the same (calib_p,
    # calib_y) and stamp the report into ``metadata["isotonic_risk_report"]`` (per model). Flags isotonic fits
    # that are tracking per-point noise (too many step segments relative to sample size) rather than a genuine
    # monotone relationship. The check is diagnostic-only (never mutates the fitted calibrator), so enabling it
    # by default costs one extra cheap pass over already-computed calib probabilities with no behavior change
    # to the shipped predictions.
    check_isotonic_overfit_risk: bool = True
    # Arguments of ``isotonic_overfit_risk`` (``segment_ratio_threshold``, ``remediate``, ``density_window``): an ``IsotonicRiskConfig`` or a dict of its fields; an unknown name raises here.
    isotonic_risk_kwargs: Optional[IsotonicRiskConfig] = None

    # Canonical monotonic strict-decline overfitting-stop knob. Threads through to the lgb / xgb
    # shims' ``.fit(monotonic_decline_patience=...)`` and the CatBoost ``callback_params`` so a single value
    # controls the byte-identical ``MonotonicDeclineStopper`` rule across all three boosters (and mirrors the
    # neural / sklearn-wrapper paths). The detector stops once the monitored val metric strictly worsens for
    # this many CONSECUTIVE rounds since the global best (a new best, a plateau, or a bounce-up all reset the
    # streak). ``None`` disables it entirely -- the off-switch -- so the booster trains to its full iteration
    # cap unless its native ``early_stopping_rounds`` fires first.
    # N=7 was calibrated by bench_worsening_vs_monotonic_stop.py (18 lgb fits) to tie patience-level holdout
    # accuracy while stopping ~3.6x earlier than the full budget. Raised 7 -> 20 per explicit user request:
    # 7 fired well ahead of an explicitly-configured native ``early_stopping_rounds`` in the hundreds (e.g.
    # 150), which "whichever fires first wins" then made THIS the effective patience regardless of what the
    # caller set -- 20 gives the native patience much more room to be the one that actually decides, while
    # still catching a confident, sustained overfitting run faster than most native patience budgets. The old
    # budget-scaled ``early_stop_on_worsening`` detector was REMOVED (benchmarked no-op: stopped at 499/500 in
    # 18/18 fits, and had the worst test accuracy).
    monotonic_decline_patience: Optional[int] = 20

    # Per-iteration FULL-metric-suite capture for meta-learning / HPO-from-early-observation. When enabled, a
    # per-round (booster) / per-epoch (neural) callback computes the complete target-type metric suite
    # (``metrics.compute_all_metrics``) on the val set and stores the trajectory in ``model.iteration_metrics_``
    # ({iteration -> {metric_name -> float}}). Downstream meta-learners predict final holdout performance from the
    # first K iterations and prune bad configs early. Defaults differ by model family because the cost profile does:
    #   - NEURAL: default ON. Val predictions are already concatenated at each validation-epoch-end, so the marginal
    #     cost is only the (cheap, numba-kernel) metric suite -- essentially free.
    #   - BOOSTERS (lgb/xgb/cb): default OFF. The cost driver is re-PREDICTING the val set at each round via the
    #     booster's native per-iteration prediction; that is non-trivial at production val sizes, so it is opt-in and
    #     stride-sampled. ``None`` is treated as the family default; True / False force it on / off for both families.
    capture_iteration_metrics: Optional[bool] = None
    # Booster stride for ``capture_iteration_metrics``: capture every Kth round (the best/last round is always
    # captured regardless). 1 = every round. Bounds the per-round predict+metric overhead. Ignored for neural
    # (every validated epoch is captured -- the preds are already materialised so there is nothing to amortise).
    iteration_metrics_stride: int = Field(default=1, ge=1)  # 0 or negative never records an iteration

    # Default True: ``_trainer_train_and_evaluate.maybe_wrap_for_partial_fit_es``
    # auto-wraps linear/ridge/lasso/elasticnet/huber/sgd/ransac models in
    # ``PartialFitESWrapper`` when an X_val/y_val pair is available so val drives
    # ES via partial_fit (SGD-family) or a dichotomic budget search
    # (iterative-solver linear-family). Set to False to skip the wrap entirely
    # and reach the underlying estimator unchanged -- intended for parity
    # benchmarks against the pre-wrap legacy path and for off-switch operator
    # control; NOT a perf knob (the wrap is essentially free at construction
    # time; the bench value is the ES decision shift it enables).
    auto_wrap_partial_fit_es: bool = True
    # Default False: feature-drift-driven per-target MLP HPT override
    # is OFF by default. The drift sensor still runs and stamps the
    # recommendation into metadata + emits a WARN log line so the
    # operator sees the recommendation, but the MLP config the user
    # passed is NOT mutated. Set True to enable auto-apply (regression
    # only by default; classification requires the shape-detector gate
    # below to also be satisfied).
    #
    # Rationale: the override is a black-box config rewrite and the
    # paired study showed classification doesn't have a clean trigger
    # (Pearson r=-0.101 overall; interaction-rich classification
    # targets are actively hurt by the override). Operators who want
    # the override can opt in after reading the docs; everyone else
    # gets the MLP they configured.
    feature_drift_auto_apply_neural_overrides: bool = False

    # Default True: align Polars Categorical dicts across
    # train/val/test via shared pl.Enum(union_of_categories) before
    # model training. Mechanism not fully understood but empirically
    # prevents a silent process kill on Windows when XGB constructs
    # val IterativeDMatrix with ref=train on large frames (7.3M+ rows,
    # 15+ cat features).
    # Theory: pl.Categorical assigns physical codes per-Series
    # (order-of-first-occurrence), so the same string can have
    # different physical codes in train vs val vs test. XGB's native
    # layer at scale appears to treat val's physical codes as indices
    # into train's bin structure without re-reading the dict,
    # corrupting memory. pl.Enum(list) enforces a shared dict
    # by construction so physical codes are consistent across splits.
    # Disable to reproduce the pre-fix behavior or if the alignment
    # cost (O(n_rows) per cat column) is prohibitive.
    align_polars_categorical_dicts: bool = True

    # Silencing knobs for verbose report blocks.
    #
    # ``report_residual_audit``: when False, ``report_model_perf`` skips the multi-line residual-audit footer (moments / shape / hetero / hypothesis / suggested-loss block). Default True (informative for regression diagnostics); set False on production runs where the block adds 6-8 noisy lines per (model x split).
    #
    # ``confidence_ensemble_quantile``: top-quantile of MOST-CONFIDENT rows used by the "Conf Ensemble" flavors. Default 0.0 (disabled: these blocks cluttered the default notebook output -- ~6 flavor x 2 split = 12 log blocks + their charts per ensemble pass, on top of the raw ensemble metrics that already print). Set e.g. 0.1 (top 10%) to opt back in.
    report_residual_audit: bool = True
    confidence_ensemble_quantile: float = 0.0

    # When True (default), the simple-ensembling blends (arithm / harm / quad / qube / geo / median) consume AP12-calibrated probs stamped by ``post_calibrate_model`` (``member.calibrated_val_probs`` / ``calibrated_test_probs``) instead of raw ``member.val_probs`` / ``test_probs``. This dampens the heterogeneous-scale dominance bug flagged by ensembling-critique A3#3 (well-calibrated tree probs in [0.1, 0.9] dominated by raw sigmoid in [0.005, 0.01] under arithmetic mean). When False, every blend uses raw probs (legacy pre-W16D behaviour). RRF is rank-based and is unaffected either way (scale-invariant). Members without the AP12 stamp transparently fall back to raw probs -- the knob never raises on missing calibration.
    use_ap12_calibrated_probs_in_ensemble: bool = True

    # When True, the simple-ensembling blend weights are fit by Caruana greedy selection (metric-direct, hill-climbs AUC on the OOF member preds) instead of the default NNLS squared-error fit -- fed into ``score_ensemble`` via ``use_caruana_weights``. OFF by default (NNLS stays the default weight fit): the multi-seed honest-holdout A/B (``_benchmarks/bench_caruana_vs_nnls.py``, 5 scenarios x 25 seeds) measured caruana at only +0.0012 mean AUC (driven by the one-strong-many-weak case) but +0.020 mean log-loss -- it optimizes ranking at the cost of calibration, so it stays an opt-in win for AUC-primary tasks rather than a default flip.
    use_caruana_weights_in_ensemble: bool = False
    # Extra ensemble flavours appended to the default ``SIMPLE_ENSEMBLING_METHODS`` set for ``score_ensemble`` (e.g. ``("rrf",)`` for reciprocal-rank fusion). Defaults to the scale-invariant ``rank_average`` rank-fusion blend. Rank-fusion flavours (``rank_average`` / ``rrf``) output a normalised rank in [0, 1], which is neither a value on a regression target's scale nor a probability, so ``score_ensemble`` builds them only for learning-to-rank targets and drops them (INFO log) for every other target type; see ``mlframe.models.ensembling.flavour_policy``. De-duplicated; unknown names are rejected by ``ensemble_probabilistic_predictions``. Set ``()`` for the legacy magnitude-only flavour set.
    extra_ensembling_methods: tuple = ("rank_average",)

    # VOTENRANK-WIRE: when True (default), the per-target ensembling step also runs
    # ``mlframe.votenrank.correlation_diversity_ablation.recommend_diversity_additions`` over the SAME
    # ``ens_models`` pool ``score_ensemble`` just blended -- a purely observational diagnostic (never
    # changes which models/ensembles the suite actually uses) that flags fitted-but-lower-individual-score
    # members whose OOF diversity would still measurably improve an equal-weight blend. Results land in
    # ``metadata["diversity_recommendations"][target_type][target_name]``. Requires every member to carry
    # OOF preds + target (``oof_n_splits>=2``); silently no-ops (not a WARN) when OOF is unavailable, since
    # that's a caller config choice rather than a wiring failure. Binary classification and regression only
    # (multiclass OOF-probs collapse to a single-column proxy that isn't a meaningful diversity signal).
    recommend_diversity_additions_in_leaderboard: bool = True
    diversity_recommendation_correlation_threshold: float = 0.85
    diversity_recommendation_min_improvement: float = 0.0
    diversity_recommendation_top_k: Optional[int] = None

    # OOF-WIRE: K-fold out-of-fold prediction stamping (``model.oof_preds``/``oof_probs``/``oof_target``),
    # threaded straight to ``_trainer_train_and_evaluate``'s ``oof_n_splits``/``oof_has_time``/
    # ``oof_random_seed`` kwargs via ``common_params_dict``. Was previously unreachable from the public
    # suite entry point entirely (no config field set these, despite the trainer already supporting them)
    # -- an internal-only capability with no caller-facing surface. Default ``0`` preserves the legacy
    # no-OOF behaviour (real extra compute: K-fold retrains per model, so NOT flipped default-ON); set
    # ``>=2`` to enable, e.g. so ``recommend_diversity_additions_in_leaderboard`` (which requires OOF) can
    # fire, or for ``score_ensemble``'s OOF-preferred quality gate / stacking-aware gate.
    # 0 = no OOF; otherwise >= 2. Every consumer tests ``>= 2``, so 1 silently meant "no OOF" (validated below).
    oof_n_splits: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _oof_n_splits_is_zero_or_at_least_two(self) -> "TrainingBehaviorConfig":
        """Reject ``oof_n_splits=1``: one split is no out-of-fold estimate, and every consumer treats it as 0."""
        if self.oof_n_splits == 1:
            raise ValueError("oof_n_splits must be 0 (no OOF) or >= 2; 1 split produces no out-of-fold predictions.")
        return self

    # None (default) = decided by the suite's shared split policy (``feature_selection.cv_policy``): time-aware OOF when the suite has timestamps and its val/test
    # split takes the newest rows, whole-group OOF when groups are present, else shuffled. True / False force the choice.
    oof_has_time: Optional[bool] = None
    oof_random_seed: int = 42

    # Pre-pipeline LRU bound. Default 4 covers the common Linear+MLP+RFECV+catboost suite without thrashing; long-running services with bigger model rosters can bump this without monkey-patching the module global.
    pre_pipeline_cache_max: int = 4

    # Fix 8: append a per-model input-schema fingerprint
    # (``__sch_<10 hex>``) to model filenames so two runs with different
    # feature-type configs (text vs cat promotion, encoding, alignment)
    # don't silently overwrite each other. Default True. Set False to
    # restore the previous naming scheme (``{model}_{weight}.dump``);
    # load-time schema verification is also skipped for those artefacts.
    model_file_hash_suffix: bool = True

    # Session 7: temporal target audit. When set, per-target
    # the suite computes a time-series view of the target (P(y=1) for
    # binary, mean(y) for regression) at the configured granularity,
    # detects change points / regime shifts, and warns when the rate
    # diverges across segments. Saves a chart to the per-target charts
    # folder. Skipped silently when the timestamp column is absent or
    # not datetime-typed.
    target_temporal_audit_column: Optional[str] = None
    """Column name (datetime-typed) used as the time axis for the
    per-target temporal audit. ``None`` (default) disables the audit.
    Set to e.g. ``'job_posted_at'`` to enable."""

    target_temporal_audit_granularity: str = "auto"
    """One of ``"auto"`` (default; picks granularity that yields 30-50
    bins) or one of ``"minute"`` / ``"hour"`` / ``"day"`` / ``"week"`` /
    ``"month"`` / ``"quarter"`` / ``"year"``."""

    target_temporal_audit_save_plot: bool = True
    """Save the time-series chart to the per-target charts folder."""

    precomputed_fairness_subgroups: Optional[Dict[str, Any]] = Field(default=None, exclude=True, repr=False)
    """Runtime hand-off, not a user knob: the suite stores the per-target fairness subgroups on a copy of the config for ``select_target``; never serialized."""

    target_temporal_audit_unit: Optional[str] = None
    """Epoch unit of an INTEGER timestamp column: ``"s"``, ``"ms"``, ``"us"`` or ``"ns"``.

    ``None`` (default) auto-detects by trying each unit and taking the coarsest that lands the whole column
    inside [1970, 2200]. The audit phase already read and documented this knob, but it was declared nowhere --
    so setting it was rejected by ``BaseConfig``'s ``extra="forbid"`` validation, and it was invisible to anyone reading this class alongside
    its three declared siblings."""

    # mini-HPT feature_distribution_analyzer auto-drop knobs. Both flags
    # operate on the TRAIN frame only - the analyzer's drop_candidates list
    # is derived purely from per-column train-side stats (NaN fraction,
    # variance, finite-count) and its redundant_feature_pairs from train-only
    # Pearson |corr| on a sampled stride. Dropping is therefore train-derived
    # only; val and test simply lose the same columns to keep schemas aligned.
    # The dropped columns are subsequently absent from the pipeline, polars-
    # pandas conversion, composite discovery, and model training -- the prod
    # frame regularly carries 40-100 such columns survivable only because
    # downstream filters re-screen them, at material RAM cost.
    # On a split with a time axis, fit the recency-weighted model only. Uniform weighting asks what the model
    # would look like if every row mattered equally, which a temporal split has already answered -- and fitting
    # both doubles the wall time. Set False to keep the uniform fit alongside.
    temporal_recency_only_weighting: bool = True
    auto_drop_distribution_analyzer_candidates: bool = True
    """When True (default), drop columns the feature_distribution_analyzer
    flagged as NaN-heavy (>=nan_fraction_threshold) or low-variance from
    train/val/test before Phase 3 pipeline fit. Set False to preserve the
    legacy diagnostic-only behaviour (columns stay; only metadata records
    the recommendation)."""

    auto_drop_near_duplicate_threshold: float = 0.999
    """When the feature_distribution_analyzer's redundant-pair detector
    finds a numeric pair with |Pearson corr| >= this threshold on the train
    frame (sampled to ``_REDUNDANT_SAMPLE_MAX_ROWS``), one of the two columns
    is auto-dropped. Default 0.999 targets EXACT duplicates only -- below
    that, redundancy can carry asymmetric information (different finite
    masks, different NaN handling, leverage on out-of-distribution rows).
    Set >1.0 to disable. The kept column is the one alphabetically smaller
    so the choice is reproducible across runs."""

    # Extreme-AR + group-aware skip for UNBOUNDED-OUTPUT models. When set,
    # skips fitting the models listed in ``extreme_ar_group_aware_skip_models``
    # on targets where lag1_corr >= mlp_extreme_ar_threshold AND the split is
    # group-aware. Default FALSE (opt-in), by the project owner's decision: turning the model off is not the fix -
    # the framework is to make it work on this regime, and the damage meanwhile is bounded by the TTR predict clip and
    # the ensemble's dummy-floor gate (pinned by tests/training/neural/test_mlp_extreme_ar_protection.py).
    #
    # The case for skipping, kept for whoever revisits it: on this regime an unbounded-output model
    # (MLP / linear) trained on the ABSOLUTE target catastrophically
    # extrapolates on unseen test groups (observed: MLP TEST R2=-35,
    # RMSE 3928 vs lag-baseline 13.5; the pre-tanh activations saturate on
    # shifted-group features so predictions collapse to the train-range
    # extremes). The model is then ALWAYS dropped by the ensemble quality
    # gate anyway -- so training it just burns wall-time + RAM + a multi-GB
    # checkpoint for a result that never reaches the blend. Setting this to True is the pragmatic workaround until
    # a substantive fix lands.
    #
    # Criteria for what to gate (``extreme_ar_group_aware_skip_models``):
    # this is a COST optimisation, gated on EMPIRICAL collapse, NOT on the
    # architectural "bounded vs unbounded output" distinction (linear models
    # are unbounded too yet behave fine here -- see below). The real
    # correctness backstop is the ensemble quality gate, which drops members
    # by MEASURED performance regardless of model type.
    #
    # What collapses on a group-aware split + lag1~1.0 RAW target:
    #   * NEURAL nets (dense "mlp"/"ngb"; recurrent "lstm"/"gru"/"rnn"/
    #     "transformer"): a nonlinear body + BatchNorm + a saturating
    #     (tanh-to-train-range) output head means that under the test-group
    #     feature-distribution shift the activations saturate and the WHOLE
    #     prediction distribution collapses bimodally (observed MLP TEST
    #     R2=-35, pred_std=551% of target). They are also the most expensive
    #     members (Lightning fit + GB-scale checkpoint). Known-bad + costly
    #     + always dropped by the gate => skip the fit by default.
    # What does NOT collapse (so NOT gated):
    #   * LINEAR family (Ridge/Lasso/...): also unbounded output, but an
    #     L2-bounded LINEAR map of near-identity AR features just predicts
    #     ~= lag(target) and degrades GRACEFULLY -- good RMSE (Ridge 13.9 vs
    #     lag-baseline 13.5), only a few tail rows drift (caught by the
    #     prediction-envelope clip), and it is frequently useful in the
    #     blend. Add "linear" to the list only if a run shows it collapsing.
    #   * TREE boosters (cb/xgb/lgb/hgb): bounded by training leaf values,
    #     cannot predict outside the train target range at all.
    # Defaulting to the whole neural family means enabling an RNN/LSTM later
    # is protected automatically without re-reading this comment.
    #
    # IMPORTANT: the skip fires only on the RAW/absolute target. Composite
    # targets (diff / linres / residual) bound the variance and are exactly
    # where these models belong -- they are NEVER skipped (the per-target
    # body guards on is_composite_target_name before applying the skip).
    #
    # Backstops that still ship regardless of this skip:
    #   * ``_TTRWithEvalSetScaling.predict`` / prediction-envelope clip
    #     bound y_hat to [y_train_min - 3*std, y_train_max + 3*std].
    #   * Ensemble quality gate drops any member whose MAE exceeds 5x the
    #     member-median, so a bad model never poisons the final ensemble.
    # Substantive fix paths (orthogonal to this knob):
    #   * Residual-target neural net (composite diff/linres bound variance).
    #   * Drop per-group aggregate features from the neural input set.
    mlp_extreme_ar_group_aware_skip: bool = False
    extreme_ar_group_aware_skip_models: tuple = (
        "mlp",
        "ngb",
        "lstm",
        "gru",
        "rnn",
        "transformer",
    )
    mlp_extreme_ar_threshold: float = 0.99

    # PipelineCache byte budget as a FRACTION of TOTAL host RAM. The cache
    # holds transformed train/val/test frames per (imputer, scaler, encoder,
    # tier) variant (each ~7-10 GB on a 4M x 470 frame); the budget is also
    # clamped to currently-available RAM minus a 4 GB floor so it never
    # starves the in-flight model + transform allocations. A fraction of
    # TOTAL is host-predictable (unlike the old "available - 8 GB" which
    # drifted up to 64 GB and contributed to an OOM at 174 GB when training
    # itself used 100 GB+). Exported to MLFRAME_PIPELINE_CACHE_RAM_FRACTION
    # during config setup; an explicit MLFRAME_PIPELINE_CACHE_BYTES_LIMIT /
    # MLFRAME_PIPELINE_CACHE_RAM_FRACTION env still wins.
    pipeline_cache_ram_budget_fraction: float = 0.15

    # Drop per-group AGGREGATE features from the MLP's view of
    # X. Pattern matches columns like
    # ``group_<feature>_mean`` / ``group_<feature>_std`` / ``group_*_(mean|std|min|max)``:
    # these encode the train-only group mean of some other feature and
    # are CONSTANT within a group. On an unseen-group test row the
    # value is necessarily extrapolated (the test group never appears
    # in the train aggregate) and the MLP, which composes to a near-
    # affine map on whitened inputs, picks up the resulting train-vs-
    # test direction as the dominant signal -> catastrophic rank
    # inversion on unseen groups.
    # TREE models still see these features (they handle the OOD
    # categorical signal via leaves, not via affine slope). Only the
    # MLP fit-path drops them. Default False (opt-in): enable when the
    # calling project ships per-group aggregate columns matching the
    # pattern; benign no-op otherwise.
    mlp_drop_per_group_constants: bool = False
    # Regex pattern. Match is case-INSENSITIVE on column names. Default
    # captures a generic ``group_*_<reducer>`` naming; tweak for the
    # calling project's aggregate convention (e.g. ``well_.*_(mean|std)``
    # or ``rig_.*_(mean|std)``).
    mlp_drop_per_group_constants_pattern: str = r"^group_.*_(mean|std|min|max)$"

    # L2 weight-decay auto-bump for MLP on extreme-AR + group-aware
    # regimes (Fix 3). When the trigger fires
    # (lag1_corr_per_group >= mlp_extreme_ar_threshold AND the active
    # split sets ``prefer_group_aware=True``), multiply the MLP
    # optimizer's ``weight_decay`` by this factor. AdamW is forced ON
    # (Adam ignores weight_decay) and weight_decay defaults are bumped
    # from 0.0 -> base * factor. Heavier L2 bounds the effective slope
    # of the MLP's affine composition, capping extrapolation magnitude
    # on unseen-group test rows.
    mlp_extreme_ar_weight_decay_factor: float = 100.0
    # Base weight_decay when bumping. The default (1e-4) * factor=100
    # produces 1e-2 -- the upper end of "moderate" L2 for tabular
    # MLPs. Override for very high-noise regimes.
    mlp_extreme_ar_weight_decay_base: float = 1e-4


class MultilabelDispatchConfig(InertFieldsWarningMixin, BaseConfig):
    """Configuration for multilabel-classification dispatch.

    Bundles every multilabel-only knob so per-strategy code only sees one
    parameter (instead of an exploding ``_maybe_wrap_multilabel(...)``
    signature) and so adding a new strategy choice (e.g. ``stacking``)
    doesn't require touching every dispatch site.

    Only consulted when ``target_type == MULTILABEL_CLASSIFICATION``.

    Strategy choices
    ----------------
    auto      : let the strategy pick -- CatBoost uses native MultiLogloss,
                everyone else uses ``MultiOutputClassifier(estimator)`` (OvR)
    wrapper   : force ``MultiOutputClassifier(estimator)`` even on CB
                (degrades CB native to OvR -- useful for A/B vs native)
    chain     : ``_ChainEnsemble`` of ``n_chains`` random-ordered
                ``ClassifierChain(estimator, cv=cv)`` instances; averages
                ``predict_proba`` outputs. Empirically +2-5% Jaccard on
                correlated labels (sklearn ``plot_classifier_chain_yeast``).
    native    : assert strategy supports native multilabel; raise if not.
                For users who explicitly want CB MultiLogloss and want to
                fail loud if mis-configured.
    """

    strategy: Literal["auto", "wrapper", "chain", "native"] = "auto"
    # n_chains>=1: 0 builds an empty _ChainEnsemble that averages nothing.
    n_chains: int = Field(default=3, ge=1)
    chain_order_strategy: Literal["random", "by_frequency", "user"] = "random"
    chain_order_user: Optional[List[List[int]]] = None  # one ordering per chain
    chain_seeds: Optional[List[int]] = None
    # None = no cross-val of chain features; when set sklearn needs cv>=2.
    cv: Optional[int] = Field(default=5, ge=2)  # ClassifierChain.cv
    per_label_thresholds: Optional[List[float]] = None  # decision-rule thresholds
    wrapper_n_jobs: Union[int, str] = "auto"  # MultiOutputClassifier n_jobs
    allow_uncalibrated_multi: bool = False  # downgrade post-hoc calib skip from raise to warn
    # Session-2: opt-in for native XGB multilabel (multi_strategy=
    # 'multi_output_tree' + objective='binary:logistic'). XGB 3.x ships this
    # as experimental -- vector-output trees share structure across labels
    # (smaller model, integrated GPU/SHAP, faster inference). Marked WIP
    # by upstream until v3.1; default False uses MultiOutputClassifier
    # wrapper. Set True to opt in (only takes effect with strategy='native'
    # or 'auto' + XGBoostStrategy with the flag set). Combined with
    # XGBoostStrategy.supports_native_multilabel which is gated on this
    # flag at runtime.
    force_native_xgb_multilabel: bool = False

    @model_validator(mode="after")
    def _check_chain_strategy_invariants(self):
        """``chain_order_strategy="user"`` needs ``chain_order_user``: without it ClassifierChain silently fell back to a default ordering and the hand-crafted order was ignored."""
        if self.chain_order_strategy == "user":
            if self.chain_order_user is None:
                raise ValueError(
                    "MultilabelDispatchConfig: chain_order_strategy='user' but "
                    "chain_order_user is None. Either supply chain_order_user=[[...], ...] "
                    "with one ordering per chain, or pick chain_order_strategy='random' / "
                    "'by_frequency'."
                )
            if len(self.chain_order_user) != self.n_chains:
                raise ValueError(
                    f"MultilabelDispatchConfig: chain_order_user has {len(self.chain_order_user)} " f"orderings but n_chains={self.n_chains}. Sizes must match."
                )
        if self.strategy == "chain" and self.chain_seeds is not None and len(self.chain_seeds) != self.n_chains:
            raise ValueError(
                f"MultilabelDispatchConfig: chain_seeds has {len(self.chain_seeds)} seeds but n_chains={self.n_chains}. Sizes must match (audit 40-F7)."
            )
        return self


class LearningToRankConfig(BaseConfig):
    """Configuration for ``LEARNING_TO_RANK`` target dispatch.

    Holds knobs that are LTR-only so per-strategy ranking code sees one
    parameter (mirrors ``MultilabelDispatchConfig`` for multilabel).

    Library defaults verified empirically on the installed stack
    (CatBoost 1.2.10, XGBoost 3.x, LightGBM 4.6.0):

    - **CB** ``YetiRankPairwise`` is the listwise default; alternatives
      via ``cb_loss_fn``: ``YetiRank``, ``QuerySoftMax``, ``PairLogit``,
      ``PairLogitPairwise``, ``StochasticRank:metric=NDCG``.
    - **XGB** ``rank:ndcg`` works on graded relevance. ``rank:map``
      requires binary y (``is_binary`` C++ check). The dispatcher
      auto-falls-back to ``rank:ndcg`` with WARN if y.max()>1 even when
      user pinned ``rank:map``.
    - **LGB** ``lambdarank`` (default) or ``rank_xendcg``.

    Ensemble: RRF default (TREC standard, scale-invariant — survives
    softmax/sigmoid/raw-score divergence across CB/XGB/LGB). Borda is a
    simpler scale-invariant alternative; ``score_mean`` requires the
    user to assert ``assume_comparable_scales=True``.
    """

    cb_loss_fn: str = "YetiRankPairwise"
    """CatBoost loss_function for the ranker. Listwise pairwise default."""

    xgb_objective: str = "rank:ndcg"
    """XGBoost objective. ``rank:map`` is rejected at fit-time when
    ``y.max() > 1`` -- use ``rank:ndcg`` for graded relevance."""

    lgb_objective: str = "lambdarank"
    """LightGBM objective. ``lambdarank`` is robust on both binary and
    graded labels; ``rank_xendcg`` is an alternative."""

    mlp_loss_fn: str = "ranknet"
    """MLPRanker loss. ``ranknet`` (default; pairwise BCE on score
    differences, Burges 2005) or ``listnet`` (listwise softmax
    cross-entropy, Cao 2007). Both handle binary + graded relevance."""

    eval_at: tuple = (1, 5, 10)
    """Cutoffs for NDCG@k / MAP@k metrics. Mirrors LightGBM ``eval_at``."""

    ensemble_method: str = "rrf"
    """Ensembling method for combining ranker scores. ``rrf`` (Reciprocal
    Rank Fusion, TREC default) is invariant to monotone score transforms
    -- safe for cross-library blends. ``borda`` per-query rank averaging.
    ``score_mean`` requires comparable scales (asserted via
    ``assume_comparable_scales``)."""

    ltr_ensemble_method: Literal["rrf", "borda"] = "rrf"
    """Typed rank-fusion choice for LTR ensembling: ``rrf`` (scale-invariant,
    TREC default) or ``borda`` (per-query rank averaging, simpler and also
    scale-invariant but underweights long lists). Distinct from
    ``ensemble_method`` because this field is restricted to the two
    rank-fusion strategies that survive cross-library score-scale divergence
    without external calibration; ``score_mean`` is intentionally excluded
    here (use ``ensemble_method=score_mean`` with ``assume_comparable_scales``
    if you have calibrated scores)."""

    @model_validator(mode="after")
    def _one_ensemble_method(self) -> "LearningToRankConfig":
        """Reject ``ensemble_method`` and ``ltr_ensemble_method`` both set explicitly to different values.

        The call site resolves them by priority (the legacy field wins when it is not the default), so a user who set
        the typed field while a shared base config pinned the legacy one got a fusion they did not ask for.
        """
        both = {"ensemble_method", "ltr_ensemble_method"} <= self.model_fields_set
        if both and self.ensemble_method != self.ltr_ensemble_method:
            raise ValueError(
                f"LearningToRankConfig: ensemble_method={self.ensemble_method!r} and ltr_ensemble_method={self.ltr_ensemble_method!r} "
                "are both set and disagree; set one of them (ensemble_method also accepts 'score_mean')."
            )
        return self

    rrf_k: int = 60
    """RRF damping constant. 60 is the TREC default. Larger ``k`` flattens
    the position weight; smaller emphasises top-1."""

    assume_comparable_scales: bool = False
    """When True, ``ensemble_method=score_mean`` is allowed without warn.
    Set this only after externally calibrating model scores onto a
    comparable scale (e.g. via Platt / isotonic per-model)."""

    autodetect_label_format: bool = True
    """When True, dispatcher inspects ``y`` at fit-time:
    ``y.max() > 1`` -> graded (force XGB to ``rank:ndcg``);
    ``y in {0,1}`` -> binary (XGB ``rank:map`` allowed). When False,
    pass user-pinned objectives through unchanged (will crash on
    mismatched format -- caller takes responsibility)."""


class QuantileRegressionConfig(InertFieldsWarningMixin, BaseConfig):
    """Configuration for ``QUANTILE_REGRESSION`` target dispatch.

    Holds quantile-regression-specific knobs: which alphas to predict,
    crossing-fix strategy, point-estimate alpha, coverage pairs for
    interval reports.

    Library support matrix (verified 2026-05-08 against installed stack
    CB 1.2.10 / XGB 3.x / LGB 4.6 / sklearn 1.7+):

    - **CatBoost** ``loss_function="MultiQuantile:alpha=0.1,0.5,0.9"``
      single fit, returns (N, K).
    - **XGBoost >=2.0** ``objective="reg:quantileerror",
      quantile_alpha=[0.1,0.5,0.9]`` single fit, returns (N, K).
    - **LightGBM** ``objective="quantile", alpha=0.5`` -- scalar only;
      multi-quantile via K independent fits stacked
      (_QuantileMultiOutputWrapper).
    - **HGB** ``loss="quantile", quantile=0.5`` -- scalar only; same
      wrapper path.
    - **Linear** ``QuantileRegressor(quantile=0.5)`` -- scalar only;
      same wrapper path. Slow on n>100K (LP solver O(n^2)).
    - **MLP / Recurrent** K-output head + summed pinball loss; single
      fit, returns (N, K).
    """

    # Accepted for back-compat, read by nothing: a non-default value warns instead of silently doing nothing.
    INERT_FIELDS: ClassVar[dict[str, str]] = {
        "point_estimate_alpha": "the point estimate is the median inside the quantile dispatch",
        "coverage_pairs": "the reporting path builds its pairs from alphas directly",
    }

    alphas: tuple = (0.1, 0.5, 0.9)
    """Quantile levels to predict. Must be sorted ascending and all
    strictly between 0 and 1. Default targets the 10/50/90 percentiles
    (80% prediction interval + median)."""

    crossing_fix: str = "sort"
    """Post-prediction crossing-fix strategy:
    - ``sort``: ``np.sort(preds, axis=1)`` -- cheap, idempotent, default
    - ``isotonic``: per-row IsotonicRegression(increasing=True) -- more
      accurate when crossings are frequent, slower
    - ``none``: leave predictions unchanged (caller handles crossings)
    No library natively enforces non-crossing; even CB MultiQuantile and
    XGB quantile_alpha=[...] can produce crossings on rare configurations.
    """

    point_estimate_alpha: float = 0.5
    """Which alpha to use as the point-prediction (for downstream
    consumers that need a single y_hat) -- default 0.5 (median). If the
    supplied value isn't present in ``alphas``, the validator silently
    snaps it to the CLOSEST alpha actually in the grid (logged at DEBUG)
    rather than raising, so callers don't need to update both fields in
    lockstep.
    """

    coverage_pairs: tuple = DEFAULT_COVERAGE_PAIRS
    """List of (alpha_low, alpha_high) pairs for interval-coverage
    reporting. Each pair must be present in ``alphas`` and lo < hi.
    Default reports the (0.1, 0.9) -> nominal-80% interval.
    """

    wrapper_n_jobs: Any = "auto"
    """Joblib n_jobs for ``_QuantileMultiOutputWrapper`` (LGB / HGB /
    Linear paths). ``"auto"`` -> ``min(K, os.cpu_count() // 2)`` to
    avoid nested-parallelism thrashing when the inner estimator has
    its own thread pool. Set to 1 to serialise."""

    @model_validator(mode="after")
    def _validate_alphas(self) -> "QuantileRegressionConfig":
        """Enforce that ``alphas`` is a non-empty, strictly-increasing, unique set of quantile levels in (0, 1), and that ``crossing_fix`` names a supported strategy."""
        alphas = self.alphas
        if not alphas:
            raise ValueError("QuantileRegressionConfig.alphas must be non-empty.")
        if any(not (0.0 < a < 1.0) for a in alphas):
            raise ValueError(f"QuantileRegressionConfig.alphas must be in (0, 1) " f"strict; got {list(alphas)}")
        if list(alphas) != sorted(alphas):
            raise ValueError(f"QuantileRegressionConfig.alphas must be sorted ascending; " f"got {list(alphas)}")
        if len(set(alphas)) != len(alphas):
            raise ValueError(f"QuantileRegressionConfig.alphas must be unique; " f"got {list(alphas)}")
        if self.crossing_fix not in ("sort", "isotonic", "none"):
            raise ValueError(f"crossing_fix must be one of sort/isotonic/none; " f"got {self.crossing_fix!r}")
        # point_estimate_alpha membership is enforced loosely (closest match)
        # so callers don't need to update both fields in lockstep.
        if self.point_estimate_alpha not in alphas:
            # Snap to the nearest grid point rather than raising -- the docstring above
            # documents this exact behaviour so a caller isn't surprised by the silent change.
            closest = min(alphas, key=lambda a: abs(a - self.point_estimate_alpha))
            logger.debug(
                "QuantileRegressionConfig.point_estimate_alpha=%s not in alphas=%s; snapping to closest %s.",
                self.point_estimate_alpha, list(alphas), closest,
            )
            object.__setattr__(self, "point_estimate_alpha", closest)
        # The field is inert (reporting derives pairs from alphas): validate only pairs the caller set explicitly, never the default.
        for lo, hi in self.coverage_pairs if "coverage_pairs" in self.model_fields_set else ():
            if lo not in alphas or hi not in alphas:
                raise ValueError(f"coverage_pair ({lo}, {hi}) not in alphas {list(alphas)}")
            if lo >= hi:
                raise ValueError(f"coverage_pair lo={lo} must be < hi={hi}")
        return self
