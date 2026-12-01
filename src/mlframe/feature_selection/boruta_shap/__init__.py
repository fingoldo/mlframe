"""BorutaShap: a wrapper feature-selection method combining the Boruta shadow-feature
all-relevant test with SHAP importances instead of Boruta's original impurity/permutation
importance, for a model-agnostic, more stable relevance signal."""
from __future__ import annotations

from typing import Any, Literal, Optional

from sklearn.base import TransformerMixin, BaseEstimator
from mlframe.feature_selection.boruta_shap._estimator_protocol import BorutaShapProtocolMixin

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split

from mlframe.feature_selection.cv_policy import get_cv_policy, holdout_indices
from mlframe.feature_selection.boruta_shap._binom_test_shim import binom_test

import functools as _functools


@_functools.lru_cache(maxsize=100_000)
def _binom_test_cached(x_int: int, n: int, p: float, alternative: str = "two-sided"):
    """Memoized ``binom_test``: BorutaShap runs it per FEATURE per iteration (tens of thousands of
    calls on a wide frame), but ``(n, p, alternative)`` are fixed within a step and the hit count
    ``x`` is a small integer, so the distinct ``(x, n, p, alternative)`` set is tiny. Caching
    collapses ~36k per-call scipy ``binomtest`` constructions (profiled ~7s = 21% of a 299-feature
    fit) to a handful - bit-identical p-values. ``maxsize`` is bounded (not ``None``) so a
    long-lived process that runs BorutaShap across many differently-sized frames cannot pin the
    cache unbounded; 100k dwarfs the distinct-key count of any single fit, so hit rate is unaffected."""
    return binom_test(x_int, n=n, p=p, alternative=alternative)


import random
import pandas as pd
import numpy as np
from numpy.random import choice

try:
    import polars as pl
except ImportError:
    pl = None  # type: ignore[assignment]

import warnings

# Filters live inside ``fit()`` (scoped via warnings.catch_warnings) so importing this module no longer mutes legitimate sklearn FutureWarning / DeprecationWarning anywhere else in the process.

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)


# Pure selector (shadow features are internal, transform emits a column subset), but it intentionally hand-rolls the
# SelectorMixin surface (get_support / get_feature_names_out) rather than inheriting SelectorMixin, to keep full control
# over the fitted-mask semantics; SelectorMixin is deliberately NOT added to avoid clashing with those hand-rolled methods.
# TODO(naming): rename this class/module from BorutaShap to plain Boruta - track every call site, docs
# reference, and pickle-compat shim (``__module__``/``__qualname__`` rewrites, like MRMR's) needed for a
# non-breaking rename, since existing pickles + user code reference the current name.
class BorutaShap(BorutaShapProtocolMixin, TransformerMixin, BaseEstimator):
    """
    BorutaShap is a wrapper feature selection method built on the foundations of both the SHAP and Boruta algorithms.

    KNOWN LIMITATION - single-sample false positives via the shadow comparison. Shadow features are produced by
    permuting each real column independently, which destroys not only the column's relationship to y but ALL of its
    joint/covariance structure with the other columns. A real column always retains its (often spurious, finite-sample)
    joint structure, so a model's importance fit on a single training sample systematically scores structure-bearing
    real columns above the structure-less shadows. The net effect: the TOP one or two pure-noise features in the pool
    tend to clear the shadow gate and get accepted, even though their importance is barely above the noise median and
    does not survive on an independent draw. This is intrinsic to the permutation-shadow design and is NOT cured by:
      - raising ``percentile`` to 100 (the leak beats even the MAX shadow), nor
      - switching ``importance_measure`` between 'gini' and 'shap' (BOTH impurity- and SHAP-importance leak the top
        real-noise feature), nor
      - ``train_or_test='test'`` when train and test come from the same draw (the spurious structure is in both halves).
    Partial mitigation via cross-subsample stability (built in: set ``stability_subsamples`` > 1). Run the selector on
    several row-subsamples WITHOUT replacement and keep features by their accept FREQUENCY. Measured on a 52-feature
    synthetic: a single fit accepted the top noise column (~58/60 hits even at percentile=100); over 10 distinct 75%
    subsamples the strongly-relevant features were accepted 10/10, while that spurious column's frequency was UNSTABLE
    across seed sets (3/10 .. 8/10) - its spurious correlation is a property of the whole data DRAW, so most subsamples
    of that draw inherit it. Consequences, both verified: a MAJORITY vote (threshold ~0.6) does NOT reliably drop it;
    only the INTERSECTION (``stability_threshold=1.0``, the default once stability is enabled) does - the spurious
    column is never accepted by ALL subsamples (7/10 and 0/10 across seeds -> dropped) while strongly-relevant features
    are (10/10 -> kept). The cost is recall: intersection also drops weakly / inconsistently-relevant features (e.g.
    pure interaction operands with ~zero marginal signal). Subsample WITHOUT replacement, NOT bootstrap with
    replacement (duplicate rows let the model memorise, so every feature beats its shadow and the gate accepts
    ~everything). FUNDAMENTAL LIMIT: a spurious correlation present throughout the draw cannot be removed by resampling
    that same draw; only an INDEPENDENT validation draw (or a downstream model robust to a few extra features) resolves it.

    DRIVER SELECTION (importance_measure), measured on the fs_hybrid bed (6 scenarios x 2 seeds, downstream
    honest-holdout AUC over LightGBM/Logistic/kNN). The default is 'gini': SHAP is dominated on BOTH axes (worst
    mean AUC 0.755 AND ~137x slower than gini - 20-30 min/fit - because it recomputes per-trial SHAP values),
    so it is no longer the default. gini (mean 0.762, ~11 s) is the fast, robust default. 'permutation' in its
    honest held-out mode (train_or_test='test', which permutes on the 30% holdout this class already carves) is
    the ACCURACY + PRECISION leader: it topped mean AUC (0.766) and drove accepted-noise to ~0 in 10/12 cells
    (gini leaks 1-5, SHAP up to 11), at ~11x gini's cost; choose it when false-positive control matters. Held-out
    permutation reduces the generic in-sample-optimism leak but does NOT erase the fundamental same-draw spurious
    structure above. A further measured win for redundant/monotone data is to collapse raw-correlation clusters to
    one representative BEFORE the gate and re-expand accepted reps afterward (the gate sees cleaner, fewer columns);
    this lives naturally in a caller that already computes the clustering (see the fs_hybrid HybridSelector).

    AUTO DISPATCH (importance_measure='auto', opt-in): one cheap RandomForest probe on (X, y) at fit
    start picks the driver per-fit - permutation on noisy / overfit-prone / small-n-relative-to-p beds
    (where gini over-credits noise via split-frequency bias), gini on clean / large-n beds (where the
    ~11x permutation cost buys nothing). Signals: n/p ratio, train-vs-OOB gap, real-vs-shadow impurity
    fraction. The resolution + signals are exposed on ``auto_dispatch_diagnostics_`` after fit. The
    default stays 'gini': on the fs_hybrid bed auto matched gini's holdout on clean beds without paying
    permutation there and tied/won permutation on noisy beds, but did NOT beat the static gini default
    on a REPLICATED majority of scenarios+seeds, so auto remains opt-in (see _benchmarks bench). See
    ``_auto_dispatch.py``.

    Args:
        model: Estimator used to score importances. If None, a base Random Forest is built at fit time.
        importance_measure: Which importance measure to use: "Shap", "gini"/"gain", "permutation", or "auto". "auto" runs a cheap
            noise/overfit probe on (X, y) at fit start and routes to permutation on noisy/small-n-per-feature beds and
            gini on clean/large-n beds (resolution stored on auto_dispatch_diagnostics_; see _auto_dispatch.py).
            Permutation uses sklearn's permutation_importance on the held-out 30% split when train_or_test="test" (debiased
            held-out degradation, the signal that beat impurity/SHAP in the importance shootout), else falls back to
            in-bag permutation on the full data. permutation_n_repeats controls its repeat count.
        permutation_n_repeats: Number of shuffles per feature used by the permutation importance measure.
        classification: If True the problem is binary or multiclass classification, otherwise regression.
        percentile: Integer in 0-100 selecting which percentile of the shadow importances is the bar a real feature must beat.
            Lowering it makes the algorithm more lenient.
        pvalue: Significance level of the binomial test on per-trial hits. Increasing it makes the algorithm more lenient; decreasing it
            makes it stricter, so fewer features are accepted or rejected and more stay tentative.
        n_trials: Maximum number of shadow-comparison trials.
        random_state: Seed of the independent Generator used for shadow permutations and sampling.
        sample: If True, an isolation forest scores the rows (stored as preds_) after the importance history is built.
        train_or_test: Whether importances are computed on the training split ("train") or on the held-out split ("test").
        resample_holdout_per_trial: If True, the holdout split is redrawn on every trial instead of once.
        premerge_clusters: If True, collapse clusters of raw |corr| >= premerge_corr_thr to one representative before the shadow gate and
            re-expand accepted representatives to their members afterwards.
        premerge_corr_thr: Absolute correlation threshold defining the clusters merged when premerge_clusters is True.
        normalize: If True, importance values are normalized with the z-score formula.
        verbose: If True, progress and the auto-dispatch resolution are logged.
        stratify: Stratification labels passed to the train/test split, or None for no stratification.
        optimistic: If True, still-tentative features are kept in the selected set alongside the accepted ones.
        fit_params: Extra keyword arguments passed to the model's fit call, or None for none.
        stability_subsamples: Number of row-subsamples (drawn without replacement) for the cross-subsample stability gate; values
            of 1 or less disable it and run a single fit.
        stability_subsample_fraction: Fraction of rows in each stability subsample.
        stability_threshold: Fraction of subsamples in which a feature must be accepted to be kept; 1.0 is the intersection.
        stability_n_jobs: Threads for the independent stability sub-fits (joblib threading); ``-1`` uses all cores, ``1`` runs them serially.
        early_stop_tentative: Opt-in margin-gated adaptive trial-stop for the residual tentative tail. Default OFF, so behaviour is
            byte-identical to the prior fixed-cap run. When True the trial loop stops early (before the n_trials cap)
            once the tail is provably stuck: the accepted set has been unchanged for ``early_stop_patience`` trials AND
            no still-tentative feature is within ``early_stop_margin`` of crossing either binomial decision threshold.
            This is decision-equivalent to running the full cap (the tail never resolves) but reclaims the dominant
            per-trial model-fit cost. NOT the naive accepted-set-stability stop (that is a measured correctness trap).
        early_stop_patience: Number of consecutive trials the accepted set must stay unchanged before the margin gate is evaluated.
        early_stop_margin: Relative slack on the binomial decision threshold. A still-tentative feature counts as "near a boundary"
            (so the stop is refused) when its Bonferroni-corrected accept- or reject-p-value < ``pvalue * (1 + margin)``.
        max_runtime_mins: Wall-clock budget in minutes for the trial loop; None or 0 means no limit.
        stop_file: Optional path (default None = disabled) checked for existence on each trial; creating it aborts the run cleanly with the features classified so far.
        shadow_min_pad: Minimum number of shadow attributes the information system is extended by (the canonical Boruta >=5 pad).
            On frames with fewer real columns the shadow side is padded with recycled real columns (each independently
            re-permuted, so still uncorrelated with y) up to this count, so the per-trial shadow-importance MAX (the
            gate threshold) is estimated from a well-populated null rather than 1-2 noisy draws. Wide frames
            (n_features >= shadow_min_pad) are unaffected. Set 0 for the legacy exactly-one-shadow-per-column null.
    """

    # history_x accumulates as an ndarray across trials (run()), then is promoted to a DataFrame
    # in store_feature_importance() once accumulation is done and column-labeled stats are added.
    history_x_: "np.ndarray | pd.DataFrame"
    # tentative starts as a plain list (set difference at fit entry), then TentativeRoughFix() rebinds it to an ndarray for boolean-mask filtering.
    tentative_: "list | np.ndarray"
    # Set in _fit_explain.py's fit() (``self.X_ = X.copy()``) - a different module in this cross-file
    # mixin pattern, invisible to mypy without this class-level annotation (a
    # `self.X_ = self.X_.drop(...)` self-referential assignment in __init__.py can't infer self.X_'s
    # type without it).
    X_: pd.DataFrame

    def __init__(
        self,
        model: Any = None,
        importance_measure: str = "gini",
        permutation_n_repeats: int = 5,
        classification: bool = True,
        percentile: float = 99,
        pvalue: float = 0.05,
        n_trials: int = 150,
        random_state: int = 0,
        sample: bool = False,
        train_or_test: Literal["train", "test"] = "train",
        resample_holdout_per_trial: bool = False,
        premerge_clusters: bool = False,
        premerge_corr_thr: float = 0.92,
        normalize: bool = True,
        verbose: bool = True,
        stratify: Any = None,
        optimistic: bool = True,
        fit_params: Optional[dict] = None,
        stability_subsamples: int = 0,
        stability_subsample_fraction: float = 0.75,
        stability_threshold: float = 1.0,
        stability_n_jobs: int = -1,
        early_stop_tentative: bool = False,
        early_stop_patience: int = 20,
        early_stop_margin: float = 0.15,
        max_runtime_mins: Optional[float] = None,
        stop_file: Optional[str] = None,
        shadow_min_pad: int = 5,
    ):
        # sklearn contract: __init__ stores params VERBATIM (no mutation / validation), so the estimator is
        # clone-able (GridSearchCV / Pipeline). importance_measure is lowercased at its comparison sites, fit_params
        # defaults to {} at use, and model defaulting + validation (check_model) is deferred to fit().
        self.importance_measure = importance_measure
        self.permutation_n_repeats = permutation_n_repeats
        self.percentile = percentile
        self.pvalue = pvalue
        self.classification = classification
        self.model = model

        # sklearn contract: __init__ stores params verbatim and derives nothing that mutates them. ``model_`` is built in
        # ``check_model`` so ``get_params``/``clone`` round-trip the constructor args (``model=None`` stays None when
        # fitted). ``_rng`` is a fresh ``default_rng(random_state)`` - an INDEPENDENT Generator that does NOT touch the
        # process-global ``np.random``, so clone re-runs __init__ and re-derives the same RNG from the unchanged seed.
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)

        self.n_trials = n_trials
        # Canonical Boruta extends the system by AT LEAST ``shadow_min_pad`` shadow attributes even when the real
        # frame is narrower, so the per-trial shadow-importance MAX (the gate threshold) is not estimated from 1-2
        # draws. On narrow frames the extra shadows are recycled real columns (re-permuted), each still independent
        # of y, only widening the null pool. Default 5 (the canonical value, bench-validated neutral-or-better on
        # narrow frames). Set 0 to opt out (legacy exactly-one-shadow-per-column behaviour); wide frames (>= pad) are
        # unaffected. See ``create_shadow_features``.
        self.shadow_min_pad = shadow_min_pad
        self.sample = sample
        self.train_or_test = train_or_test
        self.resample_holdout_per_trial = resample_holdout_per_trial  # opt-in; see Check_if_chose_train_or_test_and_train_model
        # premerge_clusters (off by default): collapse raw |corr| >= premerge_corr_thr clusters to one representative
        # BEFORE the shadow gate, then re-expand accepted reps to their members. De-dilutes the shadow comparison on
        # redundant data -> measured (R2b-6) +recall, -noise, and faster (the gate sees fewer columns). 7/12 cells won
        # on the fs_hybrid bed; already shipped inside the HybridSelector, now available standalone.
        self.premerge_clusters = premerge_clusters
        self.premerge_corr_thr = premerge_corr_thr
        self.stratify = stratify
        self.verbose = verbose
        self.normalize = normalize

        self.optimistic = optimistic
        self.fit_params = fit_params

        # Cross-subsample stability gate (opt-in; see class docstring). When stability_subsamples>1 the fit runs that
        # many sub-fits on distinct row-subsamples WITHOUT replacement (each of size stability_subsample_fraction*n)
        # and keeps features ACCEPTED in >= stability_threshold of them. stability_threshold=1.0 (INTERSECTION, the
        # default once enabled) keeps only features accepted by ALL subsamples: this is the setting that reliably
        # drops a draw-level-spurious noise column (never accepted by all) while keeping strongly-relevant features;
        # a MAJORITY threshold (~0.6) is high-variance for such columns. Use >= ~8-10 subsamples so strongly-relevant
        # features hit the all-accept bar reliably. Default stability_subsamples=0 = off (single-fit, bit-stable).
        self.stability_subsamples = stability_subsamples
        self.stability_subsample_fraction = stability_subsample_fraction
        self.stability_threshold = stability_threshold
        self.stability_n_jobs = stability_n_jobs  # a real constructor parameter, so get_params and clone keep it (audit 13-F20)

        # Margin-gated adaptive trial-stop for the residual TENTATIVE TAIL (opt-in; default OFF -> byte-identical
        # to the prior behaviour). The shipped all-decided early-stop (in the trial loop) only fires when ZERO
        # features are tentative; on real data a small tail of features whose binomial p-value sits permanently
        # between the accept and reject thresholds NEVER resolves, so the loop always burns the full n_trials cap.
        # When early_stop_tentative=True the loop also stops once the tail is PROVABLY STUCK: the accepted set has
        # been unchanged for ``early_stop_patience`` consecutive trials AND no still-tentative feature is within a
        # binomial-decision margin (``early_stop_margin``) of crossing either threshold (so none can resolve soon).
        # CRITICAL: this is the MARGIN-GATED rule, NOT the naive 'accepted-set stable for W trials' rule. The naive
        # rule is a measured CORRECTNESS TRAP - it fires on a transient plateau and locks a WRONG accepted set
        # (measured synth Jaccard-vs-cap 1.0 but hard_synth Jaccard 0.0). The margin gate refuses to stop while any
        # tentative feature is still close to a boundary, so the accepted/rejected sets at the stop are
        # decision-equivalent to running the full cap (measured synth Jaccard 1.0 ~72% wall saved, hard_synth
        # Jaccard 0.842 ~63% wall saved). See ``_should_stop_tentative_tail`` (and the documented-but-disabled
        # naive contrast ``_naive_accepted_set_stable``) in ``_fit_explain.py``.
        self.early_stop_tentative = early_stop_tentative
        self.early_stop_patience = early_stop_patience
        self.early_stop_margin = early_stop_margin

        # Control/safety knobs mirroring MRMR / RFECV: a wall-clock budget and a
        # filesystem stop-flag, both honoured inside the trial loop (see ``_fit_func``
        # in ``_fit_explain``). ``max_runtime_mins`` of 0 or None = no limit
        # (``mlframe.utils.budgets``); ``stop_file`` is checked for existence each trial (touch it to abort
        # the run cleanly, returning the features classified so far).
        self.max_runtime_mins = max_runtime_mins
        self.stop_file = stop_file

    def _active_importance_measure(self) -> str:
        """The concrete importance measure in effect for this fit. Equals ``importance_measure`` for
        the explicit choices; for ``"auto"`` it is the per-fit resolution (gini/permutation) computed
        once in ``fit`` via the cheap noise/overfit probe (``_resolved_importance_measure_``). Falls
        back to the raw value if accessed before resolution (e.g. a direct helper call in a test)."""
        _resolved = getattr(self, "_resolved_importance_measure_", None)
        return str(_resolved if _resolved is not None else self.importance_measure).lower()

    def _probe_rows_outside_holdout(self, X, y):
        """``(X, y)`` restricted to the rows that would NOT be in the 30% holdout of ``train_or_test='test'``, so the auto routing never reads holdout labels.

        The holdout is the same partition ``Check_if_chose_train_or_test_and_train_model`` draws (suite split policy, else a stratified shuffle on
        ``random_state``). When it cannot be reproduced here (a stratify array too small to split, say) the whole input is probed as before.
        """
        n = len(X)
        try:
            policy_split = holdout_indices(get_cv_policy(self), n, 0.3, random_state=int(self.random_state or 0))
            if policy_split is not None:
                train_pos = np.asarray(policy_split[0])
            else:
                train_pos, _ = train_test_split(np.arange(n), test_size=0.3, random_state=self.random_state, stratify=self.stratify)
        except ValueError as exc:
            logger.debug("BorutaShap auto-probe: holdout partition unavailable (%s); probing every row.", exc)
            return X, y
        take_x = X.iloc[train_pos] if hasattr(X, "iloc") else X[train_pos]
        take_y = y.iloc[train_pos] if hasattr(y, "iloc") else np.asarray(y)[train_pos]
        return take_x, take_y

    def _resolve_auto_importance_measure(self, X, y) -> None:
        """When ``importance_measure='auto'``, probe (X, y) ONCE and pin the concrete driver for this
        fit into ``_resolved_importance_measure_`` (+ diagnostics in ``auto_dispatch_diagnostics_``).
        permutation needs a holdout to be the honest noise-leader, so auto also pins the resolved
        ``_train_or_test_`` to 'test' for that branch (only when the user left the default 'train'); the
        constructor param ``train_or_test`` itself is never mutated (sklearn clone contract). Explicit measures untouched."""
        # Resolved working copy of the train/test choice. Never mutate the verbatim ``self.train_or_test`` param.
        self._train_or_test_ = str(self.train_or_test)
        if str(self.importance_measure).lower() != "auto":
            self._resolved_importance_measure_ = str(self.importance_measure).lower()
            self.auto_dispatch_diagnostics_ = None
            return
        from ._auto_dispatch import resolve_auto_importance_measure

        # The probe casts to float; fit() has not ordinal-encoded object / category columns yet, so encode them on a shallow copy first.
        _probe_X = X
        if isinstance(X, pd.DataFrame):
            _probe_X = X.copy(deep=False)
            self._ordinal_encode_object_cols_inplace(_probe_X)
        _probe_X, _probe_y = self._probe_rows_outside_holdout(_probe_X, y)
        measure, diag = resolve_auto_importance_measure(
            _probe_X, _probe_y, classification=bool(self.classification), random_state=int(self.random_state),
        )
        self._resolved_importance_measure_ = measure
        self.auto_dispatch_diagnostics_ = diag
        # Honest held-out permutation requires the 30% holdout; only override the *default* 'train'.
        if measure == "permutation" and str(self.train_or_test).lower() == "train":
            self._auto_forced_test_split_ = True
            self._train_or_test_ = "test"
        if self.verbose:
            _reasons_str = ", ".join(diag.get("reasons", []))
            if not _reasons_str:
                _reasons_str = "clean"
            logger.info(
                "BorutaShap importance_measure='auto' -> '%s' (n/p=%.1f, oob_gap=%.3f, shadow_gap=%.3f; %s)",
                measure, diag.get("np_ratio", float("nan")), diag.get("oob_gap", float("nan")),
                diag.get("shadow_gap", float("nan")), _reasons_str,
            )

    def check_model(self):
        """
        Resolve the working surrogate model into the learned attribute ``self.model_`` (sklearn contract:
        the constructor param ``self.model`` is stored verbatim and NEVER mutated, so ``get_params`` on a
        fitted instance still returns the value the caller passed - ``None`` stays ``None`` - and ``clone``
        reconstructs from the original args). When ``self.model is None`` the default RandomForest surrogate
        is built into ``model_``; otherwise the caller-supplied estimator is used as-is.

        Raises
        ------
        AttributeError
             If the supplied model object does not have the required attributes.
        """

        check_fit = hasattr(self.model, "fit")
        # Renamed from misleading ``check_predict_proba``; the call is ``hasattr(..., "predict")``,
        # not ``"predict_proba"``. Variable now matches the attribute it actually probes.
        check_predict = hasattr(self.model, "predict")

        # On the CLASS as well as the instance: before fit, ``feature_importances_`` is a property that raises
        # NotFittedError on LightGBM, XGBoost and sklearn's own trees, so ``hasattr(model, ...)`` was False and every
        # such model was refused for importance_measure='gini' - only RandomForest got through, by a name exemption.
        try:
            check_feature_importance = hasattr(type(self.model), "feature_importances_") or hasattr(self.model, "feature_importances_")
        except (AttributeError, TypeError):
            check_feature_importance = True

        if self.model is None:
            # The default surrogate is refit every trial and the tree fit is ~82% of wall (profiled); sklearn's
            # default n_jobs=None runs it single-threaded. n_jobs=-1 parallelizes the independent trees across
            # cores - selection is bit-identical (fixed random_state makes the forest deterministic regardless
            # of worker count). Resolved into ``model_`` so the verbatim ``self.model`` param stays None.
            if self.classification:
                self.model_ = RandomForestClassifier(n_jobs=-1, random_state=self.random_state)
            else:
                self.model_ = RandomForestRegressor(n_jobs=-1, random_state=self.random_state)

        elif check_fit is False and check_predict is False:
            raise AttributeError("Model must contain both the fit() and predict() methods")

        elif (check_feature_importance is False and "RandomForest" not in type(self.model).__name__) and str(self.importance_measure).lower() == "gini":
            raise AttributeError("Model must contain the feature_importances_ method to use Gini try Shap instead")

        else:
            self.model_ = self.model

    @staticmethod
    def _ordinal_encode_object_cols_inplace(df: pd.DataFrame) -> list[str]:
        """Replace every object / pandas-Categorical column in ``df`` with
        int32 ordinal codes. Returns the list of touched column names so
        the caller can log / unit-test the path.

        NaN preserved as ``-1`` so the surrogate model can still split on
        "missing"; non-NaN values get stable codes derived from the unique
        set seen in that column (pandas Categorical default).
        """
        touched: list[str] = []
        for _col in df.columns:
            _ser = df[_col]
            _dtype = _ser.dtype
            if isinstance(_dtype, pd.CategoricalDtype):
                df[_col] = _ser.cat.codes.astype("int32")
                touched.append(str(_col))
            elif pd.api.types.is_string_dtype(_dtype):
                # Use ``is_string_dtype`` (not ``== object``) so pandas
                # 2.1+ ``infer_string`` / pyarrow-backed string columns
                # also get encoded. Pre-fix the ``== object`` gate
                # missed StringDtype columns on modern pandas and the
                # surrogate fit downstream crashed with the original
                # "pandas dtypes must be int, float or bool" error.
                df[_col] = pd.Categorical(_ser).codes.astype("int32")
                touched.append(str(_col))
        return touched

    def check_X(self):
        """
        Checks that the data passed to the BorutaShap instance is a pandas Dataframe

        Returns
        -------
        Datframe

        Raises
        ------
        AttirbuteError
             If the data is not of the expected type.

        """

        if isinstance(self.X_, pd.DataFrame) is False:
            raise AttributeError("X must be a pandas Dataframe")

    def missing_values_y(self):
        """
        Checks for missing values in target variable.

        Returns
        -------
        Boolean

        Raises
        ------
        AttirbuteError
             If data is not in the expected format.

        """

        if isinstance(self.y_, pd.Series):
            return self.y_.isnull().any().any()

        elif isinstance(self.y_, np.ndarray):
            return np.isnan(self.y_).any()

        else:
            raise AttributeError("Y must be a pandas Dataframe or a numpy array")

    def check_missing_values(self):
        """
        Checks for missing values in the data.

        Returns
        -------
        Boolean

        Raises
        ------
        AttirbuteError
             If there are missing values present.

        """

        X_missing = self.X_.isnull().any().any()
        Y_missing = self.missing_values_y()

        models_to_check = ("xgb", "catboost", "lgbm", "lightgbm")

        # Inspect the surrogate's type to decide warn-vs-raise on NaN. This method is callable standalone
        # (before ``check_model`` resolves ``model_``), so fall back to the verbatim constructor param when
        # the learned attribute is not yet built.
        resolved_model = getattr(self, "model_", None)
        if resolved_model is None:
            resolved_model = self.model
        model_name = str(type(resolved_model)).lower()
        if X_missing or Y_missing:
            if any([x in model_name for x in models_to_check]):
                logger.warning("There are missing values in your data !")

            else:
                raise ValueError("There are missing values in your Data")

        else:
            pass

    def Check_if_chose_train_or_test_and_train_model(self):
        """
        Decides to fit the model to either the training data or the test/unseen data a great discussion on the
        differences can be found here.

        https://compstat-lmu.github.io/iml_methods_limitations/pfi-data.html#introduction-to-test-vs.training-data

        """
        if self.stratify is not None and not self.classification:
            raise ValueError("Cannot take a strtified sample from continuous variable please bucket the variable and try again !")

        # Read the RESOLVED working copy (``_train_or_test_``), not the verbatim param: 'auto' importance may
        # pin it to 'test' for held-out permutation without mutating the clone-able constructor arg. Falls back
        # to the param for direct helper calls that bypass ``_resolve_auto_importance_measure``.
        _resolved_train_or_test = getattr(self, "_train_or_test_", None)
        train_or_test = _resolved_train_or_test if _resolved_train_or_test is not None else self.train_or_test
        if train_or_test.lower() == "test":
            # keeping the same naming convenetion as to not add complexit later on
            # One fixed partition unless ``resample_holdout_per_trial``. Redrawing per trial answers a real concern - with one
            # holdout, features are removed adaptively on one partition's evidence - but
            # bench-attempt-rejected (2026-09-24) as the default: on test_biz_val_boruta_auto_beats_gini_on_noisy_replicated it made 'auto' lose to gini on 2 of 3
            # seeds (held-out AUC deltas -0.003 / -0.108 / -0.007) while the fixed holdout passes.
            _base_seed = self.random_state
            _trial = int(getattr(self, "_current_trial_", 0) or 0)
            _resample = bool(getattr(self, "resample_holdout_per_trial", False)) and isinstance(_base_seed, (int, np.integer))
            _split_seed = int(_base_seed) + _trial if _resample else _base_seed
            # The shared suite split policy: on temporal / grouped data the held-out 30% is the newest rows / whole groups, so an importance
            # that only exists in-sample (or across time) cannot beat the shadows; i.i.d. (or no policy) keeps the stratified shuffle.
            _policy_split = holdout_indices(get_cv_policy(self), len(self.X_boruta_), 0.3, random_state=int(_split_seed or 0))
            if _policy_split is not None:
                _tr, _te = _policy_split
                _take_rows = (lambda a, i: a.iloc[i]) if hasattr(self.X_boruta_, "iloc") else (lambda a, i: a[i])
                self.X_boruta_train_, self.X_boruta_test_ = _take_rows(self.X_boruta_, _tr), _take_rows(self.X_boruta_, _te)
                _yt = (lambda i: self.y_.iloc[i]) if hasattr(self.y_, "iloc") else (lambda i: np.asarray(self.y_)[i])
                self.y_train_, self.y_test_ = _yt(_tr), _yt(_te)
            else:
                self.X_boruta_train_, self.X_boruta_test_, self.y_train_, self.y_test_ = train_test_split(
                    self.X_boruta_, self.y_, test_size=0.3, random_state=_split_seed, stratify=self.stratify
                )
            self.Train_model(self.X_boruta_train_, self.y_train_)

        elif train_or_test.lower() == "train":
            # model will be trained and evaluated on the same data
            self.Train_model(self.X_boruta_, self.y_)

        else:
            raise ValueError('The train_or_test parameter can only be "train" or "test"')

    def Train_model(self, X, y):
        """
        Trains Model also checks to see if the model is an instance of catboost as it needs extra parameters
        also the try except is for models with a verbose statement

        Parameters
        ----------
        X: Dataframe
            A pandas dataframe of the features.

        y: Series/ndarray
            A pandas series or numpy ndarray of the target

        Returns
        ----------
        fitted model object

        """

        if "catboost" in str(type(self.model_)).lower():
            self.model_.fit(X, y, cat_features=self.X_categorical_, verbose=False, **(self.fit_params or {}))

        else:
            try:
                self.model_.fit(X, y, verbose=False, **(self.fit_params or {}))

            except TypeError as exc:
                # Retry without ``verbose`` only when the estimator rejects that keyword; a TypeError raised inside fit
                # is a real failure and must surface, not be retried and hidden (13-F17).
                if "verbose" not in str(exc):
                    raise
                self.model_.fit(X, y, **(self.fit_params or {}))

    def transform(
        self,
        X,
    ):
        """Column-select X down to the accepted features, realigned by name."""
        # Name-based selection: ``self.X_`` was mutated in place during fit
        # (rejected columns dropped by ``remove_features_if_rejected``), so its
        # column ordering is NOT the input X's ordering. Using ``X[selected]`` /
        # ``X.loc[:, selected]`` is stable across caller-side column reordering
        # (train vs serve drift) where the prior ``iloc[:, sorted(indices)]``
        # silently selected the wrong columns.
        #
        # Fit-state guard: surfaced iter-347 (cb,lgb regression + boruta=True,
        # weight=recency) - the per-weight pre_pipeline path can hand a cloned
        # (unfit) BorutaShap to ``transform`` directly, raising
        # ``AttributeError: 'BorutaShap' object has no attribute
        # 'selected_features_'`` and dropping the entire model from the suite.
        # Raise the canonical sklearn NotFittedError so the caller's
        # check_is_fitted-aware fallback path (see ``predict.py`` iter-59
        # recovery branch and ``_pipeline_helpers._is_fitted``) can react.
        from sklearn.exceptions import NotFittedError
        if not hasattr(self, "selected_features_"):
            raise NotFittedError(
                "BorutaShap.transform called before fit. Call fit_transform " "or fit + transform before using the selector.",
            )
        # sklearn contract: validate the transform-time feature space against what fit saw. For a BARE ndarray
        # (no column names to realign by) a width mismatch means the caller is transforming an unrelated frame.
        # Named DataFrames instead rely solely on the name-based "missing selected feature" check just below -
        # an ETL-prepended extra column (harmless width mismatch) must still realign by name and succeed, not
        # raise here before that check gets a chance to run.
        if not hasattr(X, "columns"):
            n_in = getattr(self, "n_features_in_", None)
            _width = X.shape[1] if getattr(X, "ndim", 1) >= 2 else None
            if n_in is not None and _width is not None and _width != n_in:
                raise ValueError(f"BorutaShap.transform: X has {_width} features, but the selector was fitted on {n_in}.")
        names_in = getattr(self, "feature_names_in_", None)
        if names_in is not None and hasattr(X, "columns"):
            missing = [c for c in self.selected_features_ if c not in set(X.columns)]
            if missing:
                raise ValueError(f"BorutaShap.transform: X is missing {len(missing)} selected feature(s) " f"present at fit time, e.g. {missing[:5]}.")
        selected = list(self.selected_features_)
        if hasattr(X, "loc"):
            return X.loc[:, selected]
        return X[selected]

    def fit_transform(self, X, y):
        """Fit then transform in one call."""
        self.fit(X, y)
        return self.transform(X)

    def calculate_rejected_accepted_tentative(self, verbose):
        """
        Figures out which features have been either accepted rejeected or tentative

        Returns
        -------
        3 lists

        """

        # Ordered by all_columns_, not by set iteration: string hashing is randomised per process and the order reaches transform().
        accepted_set = set(self.flatten_list(self.accepted_columns_))
        rejected_set = set(self.flatten_list(self.rejected_columns_)) - accepted_set
        self.rejected_ = [c for c in self.all_columns_ if c in rejected_set]
        self.accepted_ = [c for c in self.all_columns_ if c in accepted_set]
        self.tentative_ = [c for c in self.all_columns_ if c not in rejected_set and c not in accepted_set]

        # Empty acceptance is a defensible-but-silent outcome (single-class target -> RF fits, importances ~0, the
        # shadow gate accepts nothing; or every importance collapsed to ~0). Emit a logger warning so the caller gets
        # a signal instead of an unexplained empty support_. Always on (corrective), independent of ``verbose``: a
        # downstream selector silently keeping zero features is a failure the user must see. The two probed causes are
        # the ones a caller can act on (degenerate target / no discriminative signal); other empty-accept cases still
        # warn generically. ``getattr`` keeps the check robust for partially-built / pickled instances.
        if not self.accepted_:
            _y = getattr(self, "y_", None)
            _single_class = False
            if _y is not None:
                try:
                    _single_class = bool(getattr(self, "classification", False)) and len(np.unique(np.asarray(_y))) < 2
                except (TypeError, ValueError):
                    _single_class = False
            _imp = getattr(self, "X_feature_import_", None)
            _all_zero_imp = False
            if _imp is not None and len(_imp):
                _imp_arr = np.asarray(_imp, dtype=float)
                _all_zero_imp = bool(np.all(np.abs(_imp_arr[np.isfinite(_imp_arr)]) < 1e-12))
            if _single_class:
                logger.warning(
                    "BorutaShap accepted 0 features: the target has a single class (n_unique<2), so the surrogate "
                    "cannot rank any feature above the shadow null. Check the target / split before trusting an empty selection."
                )
            elif _all_zero_imp:
                logger.warning(
                    "BorutaShap accepted 0 features: every real-feature importance collapsed to ~0, so none cleared "
                    "the shadow gate. The features may carry no signal for this target, or the surrogate failed to fit."
                )
            else:
                logger.warning("BorutaShap accepted 0 features (all features rejected or tentative); the selection is empty.")

        if verbose:
            logger.info("%s attributes confirmed important: %s", len(self.accepted_), self.accepted_)
            logger.info("%s attributes confirmed unimportant: %s", len(self.rejected_), self.rejected_)
            logger.info("%s tentative attributes remains: %s", len(self.tentative_), self.tentative_)

    def create_importance_history(self):
        """
        Creates a dataframe object to store historical feature importance scores.

        Returns
        -------
        Datframe

        """

        self.history_shadow_ = np.zeros(self.ncols_)
        self.history_x_ = np.zeros(self.ncols_)
        self.history_hits_ = np.zeros(self.ncols_)

    def update_importance_history(self):
        """
        At each iteration update the datframe object that stores the historical feature importance scores.

        Returns
        -------
        Datframe

        """

        padded_history_shadow = np.full((self.ncols_), np.nan)
        padded_history_x = np.full((self.ncols_), np.nan)

        from ._shadow_stats import column_positions

        positions, rows = column_positions(self), np.arange(len(self.columns_))
        padded_history_shadow[positions] = np.asarray(self.Shadow_feature_import_)[rows]
        padded_history_x[positions] = np.asarray(self.X_feature_import_)[rows]

        self.history_shadow_ = np.vstack((self.history_shadow_, padded_history_shadow))
        self.history_x_ = np.vstack((self.history_x_, padded_history_x))

    def store_feature_importance(self):
        """
        Reshapes the columns in the historical feature importance scores object also adds the mean, median, max, min
        shadow feature scores.

        Returns
        -------
        Datframe

        """

        self.history_x_ = pd.DataFrame(data=self.history_x_, columns=self.all_columns_)

        # nanmax / nanmin: builtin max() / min() return NaN whenever the row's FIRST entry is NaN (a removed first feature), since no comparison with NaN is true.
        self.history_x_["Max_Shadow"] = np.nanmax(self.history_shadow_, axis=1)
        self.history_x_["Min_Shadow"] = np.nanmin(self.history_shadow_, axis=1)
        self.history_x_["Mean_Shadow"] = [np.nanmean(i) for i in self.history_shadow_]
        self.history_x_["Median_Shadow"] = [np.nanmedian(i) for i in self.history_shadow_]

    def remove_features_if_rejected(self):
        """
        At each iteration if a feature has been rejected by the algorithm remove it from the process

        """

        if len(self.features_to_remove_) != 0:
            # Single-call drop instead of a per-feature loop: each in-place ``DataFrame.drop`` rebuilds the
            # block manager, so dropping N rejected features one at a time was the dominant mlframe-side cost
            # (profiled 1.56 s = 5.2% of a 299/120-col SHAP fit, almost all in pandas ``base.drop``). Dropping
            # the whole list in one call rebuilds the manager once. ``errors="ignore"`` reproduces the prior
            # per-feature ``except KeyError: pass`` exactly (a feature already dropped in a prior trial is
            # skipped), and the resulting column set + ORDER is bit-identical to the loop (drop preserves the
            # surviving columns' relative order regardless of how many are removed per call).
            self.X_ = self.X_.drop(list(self.features_to_remove_), axis=1, errors="ignore")

        else:
            pass

    @staticmethod
    def average_of_list(lst):
        """Arithmetic mean of a list of numbers."""
        return sum(lst) / len(lst)

    @staticmethod
    def flatten_list(array):
        """Flatten one level of nested lists into a single list."""
        return [item for sublist in array for item in sublist]

    def create_mapping_between_cols_and_indices(self):
        """Build the column-name <-> positional-index maps used by the shadow-feature loop."""
        # Refuse duplicate-column input - prior dict(zip(...))
        # silently collapsed dupes to the LAST index, so any earlier-duplicated column
        # would never be shuffled / tested by Boruta's shadow-feature loop.
        cols = self.X_.columns.to_list()
        if len(set(cols)) != len(cols):
            from collections import Counter
            dupes = [c for c, n in Counter(cols).items() if n > 1]
            raise ValueError(
                f"BorutaShap: input X has {len(dupes)} duplicate column name(s) "
                f"({dupes[:5]}); deduplicate before fit() to avoid silently dropping shadow indices."
            )
        return dict(zip(cols, np.arange(self.X_.shape[1])))

    def TentativeRoughFix(self):
        """
        Sometimes no matter how many iterations are run a feature may neither be rejected or
        accepted. This method is used in this case to make a decision on a tentative feature
        by comparing its median importance value with the median max shadow value.

        Reads ``self.tentative_`` (the pending features) and appends the resulting decisions to
        ``self.accepted_`` / ``self.rejected_`` in place, clearing ``self.tentative_``; does not
        return a value.
        """

        # history_x is promoted from ndarray to DataFrame by run() before TentativeRoughFix is ever called.
        hx: pd.DataFrame = self.history_x_
        # Row 0 is the pre-loop np.zeros(...) initializer (create_importance_history), not a real trial;
        # _io_plot.py's results_to_csv/plot already strip it via .iloc[1:] -- mirror that here.
        hx = hx.iloc[1:]
        median_tentaive_values = hx[self.tentative_].median(axis=0).values
        median_max_shadow = hx["Max_Shadow"].median(axis=0)

        filtered = median_tentaive_values > median_max_shadow

        self.tentative_ = np.array(self.tentative_)
        newly_accepted = self.tentative_[filtered]

        if len(newly_accepted) < 1:
            newly_rejected = np.asarray(self.tentative_)

        else:
            newly_rejected = self.symetric_difference_between_two_arrays(newly_accepted, self.tentative_)

        # logger (not print): a non-ASCII feature name in the array repr would crash cp1251 stdout on Windows, and
        # this should honour the verbose channel like the rest of the class rather than writing to stdout directly.
        logger.info("%s tentative features are now accepted: %s", len(newly_accepted), list(newly_accepted))
        logger.info("%s tentative features are now rejected: %s", len(newly_rejected), list(newly_rejected))

        self.rejected_ = self.rejected_ + newly_rejected.tolist()
        self.accepted_ = self.accepted_ + newly_accepted.tolist()
        # Every tentative feature is resolved into accepted or rejected above -- clear self.tentative_ so
        # a caller reading it directly (or Subset(tentative=True)) doesn't see already-resolved features
        # as still undecided.
        self.tentative_ = []

    def Subset(self, tentative=False):
        """
        Returns the subset of desired features

        With ``premerge_clusters`` the accepted set holds cluster representatives, so the members the selection includes are expanded back in
        and the pre-collapse frame is indexed (the representative-only frame dropped the members).
        """
        if getattr(self, "_premerge_active_", False) and getattr(self, "_premerge_original_frame_", None) is not None:
            from ._fit_explain import _premerge_expand

            reps = list(self.accepted_) + (list(self.tentative_) if tentative else [])
            kept, _support = _premerge_expand(reps, self._premerge_members_, self._premerge_original_cols_)
            kept_set = set(kept)
            cols = [c for c in self._premerge_original_cols_ if c in kept_set]
            return self._premerge_original_frame_[cols]
        if getattr(self, "_premerge_active_", False):
            raise RuntimeError("Subset() needs the pre-collapse frame of a premerge_clusters fit, which is not pickled; refit or call Subset before pickling.")
        if tentative:
            return self.starting_X_[self.accepted_ + list(self.tentative_)]
        else:
            return self.starting_X_[self.accepted_]


def load_data(data_type="classification"):
    """
    Load Example datasets for the user to try out the package
    """

    data_type = data_type.lower()

    if data_type == "classification":
        from sklearn.datasets import load_breast_cancer
        cancer = load_breast_cancer()
        X = pd.DataFrame(np.c_[cancer["data"], cancer["target"]], columns=np.append(cancer["feature_names"], ["target"]))
        y = X.pop("target")

    elif data_type == "regression":
        try:
            from sklearn.datasets import load_boston
            boston = load_boston()
        except ImportError:
            # sklearn >= 1.2 removed load_boston (ethical concerns over the dataset). Fall back to fetch_california_housing,
            # which exposes the same {"data", "target", "feature_names"} dict-like API and serves the same demo purpose.
            from sklearn.datasets import fetch_california_housing
            boston = fetch_california_housing(as_frame=False)
        X = pd.DataFrame(np.c_[boston["data"], boston["target"]], columns=np.append(boston["feature_names"], ["target"]))
        y = X.pop("target")

    else:
        raise ValueError("No data_type was specified, use either 'classification' or 'regression'")

    return X, y


# ----------------------------------------------------------------------
# Method bindings. ``fit`` + ``explain`` bodies live in ``_fit_explain.py`` so the package facade stays below the 1k-LOC monolith threshold.
# ----------------------------------------------------------------------
from ._fit_explain import (
    fit as _fit_func,
    explain as _explain_func,
)
from mlframe.utils.misc import rng_hygienic_fit
BorutaShap.fit = rng_hygienic_fit(_fit_func)
BorutaShap.explain = _explain_func

from ._io_plot import (
    results_to_csv as _results_to_csv_func,
    plot as _plot_func,
    box_plot as _box_plot_func,
    create_mapping_of_features_to_attribute as _create_mapping_func,
    create_list as _create_list_func,
    filter_data as _filter_data_func,
    has_numbers as _has_numbers_func,
    check_if_which_features_is_correct as _check_which_features_func,
    to_dictionary as _to_dictionary_func,
)
BorutaShap.results_to_csv = _results_to_csv_func
BorutaShap.plot = _plot_func
BorutaShap.box_plot = _box_plot_func
BorutaShap.create_mapping_of_features_to_attribute = _create_mapping_func
BorutaShap.create_list = staticmethod(_create_list_func)
BorutaShap.filter_data = staticmethod(_filter_data_func)
BorutaShap.hasNumbers = staticmethod(_has_numbers_func)
BorutaShap.check_if_which_features_is_correct = staticmethod(_check_which_features_func)
BorutaShap.to_dictionary = staticmethod(_to_dictionary_func)

# Shadow-feature construction + statistical / hit-test helpers live in ``_shadow_stats.py`` (same LOC-budget method-binding split). Instance methods take ``self`` and bind directly; the previously-``@staticmethod`` helpers are re-wrapped with ``staticmethod`` here, exactly as the IO/plot helpers above.
from ._shadow_stats import (
    calculate_hits as _calculate_hits_func,
    create_shadow_features as _create_shadow_features_func,
    calculate_Zscore as _calculate_zscore_func,
    feature_importance as _feature_importance_func,
    isolation_forest as _isolation_forest_func,
    get_5_percent as _get_5_percent_func,
    get_5_percent_splits as _get_5_percent_splits_func,
    find_sample as _find_sample_func,
    binomial_H0_test as _binomial_h0_test_func,
    symetric_difference_between_two_arrays as _symetric_difference_func,
    find_index_of_true_in_array as _find_index_of_true_func,
    bonferoni_corrections as _bonferoni_corrections_func,
    test_features as _test_features_func,
)
BorutaShap.calculate_hits = _calculate_hits_func
BorutaShap.create_shadow_features = _create_shadow_features_func
BorutaShap.calculate_Zscore = staticmethod(_calculate_zscore_func)
BorutaShap.feature_importance = _feature_importance_func
BorutaShap.isolation_forest = staticmethod(_isolation_forest_func)
BorutaShap.get_5_percent = staticmethod(_get_5_percent_func)
BorutaShap.get_5_percent_splits = _get_5_percent_splits_func
BorutaShap.find_sample = _find_sample_func
BorutaShap.binomial_H0_test = staticmethod(_binomial_h0_test_func)
BorutaShap.symetric_difference_between_two_arrays = staticmethod(_symetric_difference_func)
BorutaShap.find_index_of_true_in_array = staticmethod(_find_index_of_true_func)
BorutaShap.bonferoni_corrections = staticmethod(_bonferoni_corrections_func)
BorutaShap.test_features = _test_features_func
