"""O(p*n) interaction-propensity pre-rank for the MRMR-FE synergy pool on WIDE frames.

The synergy bootstrap (``_mrmr_fe_step_helpers.apply_synergy_bootstrap``) seeds the all-pairs joint-MI
sweep with the raw numeric columns so PURE-interaction pairs (a*b, sign products, log(c)*sin(d)) - whose
operands carry ~0 MARGINAL MI and so never screen in individually - get joint-MI screened. That sweep is
O(p^2) and is hard-capped at ``fe_synergy_screen_max_features`` (default 250): historically, above the cap
the bootstrap simply SKIPPED, so on a wide frame (p >> 250) a zero-marginal interaction was engineered as
NOTHING. The cap can't be raised blindly - a full exhaustive sweep at p=10k is ~17 min on a GTX 1050 Ti
(bench 2026-06-18) - so we need to choose WHICH ~250 columns enter the sweep.

Marginal MI is the WRONG ranking for this: a pure-interaction operand has ~0 marginal MI by construction
(that is the whole reason the bootstrap exists), so ranking the pool by marginal MI drops exactly the
operands we are hunting. The fix is an interaction-propensity score that detects a variable's propensity to
participate in ANY interaction even when its linear marginal is zero - the classic interaction-screening
idea (Fan-Kong-Li-Zhao 2015 "innovated interaction screening"; Hao-Zhang 2014): an interaction leaks into
HIGHER MOMENTS of (x, y) even when the first-moment marginal is flat. The cheap, vectorised proxy here is

    score(x_j) = |corr(x_j^2, y)| + |corr(x_j, y^2)|              ("second_moment")

which the H2 benchmark (n=8000, p=2000, 5 seeds, K=6 planted pure pair interactions) showed recovers the
true operands into the top-250 at recall ~0.88 at realistic leakage L=0.1 (vs marginal-MI 0.68 and the m/p
random baseline 0.12), at ~5s for p=10000 - 18x cheaper than the LightGBM split-frequency criterion that
scored marginally higher. cond_resp_var (a first-moment bin-mean statistic) gave NO lift over marginal MI;
distance correlation underperformed (it captures monotone dependence, not interaction leakage).

IRREDUCIBLE FLOOR (do not paper over it): a PERFECTLY balanced zero-higher-moment interaction (exact 50/50
XOR, operands independent of y in every moment) is information-theoretically invisible to ANY O(p)
per-variable score - at L=0.0 every criterion sits at the random baseline. That measure-zero case can only
be recovered by the exhaustive O(p^2) sweep itself; the pre-rank does not claim to find it. For realistic
interactions with any higher-moment leakage (L>=0.1) the pre-rank lets the needle SURVIVE into the sweep
where the old "skip past the cap" dropped it entirely.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe._numba_parallel_guard import parallel_kernel_entry
from mlframe.feature_selection.filters._numba_utils_fe_kernels import _abs_col_corr_njit
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")

# SOFT default budget (seconds) for the size-gated "auto" criterion when NO MRMR time budget is
# threaded through (no max_runtime_mins / budget_seconds). The user explicitly rejected "fused
# always" / unlimited: a WIDE 100k-column frame must NOT pay a full LightGBM fit by default. With
# the measured ~113 cols/s @ n=8000, a 60s default crosses over near ~6.5k candidate columns - so
# small/moderate p escalates to the high-recall ``fused``, wide p stays on the cheap second_moment.
# OVERRIDABLE: pass budget_seconds (the synergy wiring derives it from max_runtime_mins * 60).
_AUTO_DEFAULT_BUDGET_SECONDS = 60.0

# MEASURED CROSSOVER (default 60s budget, n=8000, this dev box GTX 1050 Ti host;): the
# predicted gbm fit_seconds = 2.0 + p/cols_per_second crosses 60s at p ~= (60-2)*113 ~= 6554 cols
# (cold-cache analytic fallback; the live gate uses the per-host kernel_tuning_cache value, so the
# exact crossover is HW-calibrated). Verified by the crossover bench in test_fe_interaction_prerank:
# auto picks "fused" below the crossover and "second_moment" above it. Recall holds: auto == fused
# recall (~0.92 @ L=0.1) on a small frame, == second_moment recall (~0.88) on a wide frame.


def _abs_col_corr(M: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorised |Pearson corr| between every column of ``M`` (n, p) and the vector ``v`` (n,).

    Returns a length-p array; a constant column (zero variance) scores 0 (its corr is undefined)."""
    with parallel_kernel_entry():
        return _abs_col_corr_njit(np.ascontiguousarray(M), np.ascontiguousarray(v))  # type: ignore[no-any-return]


_NOMINAL_MAX_CLASSES = 64  # at/below this many distinct y values, treat y as discrete (one-hot, relabel-invariant)


def _prep_values_y(values: np.ndarray, y):
    """Shared standardisation for the propensity scorers: contiguous double ``V`` (+ ``V2``), factorised/nan-clean
    float ``yf``, ``classes = unique(yf)``, and the float-target flag. Extracted so fused_propensity does not
    re-derive V/yf/classes that second_moment_propensity already computed (~15% of the fused call). Bit-identical."""
    V = np.ascontiguousarray(values, dtype=_crit_np_dtype())
    if V.ndim != 2:
        raise ValueError(f"values must be 2-D (n, p); got shape {V.shape}")
    y_arr = np.asarray(y).ravel() if not hasattr(y, "to_numpy") else np.asarray(y.to_numpy()).ravel()
    if y_arr.shape[0] != V.shape[0]:
        raise ValueError(f"y length {y_arr.shape[0]} != n_rows {V.shape[0]}")
    # Continuous-vs-discrete is decided by DTYPE (only a genuine FLOAT/regression target takes the moment path); a
    # high-cardinality NOMINAL/integer target takes the relabel-invariant one-hot path (its codes are arbitrary).
    _y_is_float = y_arr.dtype.kind in "fc"
    if y_arr.dtype.kind in "USO" or y_arr.dtype == bool:
        _, y_arr = np.unique(y_arr, return_inverse=True)
    yf = np.nan_to_num(np.asarray(y_arr, dtype=_crit_np_dtype()), nan=0.0, posinf=0.0, neginf=0.0)
    V = np.nan_to_num(V, nan=0.0, posinf=0.0, neginf=0.0)
    V2 = V * V
    classes = np.unique(yf)
    return V, V2, yf, classes, _y_is_float


def _second_moment_core(V: np.ndarray, V2: np.ndarray, yf: np.ndarray, classes: np.ndarray, y_is_float: bool) -> np.ndarray:
    """The second-moment propensity score from the prepared (V, V2, yf, classes). See second_moment_propensity."""
    if classes.size > _NOMINAL_MAX_CLASSES and y_is_float:
        from ._fe_interaction_prerank_ktc import abs_col_corr_auto

        return np.asarray(abs_col_corr_auto(V2, yf) + abs_col_corr_auto(V, yf * yf))  # genuine regression target
    if classes.size > _NOMINAL_MAX_CLASSES:
        # high-cardinality NOMINAL/integer target: one-hot the _NOMINAL_MAX_CLASSES most FREQUENT classes
        # (covers the mass; relabel-invariant; O(K) bounded) instead of squaring arbitrary codes.
        vals, counts = np.unique(yf, return_counts=True)
        classes = np.sort(vals[np.argsort(counts)[::-1][:_NOMINAL_MAX_CLASSES]])
    if classes.size <= 1:
        # degenerate single-class target: every indicator is constant -> corr undefined -> zero score.
        return np.zeros(V.shape[1], dtype=np.float64)  # Intentional float64: accumulator or output buffer; statistic at float64
    # DISCRETE / nominal: relabel-invariant one-hot sum; V/V2 standardisation is class-independent (hoisted once),
    # the K classes reduce to a single (p,n)@(n,K) GEMM per matrix via compute_discrete_score (backend-dispatched).
    from mlframe.feature_selection.filters._fe_interaction_prerank_kernels import compute_discrete_score

    return compute_discrete_score(V, V2, yf, classes)


def second_moment_propensity(values: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Interaction-propensity score per column of ``values`` (n, p): higher moments of x leak when the
    linear marginal is flat.

    ``values`` may be raw floats or quantile bin-codes (a monotone transform preserves the even/odd
    higher-moment structure the score exploits). The treatment of ``y`` depends on its cardinality:

    * DISCRETE y (<= ``_NOMINAL_MAX_CLASSES`` distinct values - the synergy-bootstrap site always passes the
      DISCRETISED target, so this is the live path): the score is RELABEL-INVARIANT - one-hot y and sum
      ``|corr(x^2, 1[y=c])| + |corr(x, 1[y=c])|`` over classes. Squaring the raw integer class CODES would be
      meaningless for a NOMINAL multiclass target (the kept set would depend on the arbitrary label assigned
      to each class - a real bug found 2026-06-19); one-hotting fixes it. For a BINARY target this reduces to
      twice the original ``|corr(x^2,y)|+|corr(x,y^2)|`` (the two class indicators are complementary), so the
      RANKING - all that matters for top-k - is identical to the benched binary contract.
    * CONTINUOUS y (> ``_NOMINAL_MAX_CLASSES`` distinct values - a genuine regression target on raw values):
      the moment form ``|corr(x^2, y)| + |corr(x, y^2)|``.

    Works for EVERY target type: binary, nominal/ordinal multiclass, continuous regression, boolean, and
    NON-NUMERIC (string / object / pandas Categorical) class labels.

    NB on the MRMR synergy-bootstrap path the target arrives ALREADY ordinal-encoded - ``categorize_dataset``
    (filters/discretization) factorises every column, target included, before the FE step - so the wiring
    always passes integer codes and the non-numeric branch below is a NO-OP there. The defensive factorise is
    for DIRECT callers that score raw ``y`` before categorisation (e.g. the planned SIS front gate, which must
    rank raw columns before discretising a 100k-wide frame); it is not a re-implementation of categorize.

    O(K*n*p) for discrete (K = n_classes, small) / O(n*p) for continuous; fully vectorised."""
    return _second_moment_core(*_prep_values_y(values, y))


def _discrete_score_numpy_loop(V: np.ndarray, V2: np.ndarray, yf: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Original per-class-loop reference for the discrete path (kept for parity tests / fallback).

    Recomputes V/V2 column stats once per class; semantically identical to the hoisted GEMM dispatcher
    but K x more BLAS calls. Retained as the named, dependency-free correctness baseline."""
    score = np.zeros(V.shape[1], dtype=np.float64)  # Intentional float64: accumulator or output buffer; statistic at float64
    for c in classes:
        ind = (yf == c).astype(np.float64)  # Intentional float64: class-indicator statistic input
        score += _abs_col_corr(V2, ind) + _abs_col_corr(V, ind)
    return score


def gbm_split_propensity(values: np.ndarray, y: np.ndarray, num_boost_round: int = 100) -> np.ndarray:
    """LightGBM split-frequency importance per column - a COMPLEMENTARY interaction-propensity signal.

    A pure-interaction operand carries ~0 marginal MI but a tree booster still SPLITS on it repeatedly
    once a partner operand has been split (the interaction surfaces in the conditional structure), so its
    split count is elevated even when its marginal correlation is flat. This is the criterion the H2 bench
    found scored highest in isolation (recall ~0.92 at L=0.1) but at ~18x the cost of the 2nd-moment score
    (one full booster fit). Used here only as one ingredient of the rank-fused criterion.

    REUSE-AUDIT RU-3 disposition: sharing this booster with the surrogate-GBM interaction seeder
    (_mrmr_fe_step_helpers.apply_surrogate_gbm_seeder) was evaluated and NOT implemented - the two gbm fits
    almost never co-occur: the seeder is opt-in OFF by default (fe_gbm_seeder_enable=False) and this fused
    booster only fires when the size-gated 'auto' criterion picks 'fused' (small/moderate p; at wide p it
    routes to second_moment and skips the gbm entirely). So a shared fit saves ~0 in the default config and
    one ~16s fit (n=8k,p=2k) ONLY in the narrow seeder-ON + small-p overlap, against a cross-module refactor
    that must preserve the seeder's OOF permuted-y self-gate. Revisit only if that overlap becomes common.

    Returns a length-p float array (split count per column); zeros if LightGBM is unavailable."""
    try:
        import lightgbm as lgb
    except ImportError as e:
        log_throttle(logger, "fe_prerank.gbm_import", logging.WARNING, "lightgbm import failed (%s); the gbm split-frequency propensity ingredient is all-zero", e)
        return np.zeros(values.shape[1], dtype=np.float64)  # Intentional float64: accumulator or output buffer; statistic at float64
    X = np.ascontiguousarray(values, dtype=_crit_np_dtype())
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y_arr = np.asarray(y).ravel() if not hasattr(y, "to_numpy") else np.asarray(y.to_numpy()).ravel()
    if y_arr.dtype.kind in "USO" or y_arr.dtype == bool:
        _, y_arr = np.unique(y_arr, return_inverse=True)
    yf = np.nan_to_num(np.asarray(y_arr, dtype=_crit_np_dtype()), nan=0.0, posinf=0.0, neginf=0.0)
    n_classes = int(np.unique(yf).size)
    if n_classes <= 1:
        return np.zeros(X.shape[1], dtype=np.float64)  # Intentional float64: accumulator or output buffer; statistic at float64
    if n_classes <= _NOMINAL_MAX_CLASSES:
        codes = np.unique(yf, return_inverse=True)[1]
        if n_classes == 2:
            params = dict(objective="binary", num_leaves=31, learning_rate=0.1, verbose=-1, min_child_samples=20, feature_fraction=1.0)
        else:
            params = dict(objective="multiclass", num_class=n_classes, num_leaves=31, learning_rate=0.1, verbose=-1, min_child_samples=20, feature_fraction=1.0)
        label = codes.astype(np.float64)  # Intentional float64: label statistic input
    else:  # continuous regression target
        params = dict(objective="regression", num_leaves=31, learning_rate=0.1, verbose=-1, min_child_samples=20, feature_fraction=1.0)
        label = yf
    try:
        ds = lgb.Dataset(X, label=label)
        booster = lgb.train(params, ds, num_boost_round=num_boost_round)
        return booster.feature_importance(importance_type="split").astype(np.float64)  # Intentional float64: booster importance statistic output
    except Exception as exc:
        # Was unlogged, unlike the adjacent (and
        # reasonable) `import lightgbm` probe a few lines above - a genuine LightGBM bug (bad params, a
        # degenerate label after class-collapse, an internal assertion) silently degraded the
        # fused/gbm_splits interaction-propensity criterion to an all-zero ingredient with zero trace.
        log_throttle(logger, "fe_prerank.gbm_train", logging.WARNING, "gbm_split_propensity: lgb.train/feature_importance failed; the gbm propensity ingredient is all-zero: %r", exc)
        return np.zeros(X.shape[1], dtype=np.float64)  # Intentional float64: accumulator or output buffer; statistic at float64


def _rank_desc(scores: np.ndarray) -> np.ndarray:
    """Competition-free dense ranks (0 = best) for descending ``scores``; ties get the same average-free
    ordinal rank by stable argsort. Lower rank = more interesting - the common scale for rank fusion."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(scores.shape[0], dtype=np.float64)  # Intentional float64: accumulator or output buffer; statistic at float64
    ranks[order] = np.arange(scores.shape[0], dtype=np.float64)  # Intentional float64: rank statistic accumulator
    return ranks


def fused_propensity(values: np.ndarray, y: np.ndarray, use_gbm: bool = True) -> np.ndarray:
    """Rank-fused interaction-propensity: combine the cheap 2nd-moment score with complementary signals so
    operands that EITHER leak in higher moments OR split frequently in a tree get surfaced.

    Fusion is by MIN-RANK (an operand kept high by ANY ingredient survives - W3's prototype noted this
    helped over a single criterion): score = -(min over ingredients of the descending rank). Ingredients:
      * 2nd-moment propensity (always; the O(p*n) base),
      * marginal MI proxy via |corr(x, indicator)| summed over classes (cheap main-effect channel),
      * gbm split-frequency (when ``use_gbm`` and LightGBM is importable; one booster fit, the strong
        complementary interaction signal).
    Higher returned score = more interesting (so it plugs into the same descending-sort selection)."""
    # Prepare V/V2/yf/classes ONCE and share with the second-moment core, instead of second_moment_propensity
    # re-deriving them internally and then fused re-deriving them AGAIN for the main-effect channel (~15% of the
    # call was this duplicated contiguous-float64 + factorise + unique). Bit-identical to the prior two-derivation form.
    V, V2, yf, classes, _y_is_float = _prep_values_y(values, y)
    sm = _second_moment_core(V, V2, yf, classes, _y_is_float)
    # cheap main-effect channel: |corr(x, 1[y=c])| summed over classes (reuses the standardized machinery).
    from ._fe_interaction_prerank_ktc import abs_col_corr_auto

    main = np.zeros(V.shape[1], dtype=np.float64)  # Intentional float64: accumulator or output buffer; statistic at float64
    if classes.size > 1 and classes.size <= _NOMINAL_MAX_CLASSES:
        for c in classes:
            main += abs_col_corr_auto(V, (yf == c).astype(np.float64))  # Intentional float64: absolute correlation statistic input
    else:
        main = abs_col_corr_auto(V, yf)
    ingredients = [_rank_desc(sm), _rank_desc(main)]
    if use_gbm:
        gbm = gbm_split_propensity(values, y)
        if np.any(gbm > 0):
            ingredients.append(_rank_desc(gbm))
    min_rank = np.min(np.vstack(ingredients), axis=0)
    return np.asarray(-min_rank)


_CRITERIA = {
    "second_moment": second_moment_propensity,
    "fused": fused_propensity,
    "gbm_splits": gbm_split_propensity,
}


def _resolve_auto_criterion(
    n_rows: int, n_candidates: int, budget_seconds: Optional[float],
) -> tuple[str, str]:
    """Size-gate the "auto" criterion: choose the high-recall ``fused`` (one full LightGBM fit) when that
    fit is PREDICTED affordable for (n_rows, n_candidates), else the cheap ``second_moment``.

    The predicted fit wall-time is HW-calibrated (measured-and-cached per host via the kernel_tuning_cache;
    analytic fallback only on a cold cache) - NOT a magic constant. The budget is ``budget_seconds`` when
    provided (the synergy wiring threads max_runtime_mins * 60 through), else the SOFT default
    ``_AUTO_DEFAULT_BUDGET_SECONDS`` (keeps wide frames cheap; user rejected "fused always default").

    Returns ``(chosen_criterion, reason)``; the reason is logged + recorded for tests/diagnostics."""
    # An EXPLICIT non-positive budget (max_runtime_mins=0) means "no time" -> force the cheap path, never the
    # expensive gbm fit. Only ``None`` falls back to the soft default.
    if budget_seconds is not None and float(budget_seconds) <= 0:
        return "second_moment", "auto -> second_moment: explicit zero/negative time budget (no gbm fit)"
    budget = float(budget_seconds) if (budget_seconds is not None and budget_seconds > 0) else _AUTO_DEFAULT_BUDGET_SECONDS
    bud_src = "max_runtime_mins/budget_seconds" if (budget_seconds is not None and budget_seconds > 0) else f"soft default {_AUTO_DEFAULT_BUDGET_SECONDS:.0f}s (override via max_runtime_mins)"
    try:
        from ._fe_interaction_prerank_kernels import warm_gbm_cost_cache, predict_gbm_fit_seconds

        warm_gbm_cost_cache()  # best-effort: make the prediction measured, not the cold fallback
        predicted, cps, source = predict_gbm_fit_seconds(n_rows, n_candidates)
    except Exception as exc:  # cost model unavailable -> safe cheap path
        logger.debug("gbm cost model unavailable, falling back to second_moment: %s", exc)
        return "second_moment", f"auto -> second_moment: gbm cost model unavailable ({type(exc).__name__}: {exc})"
    if predicted <= budget:
        return "fused", (
            f"auto -> fused: predicted LightGBM fit {predicted:.1f}s for {n_candidates} cols @ n={n_rows} "
            f"({cps:.0f} cols/s [{source}]) <= budget {budget:.0f}s [{bud_src}] -- high-recall path affordable.")
    return "second_moment", (
        f"auto -> second_moment: predicted LightGBM fit {predicted:.1f}s for {n_candidates} cols @ n={n_rows} "
        f"({cps:.0f} cols/s [{source}]) exceeds budget {budget:.0f}s [{bud_src}] -- cheap O(p*n) path; "
        f"raise max_runtime_mins or set criterion='fused' to force the high-recall fit.")


# Last "auto" decision, recorded for deterministic tests / diagnostics (criterion, reason).
_LAST_AUTO_CHOICE: tuple[str, str] | None = None


def top_k_by_interaction_propensity(
    values: np.ndarray, y: np.ndarray, candidate_idx: Any, top_k: int,
    criterion: str = "auto", budget_seconds: Optional[float] = None,
) -> list[int]:
    """Rank ``candidate_idx`` (column indices into ``values``) by an interaction-propensity score and return
    the top ``top_k`` as a SORTED list of indices (deterministic; ties broken by ascending index so the
    result is stable across runs). If ``top_k`` >= len(candidate_idx) all candidates are returned sorted.

    ``values`` is the full (n, n_cols) matrix; only the candidate columns are scored.

    ``criterion`` selects the ranking score:
      * "auto" (DEFAULT): SIZE-GATED - use the high-recall ``fused`` when one LightGBM fit over the
        candidate columns is PREDICTED affordable for (n_rows, n_candidates) within ``budget_seconds``
        (or the soft default), else fall back to the cheap ``second_moment``. The cost prediction is
        HW-calibrated (measured-and-cached per host); small/moderate p -> fused, wide p -> second_moment.
      * "second_moment": O(p*n), the benched cheap base (recall ~0.88 @ L=0.1).
      * "fused": rank-fusion of 2nd-moment + marginal + gbm split-frequency (recall ~0.92 @ L<=0.1 when
        LightGBM is available, ~one full booster fit - forces the high-recall path regardless of size).
      * "gbm_splits": split-frequency alone.
      * "never": alias for "second_moment" (explicitly never escalate to a gbm fit).

    ``budget_seconds`` bounds the "auto" gbm-fit wall-time; the synergy wiring threads
    ``max_runtime_mins * 60`` through. When None, "auto" uses ``_AUTO_DEFAULT_BUDGET_SECONDS``."""
    global _LAST_AUTO_CHOICE
    cand = sorted(int(i) for i in candidate_idx)
    if top_k >= len(cand):
        return cand
    if top_k <= 0:
        return []
    resolved = criterion
    if criterion == "auto":
        resolved, reason = _resolve_auto_criterion(int(values.shape[0]), len(cand), budget_seconds)
        _LAST_AUTO_CHOICE = (resolved, reason)
        logger.info("interaction-propensity pre-rank: %s", reason)
    elif criterion == "never":
        resolved = "second_moment"
    sub = values[:, cand]
    score_fn = _CRITERIA.get(resolved, second_moment_propensity)
    scores = score_fn(sub, y)
    # argsort descending by score, then ascending by position (stable) -> deterministic top_k.
    order = np.lexsort((np.arange(len(cand)), -scores))[:top_k]
    return sorted(cand[i] for i in order)


__all__ = ["second_moment_propensity", "top_k_by_interaction_propensity", "fused_propensity", "gbm_split_propensity"]
