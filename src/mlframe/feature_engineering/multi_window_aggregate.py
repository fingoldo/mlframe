"""Multi-fixed-lookback-horizon aggregation: one aggregate feature set per horizon, in a single call.

Computing a single all-history aggregate per entity discards a real signal: how RECENT the driving events
were. A 9th-place Home-Credit team's fix was to separately aggregate at several fixed lookback horizons
("last 3 months", "last 6 months", "last year", ...) rather than one all-history number -- recent-vs-older
behavior divergence is itself informative (a worsening trend, a recent spike). This helper generalizes that
pattern to an arbitrary horizon list in one call, complementing the existing leakage-safe as-of aggregate.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from mlframe.feature_engineering.as_of_aggregate import leakage_safe_aggregate

# Loss-of-significance threshold for the upper-minus-lower windowed-sum/count derivation: when a horizon's
# window is a small fraction of an entity's total history span, `upper` (cumulative-to-cutoff) and `lower`
# (cumulative-to-window-start) can both be large and nearly equal, so their difference (the actual windowed
# aggregate) can lose most of its significant digits to catastrophic cancellation. Flag rows where the
# difference is smaller than this fraction of the larger operand and recompute those cells directly.
_CANCELLATION_REL_TOL: float = 1e-9


def multi_window_aggregate(
    history_df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    as_of: pd.DataFrame,
    agg_funcs: Dict[str, Sequence[str]],
    lookback_horizons: Sequence[float],
    query_entity_col: str = "as_of",
    auto_select: bool = False,
    target: Optional[Union[pd.Series, np.ndarray]] = None,
    cv: int = 5,
    scoring: str = "roc_auc",
    min_lift: float = 0.005,
    estimator: Optional[Any] = None,
    return_selection_info: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, Any]]]:
    """Aggregate ``history_df`` per entity at several fixed lookback horizons before each query's cutoff.

    Parameters
    ----------
    history_df, entity_col, time_col, agg_funcs, query_entity_col
        Same contract as :func:`mlframe.feature_engineering.as_of_aggregate.leakage_safe_aggregate`.
    as_of
        Query frame with the entity key and a per-row cutoff column (name given by ``query_entity_col``).
    lookback_horizons
        Window lengths (same units as ``time_col``), e.g. ``[90, 180, 270, 365]`` for "last 3/6/9/12 months"
        in day units. Each horizon ``h`` aggregates only rows with ``cutoff - h <= time_col < cutoff``
        (strictly before the cutoff, same leakage-safety contract as the full-history version).
    auto_select, target, cv, scoring, min_lift, estimator, return_selection_info
        Opt-in automatic horizon-selection mode (all default to caller-hand-picked-horizons behavior when
        ``auto_select`` is left ``False`` -- the rest of these params are then ignored). When ``auto_select``
        is ``True``, ``target`` (the downstream label/regression target, one value per ``as_of`` row) is
        required: candidate horizons are greedily forward-selected by cross-validated ``scoring`` lift of
        ``estimator`` (default ``LogisticRegression``) on top of the horizons already kept, in the order
        given by ``lookback_horizons``; a horizon is kept only if it improves the CV score by more than
        ``min_lift`` over the best score achievable without it. This directly answers "does this lookback
        window carry incremental signal beyond the others", rather than requiring the caller to guess which
        of a candidate grid of horizons are worth computing downstream. Only the columns of kept horizons are
        returned. Pass ``return_selection_info=True`` to also get back a dict with the per-horizon CV lift
        and the kept/dropped horizon lists (evaluation detail, not part of the default return contract).
    """
    if not lookback_horizons:
        raise ValueError("multi_window_aggregate: lookback_horizons must be non-empty")
    if auto_select and target is None:
        raise ValueError("multi_window_aggregate: auto_select=True requires a non-None target")

    query = as_of.reset_index(drop=True)
    out = pd.DataFrame({entity_col: query[entity_col].to_numpy()})

    # The entity -> history-rows split is the same for every (horizon, col, fn) repair, so it is built on first use and shared (24-F38).
    history_groups: dict = {}

    for horizon in lookback_horizons:
        # history_df is read-only here (passed straight through to leakage_safe_aggregate, never
        # sliced/mutated) -- no need for a full-frame copy per horizon (frames here can be 100+ GB.
        windowed_history = history_df
        # tag each history row with the horizon-specific "window start" so a per-horizon leakage_safe_aggregate
        # call only sees rows within [cutoff - horizon, cutoff) -- reuse the vetted as-of aggregation machinery
        # rather than duplicating its cumsum/searchsorted logic.
        merged_query = query[[entity_col, query_entity_col]].copy()
        merged_query["_window_start"] = merged_query[query_entity_col] - horizon

        # filter history to rows that could POSSIBLY fall in ANY query row's window for this horizon is not
        # correct per-row (different entities/cutoffs), so instead run leakage_safe_aggregate against the
        # window-shifted cutoff, then separately re-run with the window START as an exclusion floor by
        # dropping history rows before window start via a per-entity merge-asof-style filter is unnecessary:
        # leakage_safe_aggregate already computes cumulative sums up to the searchsorted cutoff position; the
        # window-start floor is enforced by subtracting the cumulative aggregate AT the window start.
        upper = leakage_safe_aggregate(
            windowed_history, entity_col=entity_col, time_col=time_col,
            as_of=query[[entity_col, query_entity_col]], agg_funcs=agg_funcs, query_entity_col=query_entity_col,
        )
        lower_query = query[[entity_col]].copy()
        lower_query[query_entity_col] = merged_query["_window_start"].to_numpy()
        lower = leakage_safe_aggregate(
            windowed_history, entity_col=entity_col, time_col=time_col,
            as_of=lower_query, agg_funcs=agg_funcs, query_entity_col=query_entity_col,
        )

        sum_only_counts = _sum_only_count_snapshots(windowed_history, entity_col, time_col, query[[entity_col, query_entity_col]], lower_query, agg_funcs, query_entity_col)
        for col, fns in agg_funcs.items():
            for fn in fns:
                colname = f"{col}_{fn}"
                windowed_name = f"{colname}_last_{horizon}"
                if fn in ("sum", "count"):
                    upper_vals = upper[colname].fillna(0.0).to_numpy()
                    lower_vals = lower[colname].fillna(0.0).to_numpy()
                    known_empty = _additive_known_empty(col, fn, upper_vals, lower_vals, upper, lower, sum_only_counts)
                    out[windowed_name] = _cancellation_safe_diff(
                        upper_vals, lower_vals, history_df, entity_col, time_col, query, query_entity_col, horizon, col, fn,
                        history_groups=history_groups, known_empty=known_empty,
                    )
                elif fn == "mean":
                    upper_sum = upper.get(f"{col}_sum")
                    upper_count = upper.get(f"{col}_count")
                    if upper_sum is None or upper_count is None:
                        raise ValueError(f"multi_window_aggregate: computing windowed 'mean' for {col!r} requires 'sum' and 'count' also in agg_funcs[{col!r}]")
                    lower_sum = lower.get(f"{col}_sum")
                    lower_count = lower.get(f"{col}_count")
                    upper_count_vals = upper_count.fillna(0.0).to_numpy()
                    lower_count_vals = lower_count.fillna(0.0).to_numpy()
                    count_equal = upper_count_vals == lower_count_vals
                    win_sum = _cancellation_safe_diff(
                        upper_sum.fillna(0.0).to_numpy(), lower_sum.fillna(0.0).to_numpy(),
                        history_df, entity_col, time_col, query, query_entity_col, horizon, col, "sum",
                        history_groups=history_groups, known_empty=count_equal,
                    )
                    win_count = _cancellation_safe_diff(
                        upper_count_vals, lower_count_vals,
                        history_df, entity_col, time_col, query, query_entity_col, horizon, col, "count",
                        history_groups=history_groups, known_empty=count_equal,
                    )
                    with np.errstate(invalid="ignore", divide="ignore"):
                        out[windowed_name] = np.where(win_count > 0, win_sum / win_count, np.nan)
                else:
                    # non-additive aggs (min/max/median/...) can't be derived by subtracting two cumulative
                    # snapshots; fall back to the direct windowed computation for just this (col, fn, horizon).
                    out[windowed_name] = _direct_window_agg(history_df, entity_col, time_col, query, query_entity_col, horizon, col, fn, history_groups=history_groups)

    if not auto_select:
        return out

    horizon_columns: Dict[float, List[str]] = {horizon: [] for horizon in lookback_horizons}
    for horizon in lookback_horizons:
        suffix = f"_last_{horizon}"
        horizon_columns[horizon] = [c for c in out.columns if c != entity_col and c.endswith(suffix)]

    kept_horizons, lifts = _select_predictive_horizons(
        out, lookback_horizons, horizon_columns, target=target, cv=cv, scoring=scoring, min_lift=min_lift, estimator=estimator
    )
    kept_cols = [entity_col] + [c for horizon in kept_horizons for c in horizon_columns[horizon]]
    selected_out = out[kept_cols]

    if return_selection_info:
        dropped_horizons = [h for h in lookback_horizons if h not in kept_horizons]
        info = {"kept_horizons": kept_horizons, "dropped_horizons": dropped_horizons, "lift_by_horizon": lifts}
        return selected_out, info
    return selected_out


def _select_predictive_horizons(
    out: pd.DataFrame,
    lookback_horizons: Sequence[float],
    horizon_columns: Dict[float, List[str]],
    target: Optional[Union[pd.Series, np.ndarray]],
    cv: int,
    scoring: str,
    min_lift: float,
    estimator: Optional[Any],
) -> Tuple[List[float], Dict[float, float]]:
    """Greedy forward-selection of horizons by cross-validated incremental score lift.

    Each horizon is scored against the *already-kept* feature set rather than in isolation, so a horizon that
    duplicates signal already captured by a previously-kept horizon (e.g. two highly-overlapping windows) is
    correctly dropped as non-incremental, while a horizon carrying genuinely new signal is kept even if its
    standalone score is unremarkable.
    """
    from sklearn.base import is_classifier
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    model = estimator if estimator is not None else LogisticRegression(max_iter=1000)
    y = np.asarray(target)
    # The baseline must match the task, like the estimator does. A prior-strategy CLASSIFIER scored against a
    # continuous target with scoring="r2" does not raise -- it returns a large negative number (about -8.6 on a
    # standard-normal target), so every candidate horizon cleared ``min_lift`` by roughly that margin regardless
    # of whether it carried any signal, and the reported lift was that same meaningless offset.
    dummy = DummyClassifier(strategy="prior") if is_classifier(model) else DummyRegressor(strategy="mean")

    def _score(cols: List[str]) -> float:
        """Cross-validate model against target using only cols, falling back to a no-feature baseline when empty."""
        if not cols:
            # no-feature baseline: a constant/majority predictor, the real floor a horizon must beat.
            X_dummy = np.zeros((len(y), 1))
            return float(np.mean(cross_val_score(dummy, X_dummy, y, cv=cv, scoring=scoring)))
        X = out[cols].fillna(0.0)
        return float(np.mean(cross_val_score(model, X, y, cv=cv, scoring=scoring)))

    kept: List[str] = []
    kept_horizons: List[float] = []
    lifts: Dict[float, float] = {}
    baseline_score = _score([])
    for horizon in lookback_horizons:
        candidate_cols = kept + horizon_columns[horizon]
        candidate_score = _score(candidate_cols)
        lift = candidate_score - baseline_score
        lifts[horizon] = lift
        if lift > min_lift:
            kept.extend(horizon_columns[horizon])
            kept_horizons.append(horizon)
            baseline_score = candidate_score
    return kept_horizons, lifts


def _sum_only_count_snapshots(
    history_df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    upper_query: pd.DataFrame,
    lower_query: pd.DataFrame,
    agg_funcs: Dict[str, Sequence[str]],
    query_entity_col: str,
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Cumulative ``count`` snapshots (upper, lower) for the columns that request ``sum`` without ``count``, or None when there are none.

    The exact integer counts tell an empty window (equal counts) from real cancellation, so a sum-only request does not send every empty window
    through the per-row repair loop.
    """
    count_only: Dict[str, Sequence[str]] = {col: ["count"] for col, fns in agg_funcs.items() if "sum" in fns and "count" not in fns}
    if not count_only:
        return None
    upper = leakage_safe_aggregate(history_df, entity_col=entity_col, time_col=time_col, as_of=upper_query, agg_funcs=count_only, query_entity_col=query_entity_col)
    lower = leakage_safe_aggregate(history_df, entity_col=entity_col, time_col=time_col, as_of=lower_query, agg_funcs=count_only, query_entity_col=query_entity_col)
    return upper, lower


def _additive_known_empty(
    col: str,
    fn: str,
    upper_vals: np.ndarray,
    lower_vals: np.ndarray,
    upper: pd.DataFrame,
    lower: pd.DataFrame,
    sum_only_counts: Optional[Tuple[pd.DataFrame, pd.DataFrame]],
) -> Optional[np.ndarray]:
    """Boolean mask of windows whose exact integer row count is zero for a ``sum``/``count`` column, or None when no count is available."""
    if fn == "count":
        return np.asarray(upper_vals == lower_vals)  # integer counts subtract exactly
    name = f"{col}_count"
    if name in upper.columns:
        up, lo = upper[name], lower[name]
    elif sum_only_counts is not None and name in sum_only_counts[0].columns:
        up, lo = sum_only_counts[0][name], sum_only_counts[1][name]
    else:
        return None
    return np.asarray(up.fillna(0.0).to_numpy() == lo.fillna(0.0).to_numpy())


def _cancellation_safe_diff(
    upper_vals: np.ndarray,
    lower_vals: np.ndarray,
    history_df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    query: pd.DataFrame,
    query_entity_col: str,
    horizon: float,
    col: str,
    fn: str,
    history_groups: Optional[dict] = None,
    known_empty: Optional[np.ndarray] = None,
) -> np.ndarray:
    """``upper_vals - lower_vals`` (a windowed sum/count derived from two cumulative snapshots), guarded
    against catastrophic cancellation.

    When an entity's history spans far more than the requested horizon, ``upper`` (cumulative up to the
    query cutoff) and ``lower`` (cumulative up to the window start) can both be large and nearly equal, so
    their difference -- the actual windowed aggregate -- can lose most of its significant digits. Rows
    where the difference is tiny relative to the larger operand are flagged and recomputed directly (exact,
    searchsorted-scoped) via :func:`_direct_window_agg` instead of trusting the numerically-unreliable
    subtraction; the fast subtraction path stays in effect for every other row.
    """
    win_vals = upper_vals - lower_vals
    scale = np.maximum(np.abs(upper_vals), np.abs(lower_vals))
    risky = (scale > 0) & (np.abs(win_vals) < _CANCELLATION_REL_TOL * scale)
    if known_empty is not None:
        # A window whose row COUNT is exactly zero (counts are small integers, subtracted exactly) is empty by construction, so upper == lower there is
        # the true answer, not cancellation: do not send it through the per-row repair loop (audit 05-F10). An exactly-zero difference with a
        # non-empty window (a huge early row swallowing the window's values) stays flagged.
        risky &= ~np.asarray(known_empty, dtype=bool)
    if risky.any():
        # Only the FLAGGED rows are recomputed, which is what the docstring above has always claimed. Passing
        # the whole query made `_direct_window_agg` walk its per-entity / per-query double loop over every row
        # to repair a handful, and a `mean` request pays that twice per horizon (once for sum, once for count),
        # so an H-horizon call spent 2*H full O(n_queries) Python passes on rows whose fast subtraction was fine.
        direct = _direct_window_agg(history_df, entity_col, time_col, query, query_entity_col, horizon, col, fn, rows=risky, history_groups=history_groups)
        win_vals = np.where(risky, np.where(np.isnan(direct), 0.0, direct), win_vals)
    return np.asarray(win_vals, dtype=np.float64)


def _non_nan(window: np.ndarray) -> np.ndarray:
    """The window's non-NaN values as float64 (the additive path and ``leakage_safe_aggregate`` skip NaN the same way; audit 05-F11)."""
    arr = np.asarray(window, dtype=np.float64)
    return np.asarray(arr[~np.isnan(arr)])


def _nan_aware(reduce: Callable[[np.ndarray], Any], empty: float = float("nan"), min_size: int = 1) -> Callable[[np.ndarray], Any]:
    """Wrap ``reduce`` so it sees only non-NaN values and returns ``empty`` when fewer than ``min_size`` remain."""

    def _wrapped(window: np.ndarray) -> Any:
        """Reduce the non-NaN part of ``window``."""
        vals = _non_nan(window)
        return reduce(vals) if vals.size >= min_size else empty

    return _wrapped


_DIRECT_AGG_REDUCTIONS: dict[str, Callable[[np.ndarray], Any]] = {
    "sum": _nan_aware(np.sum, empty=0.0),
    "count": _nan_aware(np.size, empty=0.0),
    "mean": _nan_aware(np.mean),
    "min": _nan_aware(np.min),
    "max": _nan_aware(np.max),
    "median": _nan_aware(np.median),
    "std": _nan_aware(lambda a: np.std(a, ddof=1), min_size=2),
    "var": _nan_aware(lambda a: np.var(a, ddof=1), min_size=2),
}


def _direct_window_agg(
    history_df: pd.DataFrame,
    entity_col: str,
    time_col: str,
    query: pd.DataFrame,
    query_entity_col: str,
    horizon: float,
    col: str,
    fn: str,
    rows: Optional[np.ndarray] = None,
    history_groups: Optional[dict] = None,
) -> np.ndarray:
    """Directly aggregate col over each query row's trailing horizon window from its entity's history, without caching intermediate windows.

    ``rows`` is an optional boolean mask over ``query``; when given, only those rows are computed and the rest
    are left NaN. The sole caller repairs a handful of cancellation-prone rows, so walking the whole frame was
    wasted work.

    ``history_groups`` is an optional caller-owned dict that caches the entity -> history-rows split: empty on the first call it is filled, afterwards reused, so
    the many repair calls of one ``multi_window_aggregate`` run group the history once (24-F38).
    """
    reduce_fn = _DIRECT_AGG_REDUCTIONS.get(fn)
    if history_groups is None:
        history_groups = {}
    if not history_groups:
        history_groups.update({entity: grp for entity, grp in history_df.groupby(entity_col, sort=False)})
    out = np.full(len(query), np.nan)
    # POSITIONS in ``query``, not its index labels: the result is a positional array, and writing it by label raised IndexError for any query whose index
    # was not 0..n-1, and silently mis-placed values when the labels were a permutation of it (found while reading 24-F38).
    query_pos = np.arange(len(query)) if rows is None else np.flatnonzero(np.asarray(rows, dtype=bool))
    if not query_pos.size:
        return out
    query_rows = query.iloc[query_pos]
    cutoffs_all = query_rows[query_entity_col].to_numpy()
    for entity, local_pos in query_rows.groupby(entity_col, sort=False).indices.items():
        entity_history = history_groups.get(entity)
        if entity_history is None or entity_history.empty:
            continue
        times = entity_history[time_col].to_numpy()
        order = np.argsort(times)
        sorted_times = times[order]
        sorted_col = entity_history[col].to_numpy()[order]
        for pos, cutoff in zip(query_pos[local_pos], cutoffs_all[local_pos]):
            lo = np.searchsorted(sorted_times, cutoff - horizon, side="left")
            hi = np.searchsorted(sorted_times, cutoff, side="left")
            if hi > lo:
                # A numpy reduction on the slice, not a per-row `pd.Series` construction inside the loop.
                window = sorted_col[lo:hi]
                out[pos] = reduce_fn(window) if reduce_fn is not None else getattr(pd.Series(window), fn)()
    return out


__all__ = ["multi_window_aggregate"]
