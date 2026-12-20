"""Serial candidate-scoring branch of ``_confirm_predictor.score_candidates``.

The callables that tests patch on ``_confirm_predictor`` (``evaluate_candidates``, ``evaluate_candidate``, ``handle_best_candidate``,
``_prefill_cond_MIs_gpu``) are looked up there at call time and handed in as arguments, so patching that module keeps working.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)


def settled_gains(ctx: Any, feasible_candidates: list) -> "dict[int, float]":
    """The stored partial gain of each candidate ``evaluate_candidate`` would answer with that gain at once whenever it is at most the best gain so far.

    Such a candidate reaches the conditional step (a selected set, not the simple mode) with a cached relevance (no group-aware relevance, not in the confident cache)
    that is positive, or of any value under the fleuret relevance, whose synergy exemption sends a zero relevance to the same step; there a stored running minimum is
    returned without a write when it is at most the best gain, and ``handle_best_candidate`` keeps its best for a gain that does not exceed it. Scoring a candidate
    writes only its own entries and confirmation runs after the round, so these values hold for the whole round. At 100000 x 10000 with the default binning 525554
    of the 544601 calls left after the positive-relevance skip were such zero-relevance candidates, one Python call of 26 arguments each."""
    from .info_theory import get_group_mi

    partial = ctx.partial_gains
    mis = ctx.cached_MIs
    if not ctx.selected_vars or ctx.use_simple_mode or partial is None or mis is None or not hasattr(mis, "get") or get_group_mi() is not None:
        return {}
    any_relevance = str(getattr(ctx, "mrmr_relevance_algo", "")) == "fleuret"  # evaluation._force_conditional_eval: no group payload, so no leak check
    confident = ctx.cached_confident_MIs
    partial_get, mis_get = partial.get, mis.get
    out: "dict[int, float]" = {}
    for cand_idx, X, _nexisting in feasible_candidates:
        stored = partial_get(cand_idx)
        if stored is None or (confident is not None and X in confident):
            continue
        gain = mis_get(X)
        if gain is not None and (any_relevance or gain > 0):
            out[cand_idx] = stored[0]
    return out


_NOT_STORED = (np.nan,)  # what a candidate without a stored partial gain reads as: NaN, which the loop evaluates


def settled_stored_at(ctx: Any, feasible_candidates: list) -> "np.ndarray | None":
    """``[settled_gains(ctx, feasible_candidates).get(c[0], nan) for c in feasible_candidates]`` as a double array (``None`` when no candidate is settled), read with C-level maps.

    The dictionary and the array built from it walked all 10000 feasible candidates of a 100000 x 10000 fit in Python every round (3.9 ms and 1.9 ms, 206 rounds); here the stored gains, the
    cached relevances, their presence and the confident-cache membership are read by ``map`` over the candidates and gathered by ``np.fromiter``, and the settle rule is applied to the arrays."""
    from .info_theory import get_group_mi

    partial = ctx.partial_gains
    mis = ctx.cached_MIs
    if not ctx.selected_vars or ctx.use_simple_mode or partial is None or mis is None or not hasattr(mis, "get") or get_group_mi() is not None:
        return None
    n = len(feasible_candidates)
    if n == 0:
        return None
    try:
        return _settled_arrays(ctx, feasible_candidates, partial, mis, n)
    except (TypeError, ValueError, IndexError):  # a cached value that is no number (None, a short tuple): the dictionary form answers
        settled = settled_gains(ctx, feasible_candidates)
        # Intentional float64: the stored partial gains are doubles, compared with the double best gain as they are
        return np.array([settled.get(c[0], np.nan) for c in feasible_candidates], dtype=np.float64) if settled else None


def _settled_arrays(ctx: Any, feasible_candidates: list, partial: Any, mis: Any, n: int) -> "np.ndarray | None":
    """The body of :func:`settled_stored_at` once its guards passed: the maps and the settle rule (raises on a cached value that is no number)."""
    from itertools import repeat
    from operator import itemgetter

    any_relevance = str(getattr(ctx, "mrmr_relevance_algo", "")) == "fleuret"  # evaluation._force_conditional_eval: no group payload, so no leak check
    ids = list(map(itemgetter(0), feasible_candidates))
    xs = list(map(itemgetter(1), feasible_candidates))
    # Intentional float64: the stored partial gains are doubles, compared with the double best gain as they are
    stored = np.fromiter(map(itemgetter(0), map(partial.get, ids, repeat(_NOT_STORED))), dtype=np.float64, count=n)
    has = np.fromiter(map(mis.__contains__, xs), dtype=bool, count=n)
    if any_relevance:
        keep = has
    else:
        # Intentional float64: the cached relevances, compared with zero as they are
        gains = np.fromiter(map(mis.get, xs, repeat(0.0)), dtype=np.float64, count=n)
        keep = has & (gains > 0)
    confident = ctx.cached_confident_MIs
    if confident is not None and len(confident):
        keep &= ~np.fromiter(map(confident.__contains__, xs), dtype=bool, count=n)
    keep &= np.fromiter(map(partial.__contains__, ids), dtype=bool, count=n)
    if not keep.any():
        return None
    return np.where(keep, stored, np.nan)


def score_candidates_serial(
    ctx: Any,
    feasible_candidates: list,
    best_gain: float,
    best_candidate: Any,
    expected_gains: np.ndarray,
    cached_jmim_MIs: Any,
    jmim_hit_counter: np.ndarray,
    _prefill_cond_MIs_gpu: Callable[..., Any],
    evaluate_candidate: Callable[..., Any],
    handle_best_candidate: Callable[..., Any],
) -> tuple:
    """Score ``feasible_candidates`` one by one on the calling thread (with the batched-GPU conditional-MI pre-fill); returns ``(best_gain, best_candidate, run_out_of_time)``."""
    selected_vars = ctx.selected_vars
    use_simple_mode = ctx.use_simple_mode
    cached_MIs = ctx.cached_MIs
    cached_cond_MIs = ctx.cached_cond_MIs
    entropy_cache = ctx.entropy_cache
    y = ctx.y
    factors_data = ctx.factors_data
    factors_nbins = ctx.factors_nbins
    factors_names = ctx.factors_names
    classes_y = ctx.classes_y
    classes_y_safe = ctx.classes_y_safe
    freqs_y = ctx.freqs_y
    use_gpu = ctx.use_gpu
    freqs_y_safe = ctx.freqs_y_safe
    partial_gains = ctx.partial_gains
    baseline_npermutations = ctx.baseline_npermutations
    mrmr_relevance_algo = ctx.mrmr_relevance_algo
    mrmr_redundancy_algo = ctx.mrmr_redundancy_algo
    max_veteranes_interactions_order = ctx.max_veteranes_interactions_order
    cached_confident_MIs = ctx.cached_confident_MIs
    max_runtime_mins = ctx.max_runtime_mins
    start_time = ctx.start_time
    min_relevance_gain = ctx.min_relevance_gain
    verbose = ctx.verbose
    ndigits = ctx.ndigits
    random_seed = ctx.random_seed

    run_out_of_time = False

    # Batched-GPU conditional-MI cache pre-fill for the SERIAL path (default ON; env kill-switch MLFRAME_MRMR_GPU_CMI=0). Same win as the parallel wiring in
    # _evaluate_candidates_inner: pre-populate the shared python ``cached_cond_MIs``
    # with batched I(X; Y | Z) so the @njit evaluate_gain loop hits the cache and
    # skips the serial scalar conditional_mi. Unlike the parallel path (which writes a per-worker numba dict to avoid a concurrent "dict changed size" race), the
    # serial loop has NO concurrent iteration, so writing the plain python dict in place BEFORE the loop is race-free. The helper reuses the exact arr2str key format
    # and the same size/HW dispatch + SU/JMIM/order-1 gating; bit-parity kernel => selection unchanged; any failure / non-eligible regime is a silent no-op (scalar
    # path).
    _prefill_cond_MIs_gpu(
        workload=feasible_candidates,
        y=y,
        factors_data=factors_data,
        factors_nbins=factors_nbins,
        selected_vars=selected_vars,
        cached_cond_MIs=cached_cond_MIs,
        use_simple_mode=use_simple_mode,
        mrmr_relevance_algo=mrmr_relevance_algo,
        max_veteranes_interactions_order=max_veteranes_interactions_order,
        record=getattr(ctx, "cond_mi_prefilled", None),
    )

    from ._relevance_prefill_gpu import prefill_relevance_mis

    prefill_relevance_mis(feasible_candidates, factors_data, factors_nbins, classes_y, freqs_y, cached_MIs, cached_confident_MIs, use_gpu)

    # The positions are visited in order; a settled one whose stored gain is at most the current best is skipped (evaluate_candidate would return that gain, which cannot
    # beat it). The best only grows, so the positions left to visit are listed as an array, again from the next position each time the best rises: a round after a failed
    # confirmation restarts from a low best, and walking all 10000 positions in Python each of the 206 rounds of a 100000 x 10000 fit cost more than the evaluations.
    # NaN where nothing is settled (a NaN is evaluated, as a stored NaN is).
    stored_at = settled_stored_at(ctx, feasible_candidates)
    todo = _left_to_visit(stored_at, best_gain, 0, len(feasible_candidates))
    k = 0
    while k < len(todo):
        pos = int(todo[k])
        k += 1
        cand_idx, X, nexisting = feasible_candidates[pos]
        if stored_at is not None and best_gain is not None and stored_at[pos] <= best_gain:
            continue
        best_before = best_gain

        current_gain, _sink_reasons = evaluate_candidate(
            cand_idx=cand_idx,
            X=X,
            y=y,
            nexisting=nexisting,
            best_gain=best_gain,
            factors_data=factors_data,
            factors_nbins=factors_nbins,
            factors_names=factors_names,
            classes_y=classes_y,
            classes_y_safe=classes_y_safe,
            freqs_y=freqs_y,
            use_gpu=use_gpu,
            freqs_y_safe=freqs_y_safe,
            partial_gains=partial_gains,
            baseline_npermutations=baseline_npermutations,
            mrmr_relevance_algo=mrmr_relevance_algo,
            mrmr_redundancy_algo=mrmr_redundancy_algo,
            max_veteranes_interactions_order=max_veteranes_interactions_order,
            expected_gains=expected_gains,
            selected_vars=selected_vars,
            cached_MIs=cached_MIs,
            cached_confident_MIs=cached_confident_MIs,
            cached_cond_MIs=cached_cond_MIs,
            cached_jmim_MIs=cached_jmim_MIs,
            jmim_hit_counter=jmim_hit_counter,
            entropy_cache=entropy_cache,
            verbose=verbose,
            ndigits=ndigits,
            use_simple_mode=use_simple_mode,
            random_seed=random_seed,
        )

        best_gain, best_candidate, run_out_of_time = handle_best_candidate(
            current_gain=current_gain,
            best_gain=best_gain,
            X=X,
            best_candidate=best_candidate,
            factors_names=factors_names,
            max_runtime_mins=max_runtime_mins,
            start_time=start_time,
            min_relevance_gain=min_relevance_gain,
            verbose=verbose,
            ndigits=ndigits,
        )

        if run_out_of_time:
            if verbose:
                logger.info("Time limit exhausted. Finalizing the search...")
            break
        if stored_at is not None and best_gain is not None and (best_before is None or best_gain != best_before):
            todo = _still_to_visit(stored_at, best_gain, todo, k, pos + 1, len(feasible_candidates))
            k = 0

    return best_gain, best_candidate, run_out_of_time


def _left_to_visit(stored_at: "np.ndarray | None", best_gain: Any, start: int, n: int) -> Any:
    """The positions from ``start`` a candidate of which may beat ``best_gain``: all of them without stored gains or a best, else those whose stored gain is not at most the best."""
    if stored_at is None or best_gain is None:
        return range(start, n)
    return start + np.flatnonzero(~(stored_at[start:] <= best_gain))


def _still_to_visit(stored_at: np.ndarray, best_gain: Any, todo: Any, k: int, start: int, n: int) -> Any:
    """:func:`_left_to_visit` after the best rose, filtering what was still to visit instead of every later position.

    A position already dropped had a stored gain at most an earlier best, so at most the risen one too; the unvisited rest of an array ``todo`` (ascending, from
    ``start``) is therefore the whole candidate list. At 100000 x 10000 the best rose 10213 times, each rescan of the remaining positions costing 27 us."""
    if not isinstance(todo, np.ndarray):
        return _left_to_visit(stored_at, best_gain, start, n)
    rest = todo[k:]
    return rest[~(stored_at[rest] <= best_gain)]
