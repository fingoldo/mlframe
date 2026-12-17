"""Operand-pool feed-forward cap + batch pair-MI computation + order-2 maxT floor stage of ``MRMR._run_fe_step``.

Carved verbatim from ``_step_core.py`` to keep that module under the 1k-LOC ceiling. ``compute_pair_mis_and_floor`` runs the engineered-operand feed-forward
cap, the batch/per-pair joint-MI computation (CUDA/CPU dispatch + legacy joblib fallback, populating ``cached_MIs`` in place), the order-2 Westfall-Young maxT
permutation-null floor, and the "auto" prevalence MM-debias bias fill. The lazy ``..mrmr`` imports are done in-body exactly as in the inline block (the
mrmr<->this-package import cycle forbids a top-level import). Selection is byte-for-byte identical to the inline block.

Returns ``(numeric_vars_to_consider, _eng_cap, _pair_maxt_floor, _pair_mm_bias, _prevalence_debias_auto)``; ``cached_MIs`` is mutated in place.
"""
from __future__ import annotations

import logging
from mlframe.utils.log_throttle import log_throttle
import os
from itertools import combinations
from time import perf_counter
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from joblib._parallel_backends import LokyBackend

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")

from .._mrmr_fe_step_helpers import compute_pair_maxt_floor
from .._joblib_safe import disable_cuda_in_worker
from .._fe_family_timing import record_fe_family_wall
from mlframe.utils.gpu_sync import synchronize_gpu_if_available
from mlframe.feature_selection.filters._lazy_host_codes import shape_of
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

# Measured floor (7-site joblib.Parallel audit) for the loky pool built below: at the realistic ``fe_npermutations=3`` production regime, the pool LOSES to serial
# at every pair count tested - n_pairs=190 -> 0.03x, n_pairs=4950 -> 0.22-0.38x, n_pairs=20000 -> 0.21x - with no crossover found across that range. The pool's
# per-pair cost scales with ``fe_npermutations`` (each pair runs a full ``mi_direct`` permutation test), so a high-enough budget should eventually amortise the
# loky spawn/pickle overhead even though no tested n_pairs did; 20 is a conservative floor extrapolated well above the tested 3-permutation regime (not itself
# measured to win - if a future workload legitimately needs a much larger fe_npermutations, re-bench before trusting this floor at that scale). Below the floor,
# the loky pool is skipped and the existing serial ``compute_pairs_mis`` per-pair sweep runs instead (identical results, no pool-construction overhead).
_LOKY_POOL_MIN_FE_NPERMUTATIONS = 20


# Two different bounds, and they must differ: joblib's ``timeout=`` is per DISPATCHED TASK, the outer watchdog below bounds the whole call INCLUDING pool spawn.
# Giving both the same 300s meant the outer clock - which starts first - always won, so joblib's task timeout never fired and a merely slow pool was abandoned
# wholesale with all of its finished work discarded. The task bound now fires first and raises inside ``Parallel``, which shuts its own pool down; the outer one
# only covers a hang during spawn, before any task exists.
_LOKY_TASK_TIMEOUT = 300
_LOKY_POOL_SPAWN_GRACE = 120
_LOKY_POOL_WALL_CLOCK_TIMEOUT = _LOKY_TASK_TIMEOUT + _LOKY_POOL_SPAWN_GRACE


def _kill_reusable_loky_workers() -> bool:
    """Terminate the workers of joblib's reusable loky executor; True when the kill was issued.

    joblib's loky backend reuses one process pool, so a pool abandoned by the watchdog keeps its workers running - and computing - after the caller has moved on;
    the njit_parallel retry would then start on every core while they still hold them, a 2x oversubscription that makes the recovery slower than the pool it
    recovers from. Best-effort: an older joblib, or a loky that is not the active backend, simply leaves nothing to kill.
    """
    try:
        from joblib.externals.loky import get_reusable_executor  # vendored-ok: must be the executor instance joblib itself uses

        get_reusable_executor().shutdown(kill_workers=True)
        return True
    except Exception as exc:
        # best-effort: worker teardown at shutdown; a failure only leaves idle loky workers alive until process exit.
        logger.debug("could not terminate the reusable loky workers (%s: %s); they may linger.", type(exc).__name__, exc)
        return False


def _prefill_cached_pair_mis(
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    mi_values: np.ndarray,
    cached_MIs: dict,
    cached_confident_MIs: dict,
) -> int:
    """Write batch pair MIs into ``cached_MIs`` under canonical ``(low, high)`` keys, skipping known pairs; return how many.

    The candidate-pair pool comes from iterating ``numeric_vars_to_consider``, a set that is rebuilt every FE step and whose iteration order is not ascending once
    it mixes small raw indices with large later-appended engineered ones, and the batch dispatchers take pairs by position in that order. Without canonicalising,
    the same logical pair lands under both ``(a, b)`` and ``(b, a)`` in this fit-persistent dict: ranked twice, and missed by the next step's de-dup. Every prefill
    site goes through this one function so the canonicalisation cannot be dropped at one of them.
    """
    written = 0
    a, b = np.asarray(pair_a), np.asarray(pair_b)
    # canonical (low, high) keys and the values as Python scalars in two array calls, then one dict pass (a per-pair ``tuple(sorted(...))`` was seconds at 500000 pairs); same keys, same first-write-wins
    # Intentional float64: the pair MI values are exported as Python floats (doubles)
    for key, value in zip(zip(np.minimum(a, b).tolist(), np.maximum(a, b).tolist()), np.asarray(mi_values, dtype=np.float64).tolist()):
        if key not in cached_confident_MIs and key not in cached_MIs:
            cached_MIs[key] = value
            written += 1
    return written


def batch_covers_every_pair(pair_a: np.ndarray, pair_b: np.ndarray, ids: np.ndarray) -> bool:
    """True when the batch pairs ``(pair_a, pair_b)`` are every unordered pair of the distinct ``ids`` exactly once, so after :func:`_prefill_cached_pair_mis` every pair of ``ids`` has its MI cached."""
    a = np.asarray(pair_a, dtype=np.int64).ravel()
    b = np.asarray(pair_b, dtype=np.int64).ravel()
    ids = np.unique(np.asarray(ids, dtype=np.int64))
    k = int(ids.size)
    if a.shape != b.shape or int(a.size) != k * (k - 1) // 2 or a.size == 0:
        return False
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    if bool((lo == hi).any()) or not (bool(np.isin(lo, ids).all()) and bool(np.isin(hi, ids).all())):
        return False
    rank_lo, rank_hi = np.searchsorted(ids, lo), np.searchsorted(ids, hi)
    return int(np.unique(rank_lo * k + rank_hi).size) == int(a.size)


def all_pairs_cached(ids: Any, cached_MIs: dict, cached_confident_MIs: dict) -> bool:
    """True when every pair of ``ids`` has its MI under the canonical sorted key (the key ``_prefill_cached_pair_mis`` and ``compute_pairs_mis`` write).

    ``ids`` is a set whose iteration order is not ascending once small raw indices mix with later engineered ones, so a pair read off ``combinations(ids, 2)`` is looked up sorted: the unsorted
    lookup missed pairs the batch precompute had filled, and a loky process pool (9 s of worker start-up) was spawned to compute nothing."""
    return all((k in cached_MIs or k in cached_confident_MIs) for k in (tuple(sorted(p)) for p in combinations(ids, 2)))


def _use_serial_pair_sweep(n_jobs: int, n_pairs: int, below_perm_floor: bool, pairs_all_cached) -> tuple[bool, bool]:
    """Return ``(run_serial, all_pairs_cached)``; ``pairs_all_cached`` is a zero-argument callable scanning the pair cache.

    The scan walks all C(k, 2) pairs, so it runs only when the cheap predicates have not already chosen the serial sweep; otherwise
    ``all_pairs_cached`` is reported as False (it only feeds a log line on the serial path).
    """
    if n_jobs <= 1 or n_pairs < max(2, n_jobs) or below_perm_floor:
        return True, False
    all_cached = n_pairs > 0 and bool(pairs_all_cached())
    return all_cached, all_cached


@fe_timed("stage:pair_mis_and_floor")
def compute_pair_mis_and_floor(
    self,
    *,
    data: np.ndarray, cols: list[str], nbins: np.ndarray, X: Any,
    classes_y: np.ndarray, classes_y_safe: np.ndarray, freqs_y: np.ndarray,
    target_indices: np.ndarray,
    cached_MIs: dict, cached_confident_MIs: dict,
    numeric_vars_to_consider: set,
    _prevalence_debias_auto: bool,
    n_jobs: int, prefetch_factor: int, parallel_kwargs: dict,
    fe_min_nonzero_confidence: float, fe_npermutations: int,
    fe_min_pair_mi: float, fe_min_pair_mi_prevalence: float,
    verbose: int,
) -> tuple:
    """Compute pair MIs + the order-2 maxT floor for the FE candidate pool. ``cached_MIs`` mutated in place."""
    compute_pairs_mis, tqdmu, _lazy_chunks, _MRMR_BATCH_PRECOMPUTE_MIN_PAIRS, _eng_cap, numeric_vars_to_consider, n_pairs, _BATCH_PRECOMPUTE_ENABLED, _batch_prefill_count, _exhaustive_backend = _compute_pair_mis_and_floor_part3(
        self, numeric_vars_to_consider, cols, cached_MIs, verbose,
    )
    _batch_precompute_t0 = perf_counter()
    _pairs_covered = False  # every pair of the pool has its MI from the batch (then the legacy sweep has nothing to compute)
    if _BATCH_PRECOMPUTE_ENABLED and n_pairs >= _MRMR_BATCH_PRECOMPUTE_MIN_PAIRS:
        try:
            from mlframe.feature_selection.filters.batch_pair_mi_gpu import dispatch_batch_pair_mi_chunked

            _ids_arr = np.fromiter(numeric_vars_to_consider, dtype=np.int64, count=len(numeric_vars_to_consider))
            _pair_a_arr, _pair_b_arr, _pair_mi_batch, _backend_counts = dispatch_batch_pair_mi_chunked(
                factors_data=data,
                ids=_ids_arr,
                nbins=nbins,
                classes_y=classes_y,
                freqs_y=freqs_y,
                force_backend=_exhaustive_backend,
            )
            # Populate cached_MIs to short-circuit compute_pairs_mis's per-pair mi_direct call.
            # Skip pairs already in cached_confident_MIs (those had a confident permutation outcome).
            _n_pairs_batch = int(_pair_a_arr.shape[0])
            _batch_prefill_count += _prefill_cached_pair_mis(_pair_a_arr, _pair_b_arr, _pair_mi_batch, cached_MIs, cached_confident_MIs)
            _pairs_covered = batch_covers_every_pair(_pair_a_arr, _pair_b_arr, _ids_arr)
            if verbose:
                _backend_summary = ", ".join(f"{k}={v}" for k, v in sorted(_backend_counts.items()))
                logger.debug(
                    "MRMR FE: batch-prefilled %d/%d pair MIs via [%s] backend chunk(s) (permutation test skipped for these pairs)",
                    _batch_prefill_count, _n_pairs_batch, _backend_summary,
                )
        except Exception as _exc:
            # WARNING, not gated on ``verbose``: this used to be ``if verbose:``, so on a default ``verbose=0`` fit (the wellbore production config) a real batch-precompute
            # failure was completely SILENT - live-reproduced at n=3M/p=423: this path failed with no trace in the log, the downstream loky pool then also timed out, and the
            # fit fell all the way to the legacy per-pair sweep with zero diagnostic evidence of why. A failure this consequential (it decides between a sub-minute batched
            # pass and an hours-long serial one) must always be visible, matching every other WARNING-level log in this module.
            logger.warning(
                "MRMR FE: dispatch_batch_pair_mi_chunked failed (%s: %s); falling back to legacy per-pair path "
                "[n_pairs=%d, n_rows=%d, n_classes_y=%d]",
                type(_exc).__name__, _exc,
                n_pairs, int(data.shape[0]) if hasattr(data, "shape") else -1,
                int(freqs_y.shape[0]) if hasattr(freqs_y, "shape") else -1,
            )
    record_fe_family_wall("pairwise_mi_batch_precompute", perf_counter() - _batch_precompute_t0)

    _pair_maxt_floor, _pair_mm_bias, _prevalence_debias_auto = _compute_pair_mis_and_floor_part2(
        fe_npermutations, n_jobs, n_pairs, numeric_vars_to_consider, cached_MIs, cached_confident_MIs, verbose, compute_pairs_mis, tqdmu, data,
        target_indices, nbins, classes_y, classes_y_safe, freqs_y, fe_min_nonzero_confidence, fe_min_pair_mi, fe_min_pair_mi_prevalence, prefetch_factor,
        parallel_kwargs, _lazy_chunks, self, _prevalence_debias_auto, pairs_covered=_pairs_covered,
    )

    return numeric_vars_to_consider, _eng_cap, _pair_maxt_floor, _pair_mm_bias, _prevalence_debias_auto


def _compute_pair_mis_and_floor_part3(self: Any, numeric_vars_to_consider: set, cols: list[str], cached_MIs: dict, verbose: int) -> tuple[Any, ...]:
    """Extracted block of ``compute_pair_mis_and_floor`` (part 3); returns the names the caller still uses."""
    # Lazy import: ``.mrmr`` re-imports this package at its bottom for method binding -> a top-level
    # ``from ..mrmr import ...`` here would create a hard import cycle (see _step_core).
    from ..mrmr import compute_pairs_mis, tqdmu
    from mlframe.feature_selection.filters.mrmr.shared import (
        lazy_chunks as _lazy_chunks,
        MRMR_BATCH_PRECOMPUTE_MIN_PAIRS as _MRMR_BATCH_PRECOMPUTE_MIN_PAIRS,
    )

    # ENGINEERED-OPERAND FEED-FORWARD CAP. At FE step k>1 the operand pool now also carries the engineered columns selected by the prior step(s) (their cols-space
    # indices are promoted into ``selected_vars`` at this function's bottom and re-confirmed by the next screening pass). Feeding them back lets the pair search build
    # COMPOSITES of two engineered features - e.g. the additive ``add(div(sqr(a),abs(b)), mul(log(c),sin(d)))`` that captures ~the entire deterministic signal. But
    # engineered columns accumulate across steps, so an uncapped feed-forward makes the O(k^2) pair count blow up. Keep only the top-K engineered operands BY THEIR
    # MARGINAL SCREENING MI (``cached_MIs[(idx,)]``, populated by screen_predictors for every selected var); the rest still reach
    # ``support_`` - they just don't seed further composites. ``fe_max_engineered_operands``:
    # 0 -> raw-only pool (legacy, no composites), <0 -> no cap, >0 -> top-K cap.
    # feature_names_in_ is an ndarray; "or []" would test truthiness and raise on a multi-element array.
    _raw_name_set = set(getattr(self, "feature_names_in_", []))
    _eng_cap = int(getattr(self, "fe_max_engineered_operands", 8))
    _engineered_in_pool = [v for v in numeric_vars_to_consider if cols[v] not in _raw_name_set]
    # ESCALATION FEATURES ARE TERMINAL - never feed them forward as composite operands (F2 rescue). An ``esc_*`` escalation feature (orth-poly / adaptive-Fourier pair
    # warp) already captures a genuine richer-basis interaction the library could not express; nesting it INTO a further pair composite (the feed-forward built
    # ``div(log(esc_poly_legendre_mul(a,b)),exp(mul(prewarp(c),prewarp(d))))`` on F2) fuses two INDEPENDENT additive terms of the target into a single ratio whose
    # joint MI tops the greedy ranking, so MRMR then DROPS the clean raw predictors and the standalone captures - measured on F2: the standalone esc_poly(a,b) is a
    # +0.05 downstream R^2 WIN (raw c,d,f 0.943 -> +a**2/b 0.995), but the fed-forward nested form REGRESSES it to 0.864 by restructuring the selection. The
    # escalation feature stays selected (reaches ``support_``); it just does not seed further composites. Gated on ``fe_escalation_feedforward_enable`` (default OFF -
    # terminal is the safe default).
    if not bool(getattr(self, "fe_escalation_feedforward_enable", False)):
        _esc_idx = {
            v
            for v in _engineered_in_pool
            if str(cols[v]).startswith("esc_") or "esc_poly_" in str(cols[v]) or "esc_fourier_" in str(cols[v]) or "esc_chirp_" in str(cols[v])
        }
        if _esc_idx:
            numeric_vars_to_consider = set(numeric_vars_to_consider) - _esc_idx
            _engineered_in_pool = [v for v in _engineered_in_pool if v not in _esc_idx]
    if _engineered_in_pool and _eng_cap >= 0:
        if _eng_cap == 0:
            _keep_eng: set = set()
        else:
            # Rank by marginal MI desc; missing single-var MI sorts last. Tie-break on the var index so the cap survivors are deterministic (the pool derives from a set,
            # whose iteration order is not stable across processes - without the secondary key equal-MI operands kept an arbitrary, irreproducible subset).
            _ranked = sorted(_engineered_in_pool, key=lambda v: (-cached_MIs.get((v,), 0.0), v))
            _keep_eng = set(_ranked[:_eng_cap])
        _drop_eng = set(_engineered_in_pool) - _keep_eng
        if _drop_eng:
            numeric_vars_to_consider = set(numeric_vars_to_consider) - _drop_eng
            if verbose:
                logger.info(
                    "MRMR FE feed-forward: kept top %d engineered operand(s) by marginal MI for composite pairing, "
                    "dropped %d below fe_max_engineered_operands=%d to bound the pair count (they remain selected).",
                    len(_keep_eng), len(_drop_eng), _eng_cap,
                )

    # `combinations(...)` is consumed lazily by tqdmu (small path) or by `_lazy_chunks` (large path). Pair count is closed-form, avoiding `list(combinations(...))`
    # materialisation (O(k^2) tuples, ~300 MB at k=5000) before chunking even starts.
    _k = len(numeric_vars_to_consider)
    n_pairs = (_k * (_k - 1)) // 2

    if verbose:
        logger.debug("Feature Engineering: Computing MIs of %d most prospective feature pairs...", n_pairs)

    # ---------------------------------------------------------------------------------------------------------------
    # Layer 3 pre-batch: compute pair MIs for every (a, b) in numeric_vars_to_consider via dispatch_batch_pair_mi_chunked (CUDA / CPU njit prange by size, RAM-bounded
    # row-block chunking). Pre-fills cached_MIs[pair] so the per-pair compute_pairs_mis loop below skips the permutation-test branch entirely (since "pair in
    # cached_MIs" short-circuits at feature_engineering.py:394).
    #
    # Semantic change vs the legacy path: pairs no longer go through the permutation-test confidence filter (min_nonzero_confidence). The raw original_mi is used as
    # the FE-pair signal. Bench (commit 57f772c) shows 10-30x speedup over the per-pair joblib loop; downstream MRMR FE pair selection is regression-validated by the
    # MRMR test suite. Disable by setting MLFRAME_MRMR_BATCH_PAIR_MI=0 (the env-var is the emergency rollback knob).
    #
    # NO POOL-SIZE CAP (removed): the legacy ~35s/pair per-pair joblib fallback was previously forced whenever the pool exceeded a flat 200-column ceiling
    # (``_MRMR_BATCH_PRECOMPUTE_MAX_K``), which made a realistic several-hundred-column production pool fall off a catastrophic-runtime cliff (observed: hours where a
    # few minutes was achievable). ``dispatch_batch_pair_mi_chunked`` enumerates the C(k,2) pair space in RAM-bounded row-block chunks (never materialising the full
    # pair-index arrays), so the fast batched path is now ALWAYS used regardless of pool width - there is no width at which this falls back to the slow path for
    # pool-size reasons. Note this does not (and cannot) make an EXHAUSTIVE pairwise sweep sub-quadratic: at true extreme width (10^5-10^6 raw columns) C(k,2) itself
    # is intractable, which is what ``sis_screen_threshold`` (Gate A, ``_mrmr_sis_screen.py``) exists to bound BEFORE this stage ever runs - see that module's
    # docstring.
    #
    # Guards:
    #   * n_pairs < _MRMR_BATCH_PRECOMPUTE_MIN_PAIRS: pair count too small to amortise the dispatcher overhead.
    #   * Any backend failure (CUDA driver hiccup, dtype mismatch): logged WARN, fall through to legacy path.
    # Accept the common truthy/falsy spellings rather than require the operator to remember the exact literals we sliced earlier. Empty / missing env var defaults to
    # ENABLED (the new behaviour).
    _BATCH_PRECOMPUTE_ENABLED = os.environ.get(
        "MLFRAME_MRMR_BATCH_PAIR_MI", "1",
    ).strip().lower() not in ("0", "false", "no", "off", "")
    _batch_prefill_count = 0
    # SECOND FUNNEL STAGE: when the synergy bootstrap selected the GPU-exhaustive sweep it set ``self._fe_synergy_exhaustive_active_`` - FORCE the cuda backend so the
    # full C(p,2) joint-MI sweep over ALL raw numeric columns runs on the measured CUDA kernel (the only path that recovers a balanced L=0 interaction). The
    # exhaustive decision already verified GPU availability + budget. With the pool-size cap removed, exhaustive mode no longer needs to "bypass" anything - it only
    # forces the backend choice.
    _exhaustive_active = bool(getattr(self, "_fe_synergy_exhaustive_active_", False))
    # When exhaustive is active, run the full C(p,2) sweep on the measured CUDA kernel where a GPU is present, else on the CPU njit-prange backend
    # (decide_exhaustive_sweep made the choice hardware-independent, so a GPU-less host runs exhaustive on CPU rather than silently dropping to the lossy pre-rank -
    # otherwise a balanced L=0 interaction feature would exist only on CUDA hosts).
    _exhaustive_backend = None
    if _exhaustive_active:
        try:
            from mlframe.feature_selection.filters.batch_pair_mi_gpu import _CUDA_AVAIL
        except ImportError as e:
            logger.warning("batch_pair_mi_gpu._CUDA_AVAIL import failed: %s", e)
            _CUDA_AVAIL = False
        _exhaustive_backend = "cuda" if _CUDA_AVAIL else "njit_parallel"
    return compute_pairs_mis, tqdmu, _lazy_chunks, _MRMR_BATCH_PRECOMPUTE_MIN_PAIRS, _eng_cap, numeric_vars_to_consider, n_pairs, _BATCH_PRECOMPUTE_ENABLED, _batch_prefill_count, _exhaustive_backend


def _compute_pair_mis_and_floor_part2(
    fe_npermutations: int, n_jobs: int, n_pairs: Any, numeric_vars_to_consider: set, cached_MIs: dict, cached_confident_MIs: dict, verbose: int,
    compute_pairs_mis: Any, tqdmu: Any, data: np.ndarray, target_indices: np.ndarray, nbins: np.ndarray, classes_y: np.ndarray, classes_y_safe: np.ndarray,
    freqs_y: np.ndarray, fe_min_nonzero_confidence: float, fe_min_pair_mi: float, fe_min_pair_mi_prevalence: float, prefetch_factor: int,
    parallel_kwargs: dict, _lazy_chunks: Any, self: Any, _prevalence_debias_auto: bool, pairs_covered: bool = False,
) -> tuple[Any, ...]:
    """Extracted block of ``compute_pair_mis_and_floor`` (part 2); returns the names the caller still uses."""
    # SKIP THE LOKY POOL when the batch precompute above already covers every pair. With With the old pair-count cap removed, the batch precompute now runs
    # unconditionally at n_pairs>=8 and - confirmed live (verbose repro, n=8000/p=249/n_pairs=31125): "batch-prefilled 31125/31125 pair MIs" - routinely covers 100%
    # of the pool, leaving NOTHING for the sweep below to compute. Spinning up a loky PROCESS pool when there is zero real work is not just wasted overhead: it was
    # the exact spot a cold-cache multi-worker pool spawn was observed to take the full 300s watchdog bound (see the watchdog comment below) before falling back to a
    # serial pass that then finds nothing to do either. Routing a fully-precomputed pool to the SERIAL branch is safe and cheap regardless of ``n_jobs``/``n_pairs``:
    # ``compute_pairs_mis`` already skips every pair already in ``cached_MIs``/``cached_confident_MIs`` (see ``test_pair_mi_legacy_sweep_cache_starved.py``), so the
    # serial pass is just a fast membership scan, not a compute pass. Realistically thousands-to-low-hundred-thousands pairs at this stage (the operand-pool PAIR
    # stage, already bounded by the upstream operand caps - not the raw-column count). Parallelise whenever (a) more than one worker is configured and
    # (b) we have at least n_jobs pairs to spread; per-pair MI compute is
    # ~35 s with default fe_npermutations on a wide frame, so parallel overhead is amortised even at very small _k. Previously this took the single-thread branch up
    # to _k=50 (1225 pairs), serialising what should be a 4-minute job into ~1 h on a 16-core box.
    _legacy_sweep_t0 = perf_counter()
    _below_perm_floor = fe_npermutations < _LOKY_POOL_MIN_FE_NPERMUTATIONS
    _run_serial, _all_pairs_precomputed = _use_serial_pair_sweep(
        n_jobs, n_pairs, _below_perm_floor, lambda: all_pairs_cached(numeric_vars_to_consider, cached_MIs, cached_confident_MIs)
    )
    # the batch gave every pair its MI and every operand has its own: the sweep would only look each pair up (0.72 s of dict lookups over 499500 pairs at 100000 x 1000)
    _nothing_to_compute = pairs_covered and all(((v,) in cached_MIs or (v,) in cached_confident_MIs) for v in numeric_vars_to_consider)
    if _nothing_to_compute:
        if verbose:
            logger.info("MRMR FE: all %d prospective pair MIs and their operands' MIs are cached by the batch precompute; no sweep.", n_pairs)
    elif _run_serial:
        if verbose and _below_perm_floor and not _all_pairs_precomputed and n_jobs > 1 and n_pairs >= max(2, n_jobs):
            logger.debug(
                "MRMR FE: fe_npermutations=%d < %d -- the loky pair-MI pool never wins at this budget "
                "(measured 0.03-0.38x across n_pairs=190..20000 at fe_npermutations=3); running serial instead.",
                fe_npermutations, _LOKY_POOL_MIN_FE_NPERMUTATIONS,
            )
        if verbose and _all_pairs_precomputed:
            logger.info("MRMR FE: all %d prospective pair MIs already cached by the batch precompute; skipping the loky pool.", n_pairs)
        compute_pairs_mis(
            all_pairs=tqdmu(
                combinations(numeric_vars_to_consider, 2),
                total=n_pairs,
                desc="getting pairs MIs",
                leave=False,
                mininterval=5,
                disable=not verbose,
            ),
            data=data,
            target_indices=target_indices,
            nbins=nbins,
            classes_y=classes_y,
            classes_y_safe=classes_y_safe,
            freqs_y=freqs_y,
            fe_min_nonzero_confidence=fe_min_nonzero_confidence,
            fe_npermutations=fe_npermutations,
            cached_confident_MIs=cached_confident_MIs,
            cached_MIs=cached_MIs,
            fe_min_pair_mi=fe_min_pair_mi,
            fe_min_pair_mi_prevalence=fe_min_pair_mi_prevalence,
        )
    else:
        chunk_size = max(1, n_pairs // (n_jobs * prefetch_factor))
        # BACKEND FIX (wellbore diag): the per-chunk ``compute_pairs_mis`` body is GIL-bound CPU work - it calls ``mi_direct`` per pair (joint plug-in MI + the
        # analytic/permutation null over ``fe_npermutations`` shuffles), all in Python/numpy/njit-with-the-GIL-held-at-the-dispatch-boundary. Under the wellbore's
        # ``parallel_kwargs={'backend':'threading'}`` the whole chunk list serialised onto ONE core (py-spy: MainThread stuck in joblib ``_retrieve`` sleep-poll at ~1.1
        # cores for ~42 min); GPU util was 0% because at the ~30k prospective-pair subsample the dense-cell ANALYTIC MI null (n>=25k) is taken - pure CPU, no CUDA.
        #
        # Route to a loky PROCESS pool for real multi-core parallelism, with every worker forced CPU-ONLY via ``initializer=disable_cuda_in_worker``
        # (CUDA_VISIBLE_DEVICES="") so no worker grabs a ~250 MB cupy context - mirroring the ``run_polynom_pair_fe`` loky-CPU-only fix (commit 0476d8aa). This is
        # selection-equivalent: ``compute_pairs_mis`` caches only the DETERMINISTIC ``original_mi`` (the confidence is discarded), and at this n the analytic null path is
        # CUDA-independent, so CPU-only workers compute the identical pair-MI dict the threading/serial baseline does.
        #
        # We build a ``LokyBackend`` INSTANCE (not ``backend="loky"``) because in joblib 1.5.x ``initializer`` / ``inner_max_num_threads`` are honoured ONLY when set on
        # the backend object - passed to ``Parallel(...)`` directly they are silently dropped. Calling ``joblib.Parallel`` here (not ``parallel_run``) because
        # ``parallel_run`` does ``"dask" in backend`` which raises on a backend instance. Memmapping of the large ``data`` array is preserved (LokyBackend forwards to the
        # memmapping executor). ``inner_max_num_threads=1`` stops N worker processes each spawning N numba/BLAS threads and oversubscribing the box.
        #
        # ``max_nbytes`` is stripped, NOT forwarded: ``parallel_kwargs``'s ``max_nbytes=MAX_JOBLIB_NBYTES`` (1e3 bytes) is tuned for the ``backend="threading"`` branch,
        # where the constructor's own comment (``_mrmr_class.py``) documents it as a silently-ignored no-op. That no-op assumption does NOT hold here: this is a REAL loky
        # PROCESS backend, where joblib auto-memmaps every argument over ``max_nbytes`` bytes - at a 1 KB bar that is ``nbins``/``classes_y``/``freqs_y`` on every
        # dispatch, not just the intentionally-memmapped multi-GB ``data`` matrix. Omitting the key lets joblib's own built-in default (``'1M'``) govern instead, which
        # still memmaps ``data`` (far past 1 MB) but stops needlessly memmap-spilling every few-KB argument to a temp file.
        _extra_kwargs = {k: v for k, v in parallel_kwargs.items() if k not in ("backend", "max_nbytes")}
        _compute_pair_mis_and_floor_part1(
            data, n_jobs, verbose, _extra_kwargs, _lazy_chunks, numeric_vars_to_consider, chunk_size, compute_pairs_mis, target_indices, nbins, classes_y,
            classes_y_safe, freqs_y, fe_min_nonzero_confidence, fe_npermutations, cached_confident_MIs, cached_MIs, fe_min_pair_mi, fe_min_pair_mi_prevalence,
            n_pairs, tqdmu,
        )
    synchronize_gpu_if_available()
    record_fe_family_wall("pairwise_mi_legacy_sweep", perf_counter() - _legacy_sweep_t0)

    # ---------------------------------------------------------------------------------------------------------------
    # ORDER-2 Westfall-Young maxT permutation-null floor on the PROSPECTIVE-PAIR JOINT MI. The gating loop below ranks O(p^2) candidate pairs by JOINT MI(x_i, x_j;
    # y); at high p the MAX joint MI over PURE-NOISE pairs is a positive order statistic that grows with the pool size - the same best-of-p selection bias the order-1
    # screening floor rejects, now at order 2. The per-pair prevalence gates (``fe_min_pair_mi_prevalence`` / ``fe_synergy_min_prevalence``) are PER-PAIR; they do NOT
    # account for the max-over-pool selection, so a wide noise matrix still surfaces "synergistic-looking" noise pairs. Compute the floor ONCE here over the WHOLE
    # candidate pool: shuffle the discretised target K times, take the per-shuffle MAX joint MI via the SAME batched plug-in estimator the screen scores ``pair_mi``
    # with, floor at the q-th quantile. Applied IN ADDITION to the prevalence gates in BOTH the zero-individual-MI (XOR) branch and the uplift branch below.
    # SELF-GATING: below ``fe_pair_maxt_min_pairs`` candidate pairs the floor is 0.0 (no-op => byte-identical narrow pools), mirroring ``screen_fdr_min_features``.
    # ``fe_pair_maxt_null_permutations=0`` disables.
    _maxt_floor_t0 = perf_counter()
    _pair_maxt_floor, _pair_mm_bias = compute_pair_maxt_floor(
        self,
        numeric_vars_to_consider=numeric_vars_to_consider,
        n_pairs=n_pairs,
        data=data,
        nbins=nbins,
        classes_y=classes_y,
        freqs_y=freqs_y,
        verbose=verbose,
    )
    record_fe_family_wall("pair_maxt_null_floor", perf_counter() - _maxt_floor_t0)

    # "auto" prevalence debias needs the per-pair MM joint-MI bias; compute_pair_maxt_floor only populates it when ``fe_mm_debias_prevalence`` is on, so fill it here
    # (analytic, no shuffles) when "auto" is active and the maxT path left it empty. On failure fall back to the fixed bar (degrade to the proven default rather than
    # risk a wrong gate).
    _prevalence_debias_auto = _debias_pair_mis_by_prevalence(self, _prevalence_debias_auto, _pair_mm_bias, freqs_y, data, numeric_vars_to_consider, nbins)
    return _pair_maxt_floor, _pair_mm_bias, _prevalence_debias_auto


def _compute_pair_mis_and_floor_part1(
    data: np.ndarray, n_jobs: int, verbose: int, _extra_kwargs: Any, _lazy_chunks: Any, numeric_vars_to_consider: set, chunk_size: Any,
    compute_pairs_mis: Any, target_indices: np.ndarray, nbins: np.ndarray, classes_y: np.ndarray, classes_y_safe: np.ndarray, freqs_y: np.ndarray,
    fe_min_nonzero_confidence: float, fe_npermutations: int, cached_confident_MIs: dict, cached_MIs: dict, fe_min_pair_mi: float,
    fe_min_pair_mi_prevalence: float, n_pairs: Any, tqdmu: Any,
) -> None:
    """Extracted block of ``compute_pair_mis_and_floor`` (part 1); returns the names the caller still uses."""
    _loky_cpu_backend = LokyBackend(
        inner_max_num_threads=1,
        initializer=disable_cuda_in_worker,
    )
    # OUTER WALL-CLOCK WATCHDOG, not just joblib's own ``timeout=``. A fresh loky pool spawns ``n_jobs`` brand-new Python processes, each re-importing
    # mlframe/numba/its heavy deps and JIT-compiling every njit kernel it touches from a COLD cache - on Windows this has been observed to hang INDEFINITELY
    # (reproduced repeatedly: a 900s wait with zero progress, stuck in joblib's ``_retrieve`` sleep-poll; likely a numba disk-cache write race, or a stuck process
    # spawn, when many freshly-spawned workers compile the SAME kernel concurrently for the first time). Passing ``timeout=`` to ``Parallel(...)`` alone does NOT
    # catch this: joblib's task-level timeout only fires once a task has actually been DISPATCHED and registered in ``self._jobs`` - a hang during POOL SPAWN, before
    # the first task is ever dispatched, is invisible to it (confirmed: the hang recurred identically with ``timeout=300`` set on ``Parallel`` itself). Windows has no
    # ``signal.alarm``, so the only reliable bound is an OUTER watchdog: run the risky call on a daemon thread and stop WAITING for it after
    # ``_LOKY_POOL_WALL_CLOCK_TIMEOUT`` seconds, falling back to the exact serial path immediately. The abandoned thread (and any loky worker processes it spawned)
    # may linger as orphans - strictly better than blocking the whole fit indefinitely, which is the exact "10h44m fit, weak CPU/GPU utilization" pathology the whole
    # audit started from.

    # Ship the fit-constant ``data`` matrix as a READ-ONLY memmap: joblib passes an existing np.memmap to loky workers by FILENAME, skipping the
    # per-Parallel-invocation re-dump of the whole ~hundreds-of-MB buffer to a fresh temp file (45 dumps / ~315s of _pickle.dumps on the wellbore-100k profile). One
    # dump per fit (content-keyed cache in _joblib_safe); fallback on any failure is the original array - identical behavior, only the dedup is lost.
    from .._joblib_safe import fit_constant_memmap
    _data_shipped = fit_constant_memmap(data)

    def _run_loky_pair_mi_pool():
        """Score every prospective pair's MI in a loky worker pool against the memmapped ``data``."""
        return list(
            Parallel(
                n_jobs=n_jobs,
                backend=_loky_cpu_backend,
                verbose=10 if verbose else 0,
                timeout=_LOKY_TASK_TIMEOUT,
                **_extra_kwargs,
            )(
                delayed(compute_pairs_mis)(
                    all_pairs=chunk,
                    data=_data_shipped,
                    target_indices=target_indices,
                    nbins=nbins,
                    classes_y=classes_y,
                    classes_y_safe=classes_y_safe,
                    freqs_y=freqs_y,
                    fe_min_nonzero_confidence=fe_min_nonzero_confidence,
                    fe_npermutations=fe_npermutations,
                    cached_confident_MIs=cached_confident_MIs,
                    cached_MIs=cached_MIs,
                    fe_min_pair_mi=fe_min_pair_mi,
                    fe_min_pair_mi_prevalence=fe_min_pair_mi_prevalence,
                )
                for chunk in _lazy_chunks(combinations(numeric_vars_to_consider, 2), chunk_size)
            )
        )

    try:
        from mlframe.utils.daemon_task import start_daemon_task

        # Daemon thread: an abandoned (possibly hung-forever) pool call must not be joined at interpreter exit.
        dicts = start_daemon_task(_run_loky_pair_mi_pool).result(timeout=_LOKY_POOL_WALL_CLOCK_TIMEOUT)
        for next_dict in dicts:
            cached_MIs.update(next_dict)
    except Exception as _pool_exc:
        _kill_reusable_loky_workers()  # else the retry below runs at 2x oversubscription beside the abandoned pool
        logger.warning(
            "MRMR FE: loky pair-MI pool failed or timed out (%s: %s); retrying via the batched "
                "CPU dispatcher before falling back to the slow per-pair path [n_pairs=%d, n_jobs=%d].",
            type(_pool_exc).__name__, _pool_exc, n_pairs, n_jobs,
        )
        # Retry via the batched dispatcher FORCED to CPU njit-parallel, not the legacy per-pair sweep directly (fix; reproduced live at n=3M/p=423, n_pairs=89,253: the
        # loky pool timing out and falling straight to ``compute_pairs_mis``'s serial per-pair ``mi_direct`` loop turned into a multi-hour, single-core slog - the exact
        # "weak CPU/GPU utilization" pathology the whole audit traces back to). The batched kernel is 10-30x faster per pair than the legacy permutation-test loop
        # regardless of backend (see the batch-precompute note above); forcing ``njit_parallel`` here specifically avoids retrying on a GPU that may have JUST failed (the
        # loky pool failure and a GPU OOM earlier in the same fit are plausibly correlated) while still using ALL CPU cores instead of one. Only pairs this ALSO can't
        # cover (a genuine kernel failure, vanishingly rare) fall through to the legacy per-pair path.
        try:
            from mlframe.feature_selection.filters.batch_pair_mi_gpu import dispatch_batch_pair_mi_chunked

            _retry_ids_arr = np.fromiter(numeric_vars_to_consider, dtype=np.int64, count=len(numeric_vars_to_consider))
            _retry_pair_a, _retry_pair_b, _retry_mi, _retry_backend_counts = dispatch_batch_pair_mi_chunked(
                factors_data=data,
                ids=_retry_ids_arr,
                nbins=nbins,
                classes_y=classes_y,
                freqs_y=freqs_y,
                force_backend="njit_parallel",
            )
            _retry_n = int(_retry_pair_a.shape[0])
            _retry_prefill_count = _prefill_cached_pair_mis(_retry_pair_a, _retry_pair_b, _retry_mi, cached_MIs, cached_confident_MIs)
            logger.warning(
                "MRMR FE: batched CPU retry covered %d/%d pair MIs via [%s] backend chunk(s) after " "the loky pool failure.",
                _retry_prefill_count,
                _retry_n,
                ", ".join(f"{k}={v}" for k, v in sorted(_retry_backend_counts.items())),
            )
        except Exception as _retry_exc:
            logger.warning(
                "MRMR FE: batched CPU retry ALSO failed (%s: %s); falling back to the slow serial "
                    "per-pair path for whatever pairs remain uncached [n_pairs=%d].",
                type(_retry_exc).__name__, _retry_exc, n_pairs,
            )
        compute_pairs_mis(
            all_pairs=tqdmu(
                combinations(numeric_vars_to_consider, 2),
                total=n_pairs,
                desc="getting pairs MIs (serial fallback)",
                leave=False,
                mininterval=5,
                disable=not verbose,
            ),
            data=data,
            target_indices=target_indices,
            nbins=nbins,
            classes_y=classes_y,
            classes_y_safe=classes_y_safe,
            freqs_y=freqs_y,
            fe_min_nonzero_confidence=fe_min_nonzero_confidence,
            fe_npermutations=fe_npermutations,
            cached_confident_MIs=cached_confident_MIs,
            cached_MIs=cached_MIs,
            fe_min_pair_mi=fe_min_pair_mi,
            fe_min_pair_mi_prevalence=fe_min_pair_mi_prevalence,
        )


@fe_timed("stage:pair_prevalence_debias")
def _debias_pair_mis_by_prevalence(self, _prevalence_debias_auto, _pair_mm_bias, freqs_y, data, numeric_vars_to_consider, nbins):
    """Apply the automatic prevalence debias to the pair MIs."""
    from mlframe.feature_selection.filters.mrmr.shared import (
        lazy_chunks as _lazy_chunks,
    )

    if _prevalence_debias_auto and not _pair_mm_bias:
        try:
            from mlframe.feature_selection.filters._permutation_null import pairwise_mm_joint_bias
            # RAM-bounded chunking, not a full unchunked list(combinations(...)) materialization - this module's own design (see the primary pair-MI sweep a few screens up,
            # and the "NO POOL-SIZE CAP" rationale) explicitly avoids exactly that O(k^2) tuple/array blowup (~300 MB at k=5000) at a wide production pool. ``_lazy_chunks``
            # keeps peak memory O(chunk_size), mirroring the primary sweep's own chunking.
            _auto_ky = int(shape_of(freqs_y)[0])
            _auto_n = int(data.shape[0])
            _auto_min_rpc = float(getattr(self, "fe_confirm_undersample_rows_per_cell", 5.0))
            _auto_chunk_size = max(1, int(getattr(self, "fe_auto_prevalence_debias_chunk_size", 50_000) or 50_000))
            _auto_failed_chunks = 0
            _auto_failed_pairs = 0
            _auto_last_err = ""
            for _auto_chunk in _lazy_chunks(combinations(numeric_vars_to_consider, 2), _auto_chunk_size):
                try:
                    _auto_pa = np.fromiter((p[0] for p in _auto_chunk), dtype=np.int64, count=len(_auto_chunk))
                    _auto_pb = np.fromiter((p[1] for p in _auto_chunk), dtype=np.int64, count=len(_auto_chunk))
                    _auto_bias = pairwise_mm_joint_bias(data, _auto_pa, _auto_pb, nbins, _auto_ky)
                    # UNDER-SAMPLE GUARD (bias-variance): the MM bias (k_joint-1)(k_y-1)/2n is only a reliable correction when the joint table is adequately occupied. At tiny n the
                    # bias is large/noisy and over-tightening the prevalence gate feeds the synergy-rescue path, which can ADMIT worse features (measured: F2 n=2500 0.917 -> 1.079,
                    # but n=8000 unchanged). So skip the debias (bias -> 0, raw pair_mi) for any pair whose rows-per-occupied-joint-cell falls below
                    # ``fe_confirm_undersample_rows_per_cell`` (default 5), mirroring the existing CMI-fallback rule. This FORGOES the (unreliable) tiny-n win rather than risk the
                    # tiny-n harm - the large-n win (bilinear n=8000 0.195 -> 0.052) is preserved because there rows-per-cell clears the floor. k_joint is recovered from the bias:
                    # k_joint = 1 + bias*2n/(k_y-1).
                    _bias_vec = _undersample_guarded_bias(_auto_bias, _auto_n, _auto_ky, _auto_min_rpc)
                    from mlframe.feature_selection.filters._pair_operand_arrays import fill_pair_bias

                    fill_pair_bias(_pair_mm_bias, _auto_pa, _auto_pb, np.asarray(_bias_vec))  # one vectorised pass (and the dense twin of a PairBiasMap), not a sort and a dict write per pair
                except Exception as e:  # noqa: PERF203 - per-chunk isolation is the point; a handful of chunks of up to 50k pairs each
                    # Skip the debias for this chunk's pairs only: an absent bias reads as 0.0 at the gate, i.e. the raw joint MI, while every
                    # other chunk keeps it. Switching "auto" off for the whole fit would loosen the gate for pairs that were debiased fine.
                    _auto_failed_chunks += 1
                    _auto_failed_pairs += len(_auto_chunk)
                    _auto_last_err = f"{type(e).__name__}: {e}"
                    log_throttle(logger, "step_pairmi_auto_debias_chunk_failed", logging.WARNING, "prevalence auto-debias failed on a chunk of %d pair(s): %s", len(_auto_chunk), _auto_last_err, exc_info=True)
            if _auto_failed_chunks:
                logger.warning(
                    "prevalence auto-debias failed on %d chunk(s) covering %d pair(s) (last error %s); those pairs are gated on raw joint MI, all others stay debiased",
                    _auto_failed_chunks, _auto_failed_pairs, _auto_last_err,
                )
        except Exception as e:
            # Only the import or the setup above can land here; with no bias available at all, fall back to the fixed bar for this fit.
            logger.warning("prevalence auto-debias setup failed, disabling it for this fit: %s: %s", type(e).__name__, e)
            _prevalence_debias_auto = False
    return _prevalence_debias_auto


def _undersample_guarded_bias(bias: Any, n_rows: float, n_classes: int, min_rows_per_cell: float) -> np.ndarray:
    """The Miller-Madow bias of every pair with the under-sample guard applied: a pair whose joint table holds fewer than ``min_rows_per_cell`` rows per occupied cell gets bias 0 (its raw pair MI is used), since the
    bias is only a reliable correction on an adequately occupied table; ``k_joint`` is recovered from the bias as ``1 + bias * 2n / (k_y - 1)``."""
    # Intentional float64: bias statistic
    out = np.asarray(bias, dtype=np.float64)
    if n_classes > 1:
        k_joint = 1.0 + (out * 2.0 * n_rows) / float(n_classes - 1)
        rows_per_cell = n_rows / np.maximum(1.0, k_joint * n_classes)
        out = np.where((out > 0.0) & (rows_per_cell < min_rows_per_cell), 0.0, out)
    return out
