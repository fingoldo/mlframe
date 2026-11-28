"""Westfall-Young maxT permutation-null gain floor for high-dimensional screening.

In a wide candidate pool (embedding / TF-IDF matrices, p >> sqrt(n)) the MAXIMUM
marginal MI over p pure-noise columns is a positive order statistic that grows
with p - the classic multiple-comparison selection bias. Per-candidate
Miller-Madow correction centres each column's EXPECTED bias near zero but does
NOT remove this max-over-p inflation: with 497 i.i.d. noise columns the best one
clears the absolute / relative gain floors purely by chance, so MRMR's greedy
admits a noise cloud (Layer-20 p=500: 15 noise dims survive a <=15 bound).

The fix is a permutation null on the SELECTION statistic itself. Shuffle y K
times (destroying every X-y dependency while preserving each column's marginal
distribution and the pool size p), and for each shuffle record the MAXIMUM
corrected marginal MI over the whole candidate pool. The q-th quantile of that
K-sample max-distribution is a gain floor that a genuine signal clears but the
best-of-p noise does not. It is the Westfall-Young maxT step-down null restricted
to its single most important quantity - the distribution of the best chance hit.

The floor is SELF-GATING: it is the chance ceiling for THIS pool, so it is tiny
at small p (a coef-0.4 weak signal at p=10 clears it) and large at high p (it
rejects the Layer-20 noise cloud). Computed once per ``screen_predictors`` call
on the order-1 pool, and only applied when the pool is wide enough that the
max-over-p selection bias actually bites - the narrow tabular suite (p below
``min_features``) stays byte-stable.

Why a marginal-MI null (not the Fleuret relevance-redundancy gain): at
interactions_order == 1 a candidate's Fleuret relevance IS its marginal MI, and
for the noise columns the redundancy term against the (few) genuine signals is
~0 (independent Gaussian noise), so the order-1 gain at the gate tracks the
marginal MI the null is built on. Pure-synergy features (XOR partners, ~0
marginal) are never order-1-selected - they enter via the FE synergy bootstrap
as an engineered JOINT whose own marginal MI is large - so a marginal floor at
order 1 cannot prune genuine synergy.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional, cast

import numba
import numpy as np

from mlframe._numba_parallel_guard import parallel_kernel_entry
from ._column_gather import gather_columns_cm
from mlframe.utils.log_throttle import log_throttle

from ._content_memo import ContentMemo
from numba import prange
from ._numba_utils_shuffle import bounded, next_state, seed_state
from mlframe.feature_selection.filters._lazy_host_codes import shape_of


def maxt_floor(maxes: np.ndarray, quantile: float) -> float:
    """The maxT floor at ``quantile``: the ``ceil((B + 1) * quantile)``-th smallest of the ``B`` null maxima. A candidate whose statistic exceeds it has the add-one p-value ``(1 + R) / (B + 1) <= 1 - quantile`` that the
    exact gates test, so the floor and the gates agree on the threshold. ``np.quantile`` interpolated linearly between two order statistics, a floor slightly below that threshold (AUD23-16).
    """
    ordered = np.sort(np.asarray(maxes, dtype=np.float64).ravel())  # Intentional float64: order statistic of the null maxima, exact ties
    if ordered.size == 0:
        return 0.0
    rank = int(np.ceil((ordered.size + 1) * float(quantile))) - 1
    return float(ordered[min(max(rank, 0), ordered.size - 1)])


def _default_pair_maxt_max_rows() -> int:
    """HALF the unified screen subsample (``UNIFIED_FE_SUBSAMPLE_N`` // 2 = 15000 at the 30k default).

    Derived from the ONE screen-subsample constant rather than a standalone literal, so the two stay in lockstep
    if the unified default is returned. The maxT floor is a COARSE q=0.95-quantile of the per-shuffle MAX joint-MI,
    dominated by the finite-sample plug-in bias ~ (k-1)(ky-1)/2n, so half the rows the relevance screen uses give a
    selection-identical floor at ~1.8x (bench IDENTICAL at cap>=10k; 5k was too aggressive). Lazy import avoids a
    circular dep; 30000 is the bootstrap fallback matching feature_engineering.UNIFIED_FE_SUBSAMPLE_N."""
    try:
        from .feature_engineering import UNIFIED_FE_SUBSAMPLE_N
    except ImportError as e:
        logger.warning("UNIFIED_FE_SUBSAMPLE_N import failed, result degraded to the bootstrap cap of 30000 rows: %s", e)
        UNIFIED_FE_SUBSAMPLE_N = 30_000
    return int(UNIFIED_FE_SUBSAMPLE_N) // 2


def _pair_maxt_max_rows() -> int:
    """Row cap for the order-2 maxT floor compute (see ``pooled_pair_permutation_null_joint_mi_floor``).

    Defaults to ``_default_pair_maxt_max_rows()`` (half the unified screen subsample). Override via
    ``MLFRAME_FE_PAIR_MAXT_MAX_ROWS`` (0 disables the cap -> exact full-n floor). Invalid / negative -> default.
    """
    raw = os.environ.get("MLFRAME_FE_PAIR_MAXT_MAX_ROWS", "").strip()
    if not raw:
        return _default_pair_maxt_max_rows()
    try:
        v = int(raw)
    except ValueError as _exc:
        logger.warning("_pair_maxt_max_rows fell back to its default after %s", type(_exc).__name__)
        return _default_pair_maxt_max_rows()
    return v if v >= 0 else _default_pair_maxt_max_rows()


@numba.njit(cache=True, parallel=True, nogil=True)
def _pooled_gain_floor_perms_njit(scaled_flat, offsets, joint_card, h_x, mm_bias, h_y, y_perms, inv_n):
    """Per-shuffle MAX corrected marginal MI over the candidate pool, fused into one njit pass.

    ``scaled_flat`` concatenates every candidate's ``x_code * nbins_y`` column (segment ``j`` is ``scaled_flat[offsets[j]:offsets[j+1]]``); ``y_perms[k]`` is the
    pre-generated k-th target shuffle (numpy RNG owns the draw sequence so the floor stays bit-identical to the per-shuffle ``rng.shuffle`` path). For each shuffle the joint
    H(x, y_perm) is the only term that changes, so ``h_x`` / ``h_y`` / ``mm_bias`` are precomputed once and threaded in. The per-cell ``-p*log(p)`` accumulates in
    code-ascending order; the only divergence from the numpy ``-(p*log(p)).sum()`` reduction is FP reduction-order (~1e-16, far below selection scale).

    The K-shuffle loop is ``prange``-parallel: each iteration ``k`` writes only ``maxes[k]`` from read-only shared inputs and owns a private ``counts`` scratch, so the result is
    BIT-IDENTICAL to the serial scan (per-shuffle entropy reduction order unchanged - verified max|diff|=0.0, identical 0.95-quantile floor across n=10k/100k x p=50/200) while
    scaling with cores. ~8x at 22 threads (bench _benchmarks/bench_pooled_gain_floor_perms_prange.py: 6.8s -> 0.78s at n=100k/p=200/K=200)."""
    nperm = y_perms.shape[0]
    n = y_perms.shape[1]
    ncand = offsets.shape[0] - 1
    # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    maxes = np.empty(nperm, dtype=np.float64)
    max_jc = 0
    for j in range(ncand):
        if joint_card[j] > max_jc:
            max_jc = joint_card[j]
    for k in prange(nperm):
        # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
        counts = np.empty(max_jc, dtype=np.float64)  # per-thread scratch (prange-private)
        yp = y_perms[k]
        best = 0.0
        for j in range(ncand):
            jc = joint_card[j]
            for t in range(jc):
                counts[t] = 0.0
            s0 = offsets[j]
            for i in range(n):
                counts[scaled_flat[s0 + i] + yp[i]] += 1.0
            h_xy = 0.0
            for t in range(jc):
                c = counts[t]
                if c > 0.0:
                    p = c * inv_n
                    h_xy -= p * np.log(p)
            mi = h_x[j] + h_y - h_xy - mm_bias[j]
            if mi > best:
                best = mi
        maxes[k] = best
    return maxes


@numba.njit(cache=True, parallel=True, nogil=True)
def _gen_target_shuffles_par_njit(y_codes, nperm, base_seed):
    """Generate ``nperm`` independent uniform target shuffles in a thread-parallel Fisher-Yates pass.

    LARGE-N SHUFFLE-GEN LEVER. The maxT floor's per-shuffle ``rng.shuffle(y_perm)`` loop is the
    DOMINANT large-n cost of the order-1 floor: at n=600k / nperm=200 the sequential numpy Fisher-Yates loop
    (``pooled_permutation_null_gain_floor`` gen block) measured ~2.2s vs only ~0.29s for the njit histogram
    kernel it feeds (~88% of the floor wall, ~4.4s over the two F2 FE-step floors) and it scales O(nperm * n).
    The K shuffles are mutually INDEPENDENT, so this prange-parallelises the generation across permutations:
    row ``k``'s permutation is produced by a Fisher-Yates seeded ONLY by ``base_seed + k`` (NOT by thread id
    or schedule), so the full ``y_perms`` matrix is BIT-IDENTICAL run-to-run and thread-count-independent -
    the floor (an ``np.quantile`` over the per-shuffle maxes) is deterministic for a fixed ``base_seed``.

    This is a DIFFERENT draw sequence from numpy's ``Generator.shuffle`` (numba owns its own RNG), so the
    floor it yields is statistically equivalent but not byte-identical to the legacy numpy-stream floor - it
    is therefore routed by a per-host KTC crossover (``_permutation_null_shufflegen_ktc.shufflegen_use_numba``)
    that engages ONLY at the large n where it MEASURED faster, keeping the small-n canonical/F2 suite on the
    exact legacy numpy stream (byte-stable selection). Bench (8 threads, n=600k, nperm=200): 2.69s -> 1.00s
    (2.7x), beating even the best GPU argsort-keys gen (1.4s chunked) with no GPU contention / OOM on a small
    card. Each row is a true uniform permutation of ``y_codes`` (Fisher-Yates down-sweep, verified multiset)."""
    n = y_codes.shape[0]
    out = np.empty((nperm, n), dtype=y_codes.dtype)
    for k in prange(nperm):
        x = seed_state(base_seed + k)  # per-row deterministic RNG -> result independent of thread schedule
        row = out[k]
        for i in range(n):
            row[i] = y_codes[i]
        for i in range(n - 1, 0, -1):
            x = next_state(x)
            j = bounded(x, i + 1)
            tmp = row[i]
            row[i] = row[j]
            row[j] = tmp
    return out


def _generate_target_shuffles(y_codes: np.ndarray, nperm: int, dtype, rng, *, random_seed) -> np.ndarray:
    """Build the ``(nperm, n)`` target-shuffle matrix for the maxT floor, dispatching gen backend by a KTC crossover.

    LEGACY (default / small n): sequential numpy ``rng.shuffle`` - numpy owns the draw sequence so the floor
    stays byte-identical to the historical per-shuffle path. NUMBA-PAR (large n, KTC-measured faster): the
    prange Fisher-Yates above, a different-but-valid uniform stream gated to the large-n regime where its
    2.7x gen speedup matters and where the small-n canonical suite never reaches (so selection stays stable
    there). The numba path needs a concrete integer base seed; derive one deterministically from the caller's
    ``random_seed`` (``None`` -> a fixed default) so a fixed seed yields a reproducible floor either way."""
    n = int(y_codes.shape[0])
    nperm = int(nperm)
    use_numba = False
    try:
        from ._permutation_null_shufflegen_ktc import shufflegen_use_numba

        use_numba = shufflegen_use_numba(n, nperm)
    except Exception as e:
        logger.warning("shufflegen_use_numba() check failed, result degraded to the numpy shuffle path: %s", e)
        use_numba = False
    if use_numba:
        base = 0x9E3779B9 if random_seed is None else (int(random_seed) & 0x7FFFFFFF)
        out = _gen_target_shuffles_par_njit(y_codes.astype(dtype), int(nperm), np.int64(base))
        return np.ascontiguousarray(out)
    y_perm = y_codes.astype(dtype)
    y_perms = np.empty((nperm, n), dtype=dtype)
    for k in range(nperm):
        rng.shuffle(y_perm)
        y_perms[k] = y_perm
    return y_perms


logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")


def _resident_floor_maxes(
    scaled_flat: np.ndarray,
    offsets: np.ndarray,
    _jc: np.ndarray,
    _hx: np.ndarray,
    _mm: np.ndarray,
    h_y: float,
    y_perms_dev: Optional[Any],
    y_perms: Optional[np.ndarray],
    inv_n: float,
) -> Optional[np.ndarray]:
    """Per-shuffle MAX corrected MI from the resident cupy twin; None on any GPU fault (circuit breaker tripped) so the caller runs the exact njit kernel."""
    # Admission before the device upload of the scaled codes and (when they are host-born) the (nperm, n) labels: a refusal is not a GPU
    # fault, so no circuit breaker is tripped; None sends the caller to the exact njit kernel.
    from ._fe_gpu_vram import fe_gpu_has_vram_cushion

    _upload_bytes = int(scaled_flat.nbytes) + (0 if y_perms_dev is not None or y_perms is None else int(y_perms.nbytes))
    if not fe_gpu_has_vram_cushion(2 * _upload_bytes):
        log_throttle(
            logger,
            "permnull_order1.vram_cushion",
            logging.WARNING,
            "order-1 maxT permutation null: no VRAM cushion for %d upload bytes, using the CPU njit kernel",
            _upload_bytes,
        )
        return None
    try:
        from ._permutation_null_resident import pooled_gain_floor_perms_cupy

        # y_perms_dev (device-born, no H2D) when the GPU shuffle-gen fired; else the host matrix
        # (cp.asarray uploads it once). Either way the resident floor D2Hs only the (nperm,) maxes.
        return pooled_gain_floor_perms_cupy(
            scaled_flat,
            offsets,
            _jc,
            _hx,
            _mm,
            float(h_y),
            (y_perms_dev if y_perms_dev is not None else y_perms),
            float(inv_n),
        )
    except Exception:
        # Same zero-logging/no-circuit-breaker gap as the shuffle-gen site above.
        logger.warning(
            "MRMR FE: resident-GPU order-1 maxT permutation-null pooled-gain-floor faulted; tripping "
            "the GPU circuit breaker and falling back to the CPU njit floor for the rest of this process.",
            exc_info=True,
        )
        try:
            from ._permutation_null_resident import trip_order1_maxt_gpu_circuit_breaker

            trip_order1_maxt_gpu_circuit_breaker()
        except Exception as _trip_exc:
            logger.debug("mrmr: tripping the order-1 maxT GPU circuit breaker itself failed: %r", _trip_exc, exc_info=True)
        return None  # fall through to the exact njit kernel


def _device_target_shuffles(y_codes: np.ndarray, n: int, nperm: int, fdr_dt: type, random_seed: int | None) -> Optional[Any]:
    """Device-born target shuffles when the shuffle-gen KTC says the GPU wins; None on a fault (circuit breaker tripped) or when the host should generate."""
    y_perms_dev = None
    try:
        from ._permutation_null_shufflegen_ktc import shufflegen_use_gpu

        if shufflegen_use_gpu(n, nperm):
            from ._permutation_null_resident import gen_target_shuffles_cupy

            y_perms_dev = gen_target_shuffles_cupy(y_codes, nperm, fdr_dt, random_seed)
    except Exception:
        # This fault path had zero logging and no circuit breaker, unlike
        # the order-2 sibling. WARN once and trip so later calls this process skip the (likely
        # poisoned) GPU context immediately instead of re-faulting silently on every call.
        logger.warning(
            "MRMR FE: resident-GPU order-1 maxT permutation-null shuffle-gen faulted; tripping the "
            "GPU circuit breaker and falling back to the CPU shuffle-gen for the rest of this process.",
            exc_info=True,
        )
        try:
            from ._permutation_null_resident import trip_order1_maxt_gpu_circuit_breaker

            trip_order1_maxt_gpu_circuit_breaker()
        except Exception as _trip_exc:
            logger.debug("mrmr: tripping the order-1 maxT GPU circuit breaker itself failed: %r", _trip_exc, exc_info=True)
        y_perms_dev = None
    return y_perms_dev


def _order1_candidate_stats(
    factors_data: np.ndarray,
    factors_nbins: np.ndarray,
    candidate_indices: np.ndarray,
    y_idx: int,
    nbins_y: int,
    inv_n: float,
    n: int,
    ky_eff: int,
    cardinality_bias_correction: bool,
) -> tuple[list, list, list, list]:
    """Per-candidate scaled codes, joint cardinalities, marginal entropies and Miller-Madow biases of the order-1 pool (the ``y_index`` column is skipped)."""
    scaled_codes = []  # x_codes * nbins_y  (so joint = scaled + y_perm)
    joint_card = []  # nbins_x * nbins_y
    h_x = []  # marginal entropy of each candidate
    mm_bias = []  # Miller-Madow bias subtracted from each candidate's MI
    for c in candidate_indices:
        ci = int(c)
        if ci == y_idx:
            continue
        nb = int(factors_nbins[ci])
        if nb < 2:
            continue
        xc = np.ascontiguousarray(factors_data[:, ci]).astype(np.int64)
        if xc.size and (int(xc.min()) < 0 or int(xc.max()) >= nb):
            raise ValueError(
                f"candidate column {ci} holds codes in [{int(xc.min())}, {int(xc.max())}] outside [0, {nb}) of its nbins: the joint-count kernel indexes its table by them"
            )
        # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
        xcounts = np.bincount(xc, minlength=nb).astype(np.float64)
        px = xcounts[xcounts > 0] * inv_n
        kx_eff = int(px.shape[0])  # occupied bins of this candidate (idea-#9)
        # int32 codes (not int64): the joint code ``x_code*nbins_y + y_code`` is < nbins_x*nbins_y,
        # always within int32 - so this is BIT-IDENTICAL but halves the (n_cand x n) ``scaled_flat``
        # and (nperm x n) ``y_perms`` pools below, which reach GBs at n=1M and drove an OOM
        # (_permutation_null.py:239, (n_cand*n,) int64). Used only as histogram indices downstream.
        scaled_codes.append((xc * nbins_y).astype(np.int32))
        joint_card.append(nb * nbins_y)
        h_x.append(float(-(px * np.log(px)).sum()))
        mm_bias.append(((kx_eff - 1) * (ky_eff - 1) / (2.0 * n)) if cardinality_bias_correction else 0.0)
    return scaled_codes, joint_card, h_x, mm_bias


def pooled_permutation_null_gain_floor(
    factors_data: np.ndarray,
    factors_nbins: np.ndarray,
    candidate_indices: np.ndarray,
    y_index: int,
    *,
    n_permutations: int = 200,
    quantile: float = 0.95,
    cardinality_bias_correction: bool = True,
    random_seed: int | None = None,
) -> float:
    """Return the maxT permutation-null gain floor for an order-1 candidate pool.

    REUSE-AUDIT RU-5 disposition: sharing the permuted-y draws across the order-1/2/3 null floors
    + the seeder self-gate was evaluated and REJECTED. The only cost sharing would save is generating the K
    shuffles - measured 8.76ms for K=25 at n=20000 - which is negligible against the per-shuffle histogram
    RESCORING that dominates each floor, and the floor statistics differ per order so they must each be
    computed anyway. Sharing the same draws across orders would also correlate the per-order null estimates
    (they are intended independent one-sided thresholds). Not worth it.

    ``factors_data`` must be the ordinal-encoded (int) screening matrix;
    ``candidate_indices`` are the column indices of the single-feature candidates
    (the ``y_index`` column is skipped if present). The returned scalar is the
    ``quantile``-th quantile of the per-shuffle MAX corrected marginal MI over the
    pool - a gain a genuine signal exceeds and chance-max noise does not.

    The floor is the ``quantile`` (default 0.95) of the EXTREME (per-shuffle MAX) over ``n_permutations``
    shuffles. The default is 200 (not 25): a 95th-percentile order statistic places only ~K*(1-q) draws
    above it, so K=25 leaves ~1.25 draws in the estimated tail and the floor wobbles badly run-to-run
    (high quantile-estimator variance); K=200 puts ~10 draws in the tail and the run-to-run std of the
    floor drops several-fold on a fixed null (see _benchmarks/bench_maxt_floor_stability.py). A lower-
    variance null floor is the correct behavior, so the default favors floor stability over the marginally
    cheaper rescore - each extra shuffle pays a full pool-rescore, but the floor is computed once per
    screen and 200 stays sub-second at production widths. Drop ``n_permutations`` to the legacy 25 only to
    reproduce a pre-2026-06 floor (note the floor MOVES with K, so re-validate downstream selection).

    Returns ``0.0`` (a no-op floor) when the pool is degenerate (n too small,
    fewer than two scorable candidates, or a constant target), so callers can
    unconditionally compare ``gain >= floor`` without special-casing.
    """
    n = int(factors_data.shape[0])
    if n < 8 or n_permutations < 1:
        return 0.0

    y_idx = int(y_index)
    nbins_y = int(factors_nbins[y_idx])
    if nbins_y < 2:
        return 0.0

    inv_n = 1.0 / n
    y_codes = np.ascontiguousarray(factors_data[:, y_idx]).astype(np.int64)
    if int(y_codes.min()) < 0 or int(y_codes.max()) >= nbins_y:
        raise ValueError(
            f"target codes in [{int(y_codes.min())}, {int(y_codes.max())}] lie outside [0, {nbins_y}) of its nbins: the joint-count kernel indexes its table by them"
        )

    # H(y) is invariant under permutation (relabelling only); H(x) too. Only the
    # joint H(x, y_perm) changes per shuffle, so precompute the invariants once.
    # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    y_counts = np.bincount(y_codes, minlength=nbins_y).astype(np.float64)
    py = y_counts[y_counts > 0] * inv_n
    h_y = float(-(py * np.log(py)).sum())
    # Idea-#9: Miller-Madow bias uses the EFFECTIVE OCCUPIED bin
    # count, not the nominal cardinality. Heavy-tailed engineered columns
    # (e.g. a**2/b) bin to ~8 occupied cells out of nbins=16; the MM term
    # ``(k_x-1)(k_y-1)/2n`` with nominal k OVER-corrects (it charges bias for
    # empty cells that contribute no plug-in inflation), pushing the chance
    # floor down and understating it. Using k_eff = #occupied bins is the
    # statistically correct MM and tracks the true (null=0) MI 3.1-3.2x tighter
    # on heavy-tailed cols (residual |MI|: nominal 0.045/0.018 -> occupied
    # 0.014/0.006 at n=2000/5000). y's occupied count is invariant under the
    # relabelling shuffle, so it is fixed here.
    ky_eff = int(py.shape[0])

    scaled_codes, joint_card, h_x, mm_bias = _order1_candidate_stats(
        factors_data, factors_nbins, candidate_indices, y_idx, nbins_y, inv_n, n, ky_eff, cardinality_bias_correction
    )

    n_cand = len(scaled_codes)
    if n_cand < 2:
        return 0.0

    nperm = int(n_permutations)
    rng = np.random.default_rng(random_seed)
    # Pre-generate the K target shuffles in numpy (it owns the RNG draw sequence,
    # matching the legacy per-shuffle ``rng.shuffle(y_perm)`` order exactly) so the
    # fused njit MI pass below stays bit-identical to the pure-Python loop.
    # y codes are < nbins_y -> int32 holds them; the (nperm x n) pool halves vs int64. shuffle still
    # runs on an int32 buffer (numpy RNG draw order preserved -> floor stays bit-identical).
    import os as _os

    _fdr_dt = np.int64 if _os.environ.get("MLFRAME_FDR_NULL_INT32", "") == "0" else np.int32
    # Shuffle-gen is the DOMINANT large-n cost of this floor (~88% of wall at n>=600k); the K shuffles are
    # independent, so at large n a KTC crossover routes generation to a thread-parallel njit Fisher-Yates
    # (2.7x), while small n stays on the exact sequential numpy stream (byte-stable canonical/F2 selection).
    # Decide the resident-GPU floor + DEVICE shuffle-gen up front: when the matrix can be born on the device
    # (KTC says a big-VRAM host where it beats host gen + H2D), SKIP the host Fisher-Yates gen AND the H2D of
    # the (nperm,n) matrix entirely. Else generate on the host (default; small-VRAM cards stay here).
    _resident_ok = False
    try:
        from ._permutation_null_resident_ktc import permnull_use_resident
        from ._gpu_policy import gpu_globally_disabled
        from ._permutation_null_resident import order1_maxt_gpu_circuit_breaker_tripped

        _resident_ok = bool(permnull_use_resident(n, n_cand, nperm)) and not gpu_globally_disabled() and not order1_maxt_gpu_circuit_breaker_tripped()
    except Exception as e:
        logger.warning("resident permutation-null availability check failed, defaulting to False: %s", e)
        _resident_ok = False
    y_perms = None
    y_perms_dev = None
    if _resident_ok:
        y_perms_dev = _device_target_shuffles(y_codes, n, nperm, _fdr_dt, random_seed)
    if y_perms_dev is None:
        y_perms = _generate_target_shuffles(y_codes, nperm, _fdr_dt, rng, random_seed=random_seed)
    scaled_flat = np.concatenate(scaled_codes).astype(_fdr_dt)
    offsets = np.arange(n_cand + 1, dtype=np.int64) * n  # int64: true flat indices, can exceed 2^31
    _jc = np.asarray(joint_card, dtype=np.int64)
    # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    _hx = np.asarray(h_x, dtype=np.float64)
    # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    _mm = np.asarray(mm_bias, dtype=np.float64)

    # RESIDENT-GPU CROSSOVER (iter16): the per-shuffle MAX corrected MI over the pool is a
    # (nperm x n_cand x n) histogram+MI loop - ONE batched workload (no per-pair launches, the iter13 trap).
    # Route it to the resident cupy twin ONLY where a per-host KTC sweep MEASURED it faster than this njit
    # kernel (wide pools p>=64 and/or large n on a capable card); the narrow tabular floor stays on CPU where
    # the njit is already sub-second. Selection-equivalent (per-cell entropy differs only in FP reduction
    # order ~1e-15; the host owns the final np.quantile). Any cupy/device error falls back to njit - the
    # floor is NEVER broken by a GPU problem (correctness first).
    maxes = None
    if _resident_ok:
        maxes = _resident_floor_maxes(scaled_flat, offsets, _jc, _hx, _mm, h_y, y_perms_dev, y_perms, inv_n)
    if maxes is None:
        # njit fallback needs the HOST matrix; generate it now if the device path skipped the host gen.
        if y_perms is None:
            y_perms = _generate_target_shuffles(y_codes, nperm, _fdr_dt, rng, random_seed=random_seed)
        maxes = _pooled_gain_floor_perms_njit(
            scaled_flat,
            offsets,
            _jc,
            _hx,
            _mm,
            float(h_y),
            y_perms,
            float(inv_n),
        )

    return maxt_floor(maxes, float(quantile))


@numba.njit(cache=True, nogil=True)
def _pairwise_occupied_joint_k_njit(factors_data, pair_a, pair_b, nbins):
    """njit twin of :func:`_pairwise_occupied_joint_k`: counts the SAME distinct joint
    codes ``a*nbins_b + b`` per pair via a flat boolean ``seen`` buffer of length
    ``nbins_a*nbins_b`` instead of a Python ``set``. BIT-IDENTICAL by construction (it
    enumerates the identical code per row and counts first-occurrences). ~90-240x faster
    than the interpreter set-per-pair loop (bench bench_pairwise_occupied_joint_k.py)."""
    n = factors_data.shape[0]
    n_pairs = pair_a.shape[0]
    out = np.empty(n_pairs, dtype=np.int64)
    for p in range(n_pairs):
        a = pair_a[p]
        b = pair_b[p]
        nb_a = nbins[a]
        nb_b = nbins[b]
        seen = np.zeros(nb_a * nb_b, dtype=np.uint8)
        cnt = 0
        for i in range(n):
            code = factors_data[i, a] * nb_b + factors_data[i, b]
            if seen[code] == 0:
                seen[code] = 1
                cnt += 1
        out[p] = cnt
    return out


@numba.njit(cache=True, nogil=True, parallel=True)
def _occupied_joint_k_cm_njit(columns_cm, slot_a, slot_b, nb_a, nb_b):
    """Occupied joint-bin count of every pair, ``prange``-parallel over pairs, from the pair columns stored column-major (``columns_cm[slot]`` is one contiguous column).

    The same distinct-code count as :func:`_pairwise_occupied_joint_k_njit` (bit-identical: integer counts), made fast by two exact changes: the two columns of a pair are read as
    contiguous rows instead of a stride-``n_columns`` walk through the row-major matrix, and the scan of a pair stops the moment every cell of its ``nb_a * nb_b`` table is occupied
    (a pair of dense columns fills its table within a few thousand rows of the 100000)."""
    n = columns_cm.shape[1]
    n_pairs = slot_a.shape[0]
    out = np.empty(n_pairs, dtype=np.int64)
    for p in prange(n_pairs):
        col_a = columns_cm[slot_a[p]]
        col_b = columns_cm[slot_b[p]]
        width = nb_b[p]
        cells = nb_a[p] * width
        seen = np.zeros(cells, dtype=np.uint8)
        cnt = 0
        for i in range(n):
            code = np.int64(col_a[i]) * width + np.int64(col_b[i])
            if seen[code] == 0:
                seen[code] = 1
                cnt += 1
                if cnt == cells:
                    break
        out[p] = cnt
    return out


@numba.njit(cache=True, nogil=True, parallel=True)
def _occupied_joint_k_cm_twophase_njit(columns_cm, slot_a, slot_b, nb_a, nb_b):
    """:func:`_occupied_joint_k_cm_njit` with branch-free marking loops: a row is marked in the ``seen`` table by a store (no test of the cell first), the first ``6 x cells`` rows in one loop (about the
    rows a dense table needs: ``cells x ln(cells)``), then the table is counted and the scan continues in chunks of ``cells`` rows, counting after each, until every cell is occupied or the rows end.

    The first version tested ``seen[code] == 0`` on every row, a branch the predictor cannot learn while the table fills: 2.4 ns a row single-threaded against 1.1 ns here (the same integer counts), 5.6 s
    for 499500 pairs of 20000 rows on 8 threads, and 2.1 times faster on the 500000-row pairs whose scan stops early."""
    n = columns_cm.shape[1]
    n_pairs = slot_a.shape[0]
    out = np.empty(n_pairs, dtype=np.int64)
    for p in prange(n_pairs):
        col_a = columns_cm[slot_a[p]]
        col_b = columns_cm[slot_b[p]]
        width = nb_b[p]
        cells = nb_a[p] * width
        seen = np.zeros(cells, dtype=np.uint8)
        first = min(n, max(2048, 6 * cells))
        for i in range(first):
            seen[np.int64(col_a[i]) * width + np.int64(col_b[i])] = 1
        cnt = 0
        for c in range(cells):
            cnt += seen[c]
        i0 = first
        step = max(2048, cells)
        while cnt < cells and i0 < n:
            i1 = min(n, i0 + step)
            for i in range(i0, i1):
                seen[np.int64(col_a[i]) * width + np.int64(col_b[i])] = 1
            cnt = 0
            for c in range(cells):
                cnt += seen[c]
            i0 = i1
        out[p] = cnt
    return out


def _pairwise_occupied_joint_k_host(
    factors_data: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    nbins: np.ndarray,
) -> np.ndarray:
    """Per-pair OCCUPIED joint-bin count of ``(x_a, x_b)`` - the cardinality the
    plug-in joint MI:func:`batch_pair_mi_prange` actually sees.

    Permutation-INVARIANT (depends only on the X-columns, never on y), so it is
    precomputed ONCE and reused across all shuffles. Returns an ``int64`` array of
    length ``len(pair_a)``; entry ``k`` is ``#{distinct (a*nbins_b + b) codes}`` for
    pair ``k``. Used to subtract the per-pair Miller-Madow MI bias term consistently
    from BOTH the floor's per-shuffle joint MIs AND the gate's observed ``pair_mi``.

    Delegates to the njit boolean-seen kernel (bit-identical distinct-count, ~90-240x
    over the prior Python set-per-pair loop). Only the index/bin arrays are normalised
    to int64; ``factors_data`` keeps its native (typically int32) dtype so a wide
    screening matrix is NOT int64-copied (RAM rule) - numba indexes it directly."""
    pa = np.ascontiguousarray(pair_a, dtype=np.int64)
    pb = np.ascontiguousarray(pair_b, dtype=np.int64)
    nb = np.ascontiguousarray(nbins, dtype=np.int64)
    if pa.size == 0:
        return np.empty(0, dtype=np.int64)
    used, inverse = np.unique(np.concatenate([pa, pb]), return_inverse=True)
    columns_cm = gather_columns_cm(
        np.asarray(factors_data), used, dtype=np.asarray(factors_data).dtype
    )  # only the columns the pairs touch, one contiguous row each, gathered on every core
    n_pairs = int(pa.shape[0])
    with parallel_kernel_entry():
        return np.asarray(_occupied_joint_k_cm_twophase_njit(columns_cm, inverse[:n_pairs].astype(np.int64), inverse[n_pairs:].astype(np.int64), nb[pa], nb[pb]))


def _pairwise_occupied_joint_k(factors_data: np.ndarray, pair_a: np.ndarray, pair_b: np.ndarray, nbins: np.ndarray) -> np.ndarray:
    """:func:`_pairwise_occupied_joint_k_host`, from the device when the kernel-tuning entry ``occupied_joint_k_backend`` chooses it for this many rows x pairs and the rows are at most 200000 (the same integer counts; the host kernel stops a pair as soon as its table is full, which the device does not, so 500000-row pairs stay on the host: 0.81 s against 1.54 s for 50000 pairs)."""
    try:
        from ._occupied_joint_k_gpu import occupied_joint_k_device, occupied_joint_k_device_chosen

        if int(np.shape(pair_a)[0]) and int(factors_data.shape[0]) <= 200_000 and occupied_joint_k_device_chosen(int(factors_data.shape[0]) * int(np.shape(pair_a)[0])):
            got = occupied_joint_k_device(factors_data, pair_a, pair_b, nbins)
            if got is not None:
                return cast(np.ndarray, got)
    except ImportError:  # no device module: the host count
        pass
    return _pairwise_occupied_joint_k_host(factors_data, pair_a, pair_b, nbins)


@numba.njit(cache=True, nogil=True, parallel=True)
def _column_min_max_njit(data, cols, n_blocks):
    """Minimum and maximum of the columns ``cols`` of ``data`` in one pass over contiguous blocks of rows (``prange`` over the blocks; the partial results are folded at the end)."""
    n = data.shape[0]
    m = cols.shape[0]
    lo_b = np.empty((n_blocks, m), dtype=np.int64)
    hi_b = np.empty((n_blocks, m), dtype=np.int64)
    step = (n + n_blocks - 1) // n_blocks
    for b in prange(n_blocks):
        r0 = b * step
        r1 = min(n, r0 + step)
        for j in range(m):
            lo_b[b, j] = 9223372036854775807
            hi_b[b, j] = -9223372036854775807
        for i in range(r0, r1):
            for j in range(m):
                v = np.int64(data[i, cols[j]])
                if v < lo_b[b, j]:
                    lo_b[b, j] = v
                if v > hi_b[b, j]:
                    hi_b[b, j] = v
    lo = lo_b[0].copy()
    hi = hi_b[0].copy()
    for b in range(1, n_blocks):
        for j in range(m):
            if lo_b[b, j] < lo[j]:
                lo[j] = lo_b[b, j]
            if hi_b[b, j] > hi[j]:
                hi[j] = hi_b[b, j]
    return lo, hi


def column_code_bounds(data: np.ndarray, columns: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """``(lowest, highest)`` code of each of the sorted unique ``columns`` of ``data``, in one parallel pass over blocks of rows."""
    arr = data if isinstance(data, np.ndarray) and data.dtype.kind in "iu" else np.asarray(data)
    n_blocks = int(max(1, min(64, arr.shape[0] // 2048)))
    with parallel_kernel_entry():
        lo, hi = _column_min_max_njit(arr, np.ascontiguousarray(columns, dtype=np.int64), n_blocks)
    return lo, hi


def _validate_code_ranges(data: np.ndarray, nbins: np.ndarray, columns: np.ndarray) -> None:
    """Reject a used column holding a code outside ``[0, nbins[col])``: the joint-count kernels index their tables by the codes without bounds checks.

    One parallel pass over blocks of rows finds the minimum and maximum of every used column (a numpy reduction per strided column was 104 ms for 108 columns of 100000 rows, a block-wise numpy
    reduction 57 to 65 ms: int8 reductions along an axis are slow)."""
    if data.shape[0] == 0:
        return
    used = np.unique(columns).astype(np.int64)
    lo, hi = column_code_bounds(data, used)
    bad = np.flatnonzero((lo < 0) | (hi >= np.asarray(nbins, dtype=np.int64)[used]))
    if bad.size:
        c, low, high = int(used[bad[0]]), int(lo[bad[0]]), int(hi[bad[0]])
        raise ValueError(
            f"column {c} holds codes in [{low}, {high}] outside [0, {int(nbins[c])}) of its nbins entry: the joint-count kernel indexes its table by them"
        )


def _validate_pair_columns(factors_data, nbins, pair_a, pair_b) -> None:
    """Reject pair index and code-range shapes the njit occupied-joint-K kernel would index out of bounds."""
    data = np.asarray(factors_data)
    if data.ndim != 2:
        raise ValueError(f"factors_data must be a 2-D (rows, columns) array, got shape {data.shape}")
    p = int(data.shape[1])
    nb = np.asarray(nbins)
    if nb.ndim != 1 or nb.shape[0] != p:
        raise ValueError(f"nbins must be a 1-D vector with one entry per column of factors_data ({p}), got shape {nb.shape}")
    pa, pb = np.asarray(pair_a), np.asarray(pair_b)
    if pa.shape != pb.shape or pa.ndim != 1:
        raise ValueError(f"pair_a and pair_b must be 1-D and the same length, got {pa.shape} and {pb.shape}")
    if pa.size and (int(min(pa.min(), pb.min())) < 0 or int(max(pa.max(), pb.max())) >= p):
        raise ValueError(f"pair indices must lie in [0, {p}), got range [{int(min(pa.min(), pb.min()))}, {int(max(pa.max(), pb.max()))}]")
    _validate_code_ranges(data, nb, np.concatenate([pa, pb]))


def _validate_triple_floor_inputs(factors_data, nbins, triple_a, triple_b, triple_c, classes_y, freqs_y) -> None:
    """Reject triple-pool shapes and codes the njit 3-way joint-MI kernel would index out of bounds (it segfaults instead of raising)."""
    _validate_pair_floor_inputs(factors_data, nbins, triple_a, triple_b, classes_y, freqs_y)
    ta, tc = np.asarray(triple_a), np.asarray(triple_c)
    if tc.shape != ta.shape:
        raise ValueError(f"triple_a, triple_b and triple_c must be 1-D and the same length, got {ta.shape} and {tc.shape}")
    _validate_pair_columns(factors_data, nbins, tc, tc)


def _validate_pair_floor_inputs(factors_data, nbins, pair_a, pair_b, classes_y, freqs_y) -> None:
    """Reject input shapes the njit joint-MI kernel would index out of bounds (it segfaults instead of raising).

    The kernel indexes contingency tables directly by these codes, so a per-ROW ``classes_y`` of length n, a per-COLUMN ``nbins`` vector,
    in-range pair indices and target codes inside ``freqs_y``'s class count are preconditions, not conveniences.
    """
    data = np.asarray(factors_data)
    if data.ndim != 2:
        raise ValueError(f"factors_data must be a 2-D (rows, columns) array, got shape {data.shape}")
    n, p = int(data.shape[0]), int(data.shape[1])
    nb = np.asarray(nbins)
    if nb.ndim != 1 or nb.shape[0] != p:
        raise ValueError(f"nbins must be a 1-D vector with one entry per column of factors_data ({p}), got shape {nb.shape}")
    y = np.asarray(classes_y)
    if y.ndim != 1 or y.shape[0] != n:
        raise ValueError(f"classes_y must hold one target code per row ({n}), got shape {y.shape}; pass the per-row codes, not the list of distinct classes")
    pa, pb = np.asarray(pair_a), np.asarray(pair_b)
    if pa.shape != pb.shape or pa.ndim != 1:
        raise ValueError(f"pair_a and pair_b must be 1-D and the same length, got {pa.shape} and {pb.shape}")
    if pa.size and (int(min(pa.min(), pb.min())) < 0 or int(max(pa.max(), pb.max())) >= p):
        raise ValueError(f"pair indices must lie in [0, {p}), got range [{int(min(pa.min(), pb.min()))}, {int(max(pa.max(), pb.max()))}]")
    k_y = int(shape_of(freqs_y)[0])
    if y.size and (int(y.min()) < 0 or int(y.max()) >= k_y):
        raise ValueError(f"classes_y codes must lie in [0, {k_y}) to match freqs_y, got range [{int(y.min())}, {int(y.max())}]")
    _validate_code_ranges(data, nb, np.concatenate([pa, pb]))


_PAIR_FLOOR_MEMO = ContentMemo(max_entries=4)  # K per-shuffle maxima of a pool, by input content
_PAIR_FLOOR_MEMO_MIN_WORK = 50_000_000  # pairs x shuffles x rows from which hashing the inputs to catch a repeat is worth it


def _sequential_label_shuffles(classes_y: np.ndarray, k: int, random_seed: Any) -> np.ndarray:
    """``(k, n)`` labels after each of ``k`` SEQUENTIAL in-place shuffles from ``default_rng(random_seed)`` (the per-shuffle loop's permutations)."""
    rng = np.random.default_rng(random_seed)
    y_perm = np.ascontiguousarray(classes_y).astype(np.int64).copy()
    y_perms = np.empty((k, y_perm.shape[0]), dtype=np.int64)
    for i in range(k):
        rng.shuffle(y_perm)
        y_perms[i] = y_perm
    return y_perms


def _resolve_mm_bias(
    mm_debias: bool, mm_bias: "np.ndarray | None", factors_data: np.ndarray, pa: np.ndarray, pb: np.ndarray, nb: np.ndarray, k_y: int
) -> "np.ndarray | None":
    """The per-pair Miller-Madow bias vector (occupied joint-K), permutation-invariant, or ``None`` without ``mm_debias``.

    ``mm_bias`` is the vector a caller already computed on these rows (``pairwise_mm_joint_bias``; the row cap is off in this mode, so its rows are the ones scored here): used as given instead of counting
    the occupied joint cells of every pair a second time.
    """
    if not mm_debias:
        return None
    if mm_bias is not None and int(np.shape(mm_bias)[0]) == int(pa.shape[0]):
        return np.asarray(mm_bias, dtype=np.float64)  # Intentional float64: statistic vector
    n = int(factors_data.shape[0])
    k_joint = _pairwise_occupied_joint_k(factors_data, pa, pb, nb)
    # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    bias = (k_joint - 1).astype(np.float64) * float(k_y - 1) / (2.0 * n)
    bias[k_joint <= 1] = 0.0
    return bias


def _scaled_floor_or_none(
    factors_data: np.ndarray,
    nbins: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    classes_y: np.ndarray,
    freqs_y: np.ndarray,
    n_permutations: int,
    quantile: float,
    random_seed: Any,
    device_only: bool,
) -> "float | None":
    """The mm-debiased floor from a row subsample (``_pair_floor_scaled``), or ``None`` when the exact floor has to be computed; the decision is logged at INFO."""
    from ._pair_floor_scaled import scaled_pair_floor

    floor_scaled, scaling = scaled_pair_floor(
        pooled_pair_permutation_null_joint_mi_floor,
        factors_data,
        nbins,
        pair_a,
        pair_b,
        classes_y,
        freqs_y,
        n_permutations=n_permutations,
        quantile=quantile,
        random_seed=random_seed,
        device_only=device_only,
        k_joint_of_pairs=_pairwise_occupied_joint_k,
    )
    if floor_scaled is not None:
        logger.info(
            "order-2 maxT floor %.3e from %d of %d rows (calibration rho %.3f, factor %.3f)",
            floor_scaled,
            scaling["n_sub"],
            int(factors_data.shape[0]),
            scaling["rho"],
            scaling["factor"],
        )
    elif "rho" in scaling or "n_sub" in scaling:
        logger.info("order-2 maxT floor computed on every row: %s", scaling.get("why"))
    return floor_scaled


def _pooled_shuffle_maxima(factors_data, pa, pb, nb, classes_y, fy, K, random_seed, mm_bias, device_only, cap):
    """The K per-shuffle maxima of the pair pool's joint MI: the maxT null sample the floor takes its quantile of."""
    from .info_theory import batch_pair_mi_perm_batched
    from ._pair_mi_perm_cuda import DeviceKernelDeclinedError, floor_backend_choice, pair_mi_perm_matrix_cuda

    n = int(factors_data.shape[0])
    n_pairs = int(pa.shape[0])
    y_perms = _sequential_label_shuffles(classes_y, K, random_seed)
    # One device launch replays all K shuffles for every pair when the host's tuning-cache entry prefers it (and the shape fits); the shuffles above are the same host draws either way.
    all_mis = None
    if floor_backend_choice(n, n_pairs) == "cuda":
        all_mis = pair_mi_perm_matrix_cuda(factors_data, pa, pb, nb, y_perms, fy, cap)
    if all_mis is None:
        if device_only:
            raise DeviceKernelDeclinedError("the one-launch device kernel does not apply to this pool")
        # Reachable from the FE pair sweep's threaded paths; see mlframe._numba_parallel_guard.
        with parallel_kernel_entry():
            all_mis = batch_pair_mi_perm_batched(factors_data, pa, pb, nb, y_perms, fy, cap)  # (K, n_pairs)
    # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    maxes = np.empty(K, dtype=np.float64)
    for k in range(K):
        mis = all_mis[k]
        if mm_bias is not None and mis.size:
            mis = mis - mm_bias
        maxes[k] = float(np.max(mis)) if mis.size else 0.0
    return maxes


def pooled_pair_permutation_null_joint_mi_floor(
    factors_data: np.ndarray,
    nbins: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    classes_y: np.ndarray,
    freqs_y: np.ndarray,
    *,
    n_permutations: int = 25,
    quantile: float = 0.95,
    random_seed: int | None = None,
    mm_debias: bool = False,
    device_only: bool = False,
    mm_bias: "np.ndarray | None" = None,
    scaled: "bool | None" = None,
) -> float:
    """Return the ORDER-2 maxT permutation-null floor for a prospective-pair pool.

    The FE step ranks prospective engineered PAIRS by the JOINT MI of
    ``(x_i, x_j; y)`` over an O(p^2) candidate pool. At high p the MAXIMUM joint
    MI over PURE-NOISE pairs is a positive order statistic that grows with the
    pool size - the SAME best-of-p selection bias the order-1 floor rejects, now
    at order 2. The per-pair prevalence gates (``fe_min_pair_mi_prevalence`` /
    ``fe_synergy_min_prevalence``) are PER-PAIR; they centre each pair's own
    finite-sample bias but do NOT account for the max-over-pool selection, so a
    wide noise matrix still surfaces "synergistic-looking" noise pairs whose
    joint MI is merely the best chance hit.

    This is the Westfall-Young maxT step-down null on the SELECTION statistic:
    shuffle the discretised target ``classes_y`` K times (destroying every X-y
    dependency while preserving each column's marginal distribution AND the pool
    size), and for each shuffle record the MAXIMUM joint MI over the WHOLE
    candidate pair pool via the SAME batched plug-in joint-MI estimator the FE
    screen scores ``pair_mi`` with (:func:`batch_pair_mi_prange`), so the floor
    is on the exact same scale as the values it gates. The ``quantile``-th
    quantile of that K-sample max-distribution is a joint-MI floor a genuine
    synergy pair (XOR / product / bilinear - joint MI FAR above chance) clears
    and the best-of-p noise pair does not.

    ``classes_y`` is the per-row ordinal target code (the array the FE joint-MI
    sweep scores against); ``freqs_y`` its class-probability vector, INVARIANT
    under permutation (relabelling rows only), so it is reused across shuffles.
    The floor is applied IN ADDITION to the existing per-pair prevalence gates.

    Returns ``0.0`` (a no-op floor) when the pool is degenerate (n too small,
    fewer than two candidate pairs, single-class target, or no permutations
    requested), so callers can unconditionally compare ``pair_mi >= floor``.

    The K shuffled joint-MI matrices come from the one-launch device kernel (``_pair_mi_perm_cuda``) when the host's tuning-cache entry prefers it and the shape fits, else from the
    permutation-batched CPU kernel; both read the same host shuffles. ``device_only`` skips the CPU kernel and raises ``DeviceKernelDeclinedError`` instead, so a caller with its own
    fallback can take it.

    MM-DEBIAS (2026-06-09, IRON RULE). When ``mm_debias`` the FE
    joint-prevalence RATIO gate downstream subtracts the Miller-Madow joint-MI
    bias from its ``pair_mi`` denominator, which LOWERS the bar and admits more
    pairs. To keep this floor (the outer best-of-pool guard) on the SAME scale -
    so lowering the ratio bar does NOT weaken the floor - we subtract the per-pair
    Miller-Madow MI bias ``(k_joint-1)(k_y-1)/2n`` (occupied joint-K, #4) from EACH
    pair's joint MI BEFORE the per-shuffle max. The per-pair bias is permutation-
    invariant (X-columns + k_y unchanged under y-shuffle), so it is precomputed once
    and applied to every shuffle, and the caller subtracts the IDENTICAL per-pair
    term from the observed ``pair_mi`` before the ``>= floor`` comparison (consistent
    debias on both sides). ``->`` the raw floor as ``n -> inf``.

    ``scaled``: with ``mm_debias`` and a pool large enough to matter (``_pair_floor_scaled``) the floor comes from a row subsample times ``n_sub / n`` after the scaling error was measured on a block of the pairs
    (``None``, the default, tries it; ``False`` computes the exact floor, as ``MLFRAME_FE_PAIR_FLOOR_SCALED=0`` does for every call).
    """
    n = int(factors_data.shape[0])
    _validate_pair_floor_inputs(factors_data, nbins, pair_a, pair_b, classes_y, freqs_y)
    n_pairs = int(pair_a.shape[0])
    if n < 8 or n_permutations < 1 or n_pairs < 2:
        return 0.0
    k_y = int(shape_of(freqs_y)[0])
    if k_y < 2:
        return 0.0
    if mm_debias and scaled is not False:
        floor_scaled = _scaled_floor_or_none(factors_data, nbins, pair_a, pair_b, classes_y, freqs_y, n_permutations, quantile, random_seed, device_only)
        if floor_scaled is not None:
            return floor_scaled

    # ROW-SUBSAMPLE the floor compute (noise-floor-cap regime). The floor is a q=0.95
    # QUANTILE of the per-shuffle MAX joint-MI over the O(p^2) pool - a COARSE noise threshold, not a
    # precise per-pair statistic. Its dominant term is the finite-sample plug-in MI bias ~ (k_joint-1)
    # (k_y-1)/2n, so subsampling rows raises the floor slightly (more CONSERVATIVE: it rejects the same
    # noise pairs and MORE), while the SURVIVORS' observed pair_mi is still scored at the FULL screen n
    # by the caller. Selection holds because genuine synergy pairs sit far above the (still-small) floor
    # even at the cap; validated selection-IDENTICAL at cap>=10k (bench_pair_maxt_floor_subsample.py:
    # full-30k floor=0.0177 540ms vs cap-15k 0.0366 1.83x IDENTICAL, cap-10k 2.41x IDENTICAL). Gated on
    # the detectable safe condition n>cap; env-tunable MLFRAME_FE_PAIR_MAXT_MAX_ROWS (default 15000, set
    # 0 to disable). Contiguous head-view => zero-copy (the screen matrix is already a random subsample).
    # When mm_debias is on, the caller subtracts the IDENTICAL per-pair MM bias (computed at FULL n) from
    # the observed pair_mi at the gate, so the floor's internal bias must stay on the full-n scale too -
    # skip the cap in that mode to preserve the consistent-debias-on-both-sides contract.
    _max_rows = 0 if mm_debias else _pair_maxt_max_rows()
    if 0 < _max_rows < n:
        factors_data = factors_data[:_max_rows]
        classes_y = np.asarray(classes_y)[:_max_rows]
        n = _max_rows
        # freqs_y must match the subsample scale (per-shuffle MI normalises by this y-marginal).
        # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
        freqs_y = np.bincount(np.asarray(classes_y).astype(np.int64), minlength=k_y).astype(np.float64) / n

    # Reuse the exact batched plug-in joint-MI estimator the FE pair screen scores ``pair_mi`` with (CPU njit
    # prange - deterministic, GPU-independent), so the per-shuffle max is on the same scale as the gated value.
    # The permutation-BATCHED variant computes each pair's joint encoding + x-marginal ONCE and reuses them across
    # all K shuffles (only the (joint, y_perm) contingency re-runs per shuffle) - ~1.71x, bit-identical.
    from mlframe.feature_selection.filters.info_theory.shared import joint_cardinality_cap

    pa = np.ascontiguousarray(pair_a, dtype=np.int64)
    pb = np.ascontiguousarray(pair_b, dtype=np.int64)
    nb = np.ascontiguousarray(nbins)
    fy = np.ascontiguousarray(freqs_y, dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties

    mm_bias = _resolve_mm_bias(mm_debias, mm_bias, factors_data, pa, pb, nb, k_y)

    K = int(n_permutations)
    # The retry of an FE step asks for the same floor over the same pool: remember the K per-shuffle maxima by the content of the inputs (the quantile is taken from them).
    memo_key = None
    if n_pairs * K * n >= _PAIR_FLOOR_MEMO_MIN_WORK:
        from ._pair_mi_perm_cuda import floor_backend_choice as _backend_choice

        memo_key = _PAIR_FLOOR_MEMO.key(
            [factors_data, pa, pb, nb, classes_y, fy],
            K,
            random_seed,
            bool(mm_debias),
            bool(device_only),
            int(joint_cardinality_cap()),
            _backend_choice(n, n_pairs),
        )
        remembered = _PAIR_FLOOR_MEMO.get(memo_key)
        if remembered is not None:
            return maxt_floor(remembered, float(quantile))
    maxes = _pooled_shuffle_maxima(factors_data, pa, pb, nb, classes_y, fy, K, random_seed, mm_bias, device_only, joint_cardinality_cap())

    if memo_key is not None:
        _PAIR_FLOOR_MEMO.put(memo_key, maxes)
    return maxt_floor(maxes, float(quantile))


def pooled_triple_permutation_null_joint_mi_floor(
    factors_data: np.ndarray,
    nbins: np.ndarray,
    triple_a: np.ndarray,
    triple_b: np.ndarray,
    triple_c: np.ndarray,
    classes_y: np.ndarray,
    freqs_y: np.ndarray,
    *,
    n_permutations: int = 25,
    quantile: float = 0.95,
    random_seed: int | None = None,
) -> float:
    """Return the ORDER-3 maxT permutation-null floor for a candidate-TRIPLE pool.

    The mandatory safety rail for any 3-way interaction proposer (the
    surrogate-GBM split-co-occurrence seeder #6, the CMI-lattice #10, ...): the
    triplet / quadruplet FE modules historically seed by univariate top-N and lack
    an order-MATCHED permutation floor, so OPENING 3-way generation WILL surface
    chance-max noise triples - a wide noise matrix's MAXIMUM 3-D joint MI over the
    proposed triple pool is a positive order statistic that grows with the pool size,
    the SAME best-of-pool selection bias the order-1 / order-2 floors reject, now at
    order 3 (and STRONGER: the 3-way joint cardinality inflates the plug-in joint MI
    further).

    This is the Westfall-Young maxT step-down null on the order-3 selection statistic:
    shuffle the discretised target ``classes_y`` K times (destroying every X-y
    dependency while preserving each column's marginal AND the pool size), and for each
    shuffle record the MAXIMUM 3-way joint MI over the WHOLE candidate-triple pool via
    the SAME batched plug-in joint-MI estimator the screen scores a triple with
    (:func:`batch_triple_mi_prange`, which dense-renumbers the 3-way joint so its
    cardinality stays <= n). The ``quantile``-th quantile of that K-sample
    max-distribution is a joint-MI floor a genuine 3-way needle (XOR / triple product
    - joint MI FAR above chance) clears and the best-of-pool noise triple does not.

    ``classes_y`` is the per-row ordinal target code; ``freqs_y`` its class-probability
    vector, INVARIANT under permutation, so it is reused across shuffles. The floor is
    applied IN ADDITION to any per-triple gates, mirroring the order-2 floor's role.

    Returns ``0.0`` (a no-op floor) when the pool is degenerate (n too small, fewer than
    two candidate triples, single-class target, or no permutations requested), so callers
    can unconditionally compare ``triple_mi >= floor``. ``->`` the raw chance ceiling as
    the pool shrinks (a proposer-pruned small triple pool is LESS punishing than all
    C(p, 3) - tighter multiple-comparison correction, the architectural through-line).
    """
    n = int(factors_data.shape[0])
    _validate_triple_floor_inputs(factors_data, nbins, triple_a, triple_b, triple_c, classes_y, freqs_y)
    n_triples = int(triple_a.shape[0])
    if n < 8 or n_permutations < 1 or n_triples < 2:
        return 0.0
    k_y = int(shape_of(freqs_y)[0])
    if k_y < 2:
        return 0.0

    # Reuse the exact batched plug-in 3-way joint-MI kernel a triple is scored with
    # (CPU njit prange - deterministic, GPU-independent for the floor compute), so the
    # per-shuffle max is on the same scale as the gated ``triple_mi``. The order-2 floor
    # above uses ``batch_pair_mi_perm_batched`` to hoist the permutation-invariant joint
    # code/marginal out of the K-shuffle loop; mirror that here with the order-3 sibling
    # (the raw dense-renumbered triple code is likewise invariant under a y-permutation).
    from .info_theory import batch_triple_mi_perm_batched
    from mlframe.feature_selection.filters.info_theory.shared import joint_cardinality_cap

    ta = np.ascontiguousarray(triple_a, dtype=np.int64)
    tb = np.ascontiguousarray(triple_b, dtype=np.int64)
    tc = np.ascontiguousarray(triple_c, dtype=np.int64)
    nb = np.ascontiguousarray(nbins)
    # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    fy = np.ascontiguousarray(freqs_y, dtype=np.float64)

    rng = np.random.default_rng(random_seed)
    K = int(n_permutations)
    y_perm = np.ascontiguousarray(classes_y).astype(np.int64).copy()
    y_perms = np.empty((K, y_perm.shape[0]), dtype=np.int64)
    for k in range(K):
        rng.shuffle(y_perm)  # SAME sequential in-place shuffles as the per-shuffle loop -> identical permutations
        y_perms[k] = y_perm
    all_mis = batch_triple_mi_perm_batched(factors_data, ta, tb, tc, nb, y_perms, fy, joint_cardinality_cap())  # (K, n_triples)
    # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    maxes = np.empty(K, dtype=np.float64)
    for k in range(K):
        mis = all_mis[k]
        maxes[k] = float(np.max(mis)) if mis.size else 0.0

    return maxt_floor(maxes, float(quantile))


def pairwise_mm_joint_bias(
    factors_data: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    nbins: np.ndarray,
    k_y: int,
) -> np.ndarray:
    """Per-pair Miller-Madow joint-MI bias ``(k_joint-1)(k_y-1)/2n`` (occupied
    joint-K) for a candidate-pair pool. Public wrapper around
    :func:`_pairwise_occupied_joint_k` so the FE gate can subtract the SAME per-pair
    term from the observed ``pair_mi`` that the MM-debiased maxT floor subtracted
    from its per-shuffle joint MIs (IRON RULE: consistent debias on both sides).
    Returns an all-zero vector when ``k_y <= 1`` (degenerate target)."""
    n = int(factors_data.shape[0])
    _validate_pair_columns(factors_data, nbins, pair_a, pair_b)
    pa = np.ascontiguousarray(pair_a, dtype=np.int64)
    pb = np.ascontiguousarray(pair_b, dtype=np.int64)
    nb = np.ascontiguousarray(nbins)
    if int(k_y) <= 1 or n <= 0:
        # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
        return np.zeros(int(pa.shape[0]), dtype=np.float64)
    k_joint = _pairwise_occupied_joint_k(factors_data, pa, pb, nb)
    # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    bias = (k_joint - 1).astype(np.float64) * float(int(k_y) - 1) / (2.0 * n)
    bias[k_joint <= 1] = 0.0
    return bias
