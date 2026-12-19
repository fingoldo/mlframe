"""Resident-GPU twin of the maxT permutation-null pooled gain floor (iter16, 2026-06-23).

``_permutation_null._pooled_gain_floor_perms_njit`` is a ``(nperm x ncand x n)`` histogram-MI loop: for every target shuffle and every candidate it rebuilds the
joint H(x, y_perm) contingency table and tracks the per-shuffle MAX corrected marginal MI over the pool. The X-codes, the per-candidate marginal entropy ``h_x``
and the Miller-Madow bias are permutation-INVARIANT (precomputed once on host, cheap); only the joint entropy changes per shuffle. This is the textbook resident
pattern - ONE batched workload, no per-pair launches (the trap that sank iter13's per-pair ``score_pair_combos``): upload the invariant operands ONCE, run the
whole (perm x cand) histogram + MI + per-shuffle-max reduction on the device, and D2H only the (nperm,) per-shuffle maxes.

GATE: engages only where a per-host KTC crossover (``_permutation_null_resident_ktc.permnull_use_resident``)
MEASURED the resident path faster than the njit kernel; otherwise the caller stays on the exact njit. On a small card (GTX 1050 Ti, 6 SMs) the crossover favours
the resident path only at LARGE (nperm * ncand * n) - the production tabular F2 floor (ncand<=9, nperm=200, n=100k) may stay CPU there, which is correct.

SELECTION-EQUIVALENCE: the per-cell ``-p*log(p)`` accumulation differs from the njit kernel ONLY in FP reduction order (the njit loops cells in code-ascending
order; cupy's segmented reduction sums in a hardware-defined order). Both are exact plug-in entropies of the SAME integer contingency table, so the per-shuffle
max corrected MI matches to fp64 round-off (~1e-15), far below the floor's selection scale (``np.quantile`` of the maxes). The host caller owns the final
``np.quantile`` so the floor value is computed identically.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
from mlframe.utils.log_throttle import log_throttle
from mlframe.feature_selection.filters._device_sort_safe import device_argsort, device_sort  # noqa: F401  (thrust aborts the process on a short pool)
from mlframe.feature_selection.filters._permutation_null_joint_kernel import _SHARED_TABLE_BYTES, perm_joint_counts
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")

# process-level circuit breaker, mirroring _permutation_null_pair_resident.py's order-2 _PAIR_MAXT_GPU_FAILED exactly. A WDDM-TDR cudaErrorLaunchFailure on a
# small/weak card POISONS the CUDA context, so every subsequent order-1 resident-floor attempt this process re-faults; without this (and without ANY logging -
# this file had none before this fix), a real device fault would silently re-attempt the GPU on every screen_predictors/ FE call for the rest of the fit with zero
# trace in the logs. Trip on the FIRST fault; reset only via reset_order1_maxt_gpu_circuit_breaker() (tests).
_ORDER1_MAXT_GPU_FAILED = False


def trip_order1_maxt_gpu_circuit_breaker() -> None:
    """Mark the resident order-1 maxT GPU path dead for the rest of the process (called on a launch fault)."""
    global _ORDER1_MAXT_GPU_FAILED
    _ORDER1_MAXT_GPU_FAILED = True


def reset_order1_maxt_gpu_circuit_breaker() -> None:
    """Re-arm the resident order-1 maxT GPU path (tests / after a fresh CUDA context)."""
    global _ORDER1_MAXT_GPU_FAILED
    _ORDER1_MAXT_GPU_FAILED = False


def order1_maxt_gpu_circuit_breaker_tripped() -> bool:
    """Whether the order-1 resident maxT GPU path is currently poisoned (skip GPU, use CPU njit floor)."""
    return _ORDER1_MAXT_GPU_FAILED

# Working-set budget so the largest intermediate - the (chunk_cand * chunk_perm * n) int64 joint-code array - stays well inside a small (4GB) card. We size the
# (cand, perm) tile so that ``cc * pb * n * 8`` bytes is bounded; below ~96M cells -> ~768MB for the joint plus a same-size bincount input, comfortably under 4GB
# with headroom for the operand uploads. Candidates and perms are BOTH tiled.
_PERMNULL_TILE_CELLS = 24_000_000  # cc * pb * n upper bound (int64 cells); ~192MB per (joint) buffer


def _narrow_codes(codes: Any, cap: int) -> Any:
    """The integer code array ``codes`` (values below ``cap``) as ``uint8`` / ``uint16`` when ``cap`` allows, else unchanged; a non-integer array is returned as it is.

    A device array is narrowed on the device: the device-born shuffles came as int32, which kept the joint-count kernel off its four-rows-a-word byte path (37 G additions a second against
    75 at the 100000 x 10000 fit's 30000-row floor)."""
    if hasattr(codes, "__cuda_array_interface__") and not isinstance(codes, np.ndarray):
        kind = getattr(getattr(codes, "dtype", None), "kind", "")
        if kind not in "iu" or cap <= 0:
            return codes
        if cap <= 256 and codes.dtype.itemsize > 1:
            return codes.astype("uint8")
        if cap <= 65536 and codes.dtype.itemsize > 2:
            return codes.astype("uint16")
        return codes
    if not isinstance(codes, np.ndarray) or codes.dtype.kind not in "iu" or cap <= 0:
        return codes
    if cap <= 256 and codes.dtype.itemsize > 1:
        return codes.astype(np.uint8)
    if cap <= 65536 and codes.dtype.itemsize > 2:
        return codes.astype(np.uint16)
    return codes


def narrow_code_bytes(codes: Any, cap: int) -> int:
    """Device bytes of ``codes`` once :func:`_narrow_codes` has narrowed them (what an admission must count: the host int32 codes of a 10000-column pool are four times their uint8 upload)."""
    a = np.asarray(codes) if isinstance(codes, np.ndarray) else codes
    item = int(a.dtype.itemsize)
    if isinstance(a, np.ndarray) and a.dtype.kind in "iu" and cap > 0:
        item = min(item, 1 if cap <= 256 else 2 if cap <= 65536 else item)
    return int(a.size) * item


_MI_MAX_KERNEL: Any = None


def _mi_max_over_candidates() -> Any:
    """The reduction kernel ``max over candidates of ((H(x) + H(y)) - H(x, y_perm)) - bias``: it replaces the three elementwise launches and the max of the corrected-MI chain."""
    global _MI_MAX_KERNEL
    if _MI_MAX_KERNEL is None:
        import cupy as cp

        _MI_MAX_KERNEL = cp.ReductionKernel(
            # Intentional float64: MI null maxima reduce in double
            "float64 hxy, float64 hx, float64 mm, float64 hy",
            # Intentional float64: MI null maxima reduce in double
            "float64 out",
            "((hx + hy) - hxy) - mm",
            "fmax(a, b)",
            "out = a",
            "-1.7976931348623157e308",
            "perm_null_mi_max",
        )
    return _MI_MAX_KERNEL


_RUNNING_MAX: Any = None


def _running_max() -> Any:
    """``best = max(best, x)`` in place in one launch (``cp.maximum(best, x, out=best)`` copies ``best`` first because the output overlaps an input)."""
    global _RUNNING_MAX
    if _RUNNING_MAX is None:
        import cupy as cp

        # Intentional float64: MI null maxima reduce in double
        _RUNNING_MAX = cp.ElementwiseKernel("float64 x", "float64 best", "best = fmax(best, x)", "perm_null_running_max")
    return _RUNNING_MAX


def pooled_gain_floor_perms_cupy(
    scaled_flat: np.ndarray, offsets: np.ndarray, joint_card: np.ndarray, h_x: np.ndarray, mm_bias: np.ndarray, h_y: float, y_perms: Any, inv_n: float, nbins_y: int = 0
) -> np.ndarray:
    """Resident cupy twin of :func:`_permutation_null._pooled_gain_floor_perms_njit`. Same signature; returns
    a host ``(nperm,)`` double array of the per-shuffle MAX corrected marginal MI over the candidate pool.

    All heavy arrays are uploaded ONCE and the whole (perm x cand) histogram + MI + per-shuffle-max runs on the device. ``joint_card`` may be ragged across
    candidates, so candidates are processed in chunks of a fixed working size; within a chunk every candidate's joint table is padded to the chunk's max cardinality
    (empty padding cells contribute 0 to the entropy, exactly like the njit ``if c>0`` guard).

    ``nbins_y``: the class count of the shuffles (``joint_card`` is bins x ``nbins_y``). Given, a pool of contiguous candidate segments takes the bit-set backend where
    :func:`_permutation_null_bits.floor_bits_applies` measured it faster (the same corrected MI from popcounts of bin and class bit sets instead of a shared-memory atomic a row)."""
    import cupy as cp
    import cupyx

    nperm = int(y_perms.shape[0])
    n = int(y_perms.shape[1])
    ncand = int(offsets.shape[0] - 1)
    if nperm == 0 or ncand == 0:
        return np.zeros(nperm, dtype=np.float64)  # Intentional float64: MI statistic output compared at full precision

    jc_host = np.asarray(joint_card, dtype=np.int64)  # (ncand,) per-candidate joint cardinality (host)
    if int(nbins_y) >= 2:
        best_bits = _bits_backend_maxes(cp, scaled_flat, offsets, jc_host, mm_bias, y_perms, n, ncand, int(nbins_y))
        if best_bits is not None:
            return best_bits
    # a candidate's scaled code is x * nbins_y < its joint cardinality and a class code is below nbins_y <= that cardinality: the codes cross the bus in the narrowest unsigned type that holds the largest
    # cardinality (the joint-count kernel reads both at their own width), and a non-integer or out-of-range input goes up as it is
    cap = int(jc_host.max()) if jc_host.size else 0
    d_scaled = cp.asarray(_narrow_codes(scaled_flat, cap))  # (ncand*n,) int (>=0 joint base codes)
    d_yperms = cp.asarray(_narrow_codes(y_perms, cap))  # (nperm, n) int (>=0 class codes)
    d_off = cp.asarray(offsets, dtype=cp.int64)  # (ncand+1,) int64 flat segment offsets
    d_hx = cp.asarray(h_x, dtype=cp.float64)  # Intentional float64: plug-in entropy terms accumulated in f64 (ncand,) marginal H(x)
    d_mm = cp.asarray(mm_bias, dtype=cp.float64)  # Intentional float64: plug-in entropy terms accumulated in f64 (ncand,) Miller-Madow bias
    h_y = float(h_y)
    inv_n = float(inv_n)

    # Per-shuffle running max corrected MI over the pool (starts at 0.0 -> the njit ``best=0.0`` floor; MI is
    # clamped implicitly by the running max never dropping below 0, matching ``if mi>best``).
    d_best = cp.zeros(nperm, dtype=cp.float64)  # Intentional float64: plug-in entropy terms accumulated in f64

    # Tile both candidates and perms so the (cc * pb * n) joint-code intermediate fits a small card.
    from ._permutation_null_pair_resident import _tile_cell_budget

    tile_cells = min(_PERMNULL_TILE_CELLS, _tile_cell_budget(cp))  # the cap, or what the pool's room holds at the bytes per cell of the entropy step
    cand_chunk = max(1, min(ncand, tile_cells // max(1, n)))
    for c0 in range(0, ncand, cand_chunk):
        c1 = min(c0 + cand_chunk, ncand)
        cc = c1 - c0
        # max_jc drives host-side shape/arange sizing, so read it from the HOST joint_card slice - a device
        # ``cp.max(...).item()`` here was a tiny per-chunk D2H scalar pull (latency, not bandwidth).
        max_jc = int(jc_host[c0:c1].max()) if c1 > c0 else 0
        if max_jc <= 0:
            continue
        # Gather this chunk's X-codes as (cc, n). Segments are contiguous length-n runs in scaled_flat
        # (offsets[j] = j*n in the order-1 caller, but read via offsets to stay faithful to any layout).
        starts = d_off[c0:c1]
        row_idx = starts[:, None] + cp.arange(n, dtype=cp.int64)[None, :]
        x_native = d_scaled[row_idx]  # (cc, n), at its own integer width
        d_hx_c = d_hx[c0:c1][:, None]
        d_mm_c = d_mm[c0:c1][:, None]

        # the fused counting kernel builds no (cc, pb, n) intermediate: its only buffer is the (cc * pb, max_jc) int32 tables, so a chunk takes as many shuffles as those tables fit the cell
        # budget (all of them at the fit's shapes: one counting, entropy and maximum launch per chunk instead of per shuffle, 7118 counting launches in the 100000 x 1000 fit); the scatter-add chain keeps the old tile
        fused = int(max_jc) * 4 <= _SHARED_TABLE_BYTES
        perm_chunk = max(1, (tile_cells // max(1, cc * max_jc)) if fused else (tile_cells // max(1, cc * n)))
        for p0 in range(0, nperm, perm_chunk):
            p1 = min(p0 + perm_chunk, nperm)
            pb = p1 - p0
            yp = d_yperms[p0:p1]  # (pb, n)
            # Joint flat index for the batched bincount: ((cand_local*pb + perm_local)*max_jc) + (x+y_perm). Padding cells (code >= jc[cand]) cannot occur: x in [0,
            # nbins_x*nbins_y) and y in [0, nbins_y) so x+y < jc by construction; padding to max_jc only leaves trailing zero-count cells per (cand, perm) slab, which
            # contribute 0 to the entropy exactly like the njit ``if c>0`` short-circuit. ONE fused launch builds every (candidate, shuffle) table
            # (`_permutation_null_joint_kernel`: the cell index x + y_perm formed in-kernel, the table in shared memory; 20 to 30x the chain below at the production shapes,
            # identical integer counts). A table too wide for shared memory takes the chain.
            counts_2d = perm_joint_counts(cp, x_native, yp, max_jc)
            if counts_2d is None:
                x_codes = x_native.astype(cp.int64)  # (cc, n)
                joint = (x_codes[:, None, :] + yp[None, :, :]).astype(cp.int64)  # (cc, pb, n)
                base = (cp.arange(cc, dtype=cp.int64)[:, None] * pb + cp.arange(pb, dtype=cp.int64)[None, :]) * max_jc  # (cc, pb)
                flat = (base[:, :, None] + joint).ravel()  # (cc*pb*n,)
                # scatter_add into a pre-zeroed buffer needs no max-pull (cp.bincount pulls the input max to the host on every call) and is sync-free; int32 counts hold the per-cell
                # totals (bounded by n) exactly; bit-identical integer histogram to bincount.
                counts_i = cp.zeros(cc * pb * max_jc, dtype=cp.int32)
                cupyx.scatter_add(counts_i, flat, cp.int32(1))
                counts_2d = counts_i.reshape(cc * pb, max_jc)
                del joint, flat, counts_i

            # Plug-in joint entropy H(x, y_perm) per (cand, perm): -sum p*log(p), p=count/n, 0-count -> 0. The per-(cand,perm)-row entropy over the max_jc joint cells is
            # exactly the fused rows-entropy kernel (one block per row, shared-mem reduction) -> ONE launch, replacing the counts*inv_n + where + log + where + sum chain.
            # Same float64 plug-in entropy -> selection-equivalent.
            from ._fe_batched_mi import _rows_entropy_and_k

            h_xy_flat, _ = _rows_entropy_and_k(counts_2d, inv_n)  # (cc*pb,)
            h_xy = h_xy_flat.reshape(cc, pb)  # (cc, pb)
            # the corrected MI of every (candidate, shuffle) and its maximum over the candidates in ONE reduction launch (the same operation order as ``((hx + hy) - hxy) - mm``), then the running max
            _running_max()(_mi_max_over_candidates()(h_xy, d_hx_c, d_mm_c, h_y, axis=0), d_best[p0:p1])  # in place: cupy copies an input that its output overlaps
            del counts_2d, h_xy_flat, h_xy

    return np.asarray(cp.asnumpy(d_best))


def _bits_backend_maxes(cp: Any, scaled_flat: Any, offsets: np.ndarray, jc_host: np.ndarray, mm_bias: np.ndarray, y_perms: Any, n: int, ncand: int, nbins_y: int) -> "np.ndarray | None":
    """The per-shuffle maxima from the bit-set backend, or ``None`` when it does not apply (the crossover, a layout other than ``ncand`` contiguous length-``n`` segments)."""
    from ._permutation_null_bits import floor_bits_applies, pooled_gain_floor_perms_bits

    nbins_x = jc_host // nbins_y
    if not floor_bits_applies(cp, int(nbins_x.max()), nbins_y, n):
        return None
    if not np.array_equal(np.asarray(offsets, dtype=np.int64), np.arange(ncand + 1, dtype=np.int64) * n):
        return None
    d_scaled = cp.asarray(_narrow_codes(scaled_flat, int(jc_host.max())))
    d_y = cp.asarray(_narrow_codes(y_perms, nbins_y))
    best = pooled_gain_floor_perms_bits(cp, d_scaled, ncand, n, nbins_x, nbins_y, mm_bias, d_y)
    return np.asarray(cp.asnumpy(best))


@oom_resilient
def gen_target_shuffles_cupy(y_codes: np.ndarray, nperm: int, dtype: type, random_seed: Optional[int]) -> object:
    """The ``(nperm, n)`` device target shuffles: one launch of the sort-free Feistel generator (``_permutation_shuffle_cuda``), or, with ``MLFRAME_SHUFFLE_GEN=sort``, the argsort of random keys of
    :func:`gen_target_shuffles_cupy_sorted`. The thrust argsort holds the GIL for nine tenths of its 40 to 125 ms and stalls every other lane of the fit; the kernel is asynchronous. ``None`` on a device
    error, so the caller falls back to the host generator."""
    import os

    if os.environ.get("MLFRAME_SHUFFLE_GEN", "").strip().lower() == "sort":
        return gen_target_shuffles_cupy_sorted(y_codes, nperm, dtype, random_seed)
    try:
        import cupy as cp

        from ._permutation_shuffle_cuda import shuffled_rows

        seed = 0x9E3779B9 if random_seed is None else (int(random_seed) & 0x7FFFFFFF)
        d_y = cp.asarray(np.ascontiguousarray(y_codes).astype(dtype, copy=False))  # one tiny (n,) upload
        return shuffled_rows(cp, d_y, int(nperm), seed)
    except Exception as e:
        reraise_oom(e)
        log_throttle(logger, "permnull_resident.shufflegen_failed", logging.WARNING, "device-resident shuffle-gen failed (%s), using the host shuffle-gen", e)
        return None


@oom_resilient
def gen_target_shuffles_cupy_sorted(y_codes: np.ndarray, nperm: int, dtype: type, random_seed: Optional[int]) -> object:
    """Generate the ``(nperm, n)`` target-shuffle matrix ON the device (argsort of random keys) and return it as a CUPY array, fed DIRECTLY into
    :func:`pooled_gain_floor_perms_cupy` (whose ``cp.asarray`` is a no-op on an already-device array). So the permutation matrix is BORN on the GPU: no host
    Fisher-Yates generation and no H2D upload of the ``(nperm, n)`` matrix (only the small ``(n,)`` target codes go up once). This is the residency-fair shuffle-gen
    the campaign left undone: on a small-VRAM card the ``(nperm, n)`` key+order buffers OOM at large n, so it is KTC-gated (``shufflegen_use_gpu``) and only fires
    where a per-host sweep measured it faster - a big-VRAM host - with the host njit/numpy gen as the default + fallback.

    Each row is a uniform permutation of ``y_codes`` (argsort of i.i.d. keys), a DIFFERENT stream than the host backends -> the floor is statistically equivalent,
    not byte-identical (same contract as the existing njit-gen crossover). Returns ``None`` on any cupy error / OOM so the caller falls back to the host gen."""
    try:
        import cupy as cp

        n = int(y_codes.shape[0])
        nperm = int(nperm)
        seed = 0x9E3779B9 if random_seed is None else (int(random_seed) & 0x7FFFFFFF)
        _rng = cp.random.default_rng(seed)
        d_y = cp.asarray(np.ascontiguousarray(y_codes).astype(dtype, copy=False))  # one tiny (n,) upload
        # float64 keys, not float32. float32 uniforms occupy only ~1.68e7 grid points, so the expected number of TIED pairs per row is n^2 / 2^25 -- about 10,700 at
        # n=600k and 1.2e5 at n=2M, and this path is gated to fire at exactly those sizes. `argsort` breaks ties by index, so tied positions keep their original relative
        # order and each row carries a small positive correlation with the identity permutation instead of being a uniform draw. The bias is conservative (the null band
        # inflates, so the maxT floor is slightly too strict and rejects marginal true candidates), but it makes the GPU floor a different estimator from the CPU
        # Fisher-Yates one, which the docstring's "statistically equivalent" claim does not cover.
        keys = _rng.random((nperm, n), dtype=cp.float64)  # Intentional float64: plug-in entropy terms accumulated in f64 # (nperm, n) i.i.d. sort keys, on device
        order = device_argsort(keys, axis=1)  # per-row permutation indices
        del keys
        out = d_y[order]  # (nperm, n) gathered shuffles, on device
        del order
        return out
    except Exception as e:
        reraise_oom(e)
        log_throttle(logger, "permnull_resident.shufflegen_failed", logging.WARNING, "device-resident shuffle-gen failed (%s), using the host shuffle-gen", e)
        return None
