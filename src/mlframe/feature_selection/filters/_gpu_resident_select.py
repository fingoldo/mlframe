"""GPU-resident FE: residency-buffer + radix-select order-statistic API (Tier E carve).

Carved VERBATIM out of ``_gpu_resident_fe.py`` (sibling re-export pattern) to bring the parent under the 1k-LOC ceiling. Holds the top-level order-statistic API
(``_radix_select_interior_edges`` / ``_radix_quantiles``) that dispatches to the rank-EXACT sort-free radix-select RawKernels. The kernel sources, their
lazy-compiled singletons, the coalesced-tiled-transpose kernels, and the per-host KTC dispatch helpers were carved further into the sibling
``_gpu_resident_select_kernels.py`` (LOC budget) and are re-exported below so every existing ``from ._gpu_resident_select import X`` name still resolves.

The gate helpers (``_cuda_present`` / ``_env_gpu_default_on`` / ``fe_gpu_*_enabled``) and the candidate-grid primitives stay in the PARENT and are imported
below; the parent re-exports every public/used name moved here so all ``from .._gpu_resident_fe import X`` paths still resolve byte-for-byte. The few
cross-sibling references (``_gpu_apply_prewarp`` in ``_gpu_resident_basis``) are LAZY-imported inside the function bodies to avoid an import cycle. No
kernel-source, dispatch-threshold, residency, or selection behavior changed.
"""
from __future__ import annotations

import logging
import threading

import numpy as np

from pyutilz.performance.gpu_hw_launch import block_size_for

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

# Fraction of the free VRAM a scratch buffer may take before the leaner kernel is used instead.


def _free_vram_bytes() -> int | None:
    """Free device memory in bytes, or None when it cannot be read."""
    try:
        import cupy as cp

        return int(cp.cuda.Device().mem_info[0])
    except Exception as exc:  # best-effort probe: an unreadable device means "unknown", and the caller then tries the allocation
        log_throttle(logger, "radix_free_vram_probe_failed", logging.DEBUG, "free-VRAM probe failed (%s: %s); the scratch allocation is tried without a budget check.", type(exc).__name__, exc)
        return None


def _scratch_fits(need_bytes: int) -> bool:
    """Whether a scratch buffer of ``need_bytes`` with its margin fits the free VRAM (True when the free size is unknown)."""
    from ._device_budget import with_margin

    free = _free_vram_bytes()
    return free is None or with_margin(need_bytes) <= free

from ._gpu_resident_select_kernels import (
    _RADIX_INTERP_CACHE,  # noqa: F401 -- tests clear this cache through the carve-out module's namespace
    _RADIX_SELECT_MAXR,
    _RADIX_STATIC_SHARED_BYTES,
    _get_radix_interp_kernel,
    radix_interp_get_or_build,
    _get_radix_select_f32_dispatch,
    _get_radix_select_interp_f64_kernel,
    _get_radix_select_interp_f64_v3_kernel,
    _get_radix_select_kernel,
    _resolve_radix_f32_variant,
    _resolve_radix_threads,
    _transpose_to_cm,
)
from ._gpu_resident_select_kernels import _transpose_cm_to_rm  # noqa: F401 - re-export only, see module docstring
from ._gpu_resident_select_kernels import fe_gpu_radix_edges_enabled  # noqa: F401 - re-export only, see module docstring
from ._gpu_resident_select_kernels import transpose_codes_to_cm  # noqa: F401 - re-export only, see module docstring


def _radix_cm_view(cand_gpu, cm_hint, data_is_cm: bool, n: int, K: int):
    """The (K, n) C-order column-major view the radix kernels read, chosen by the first applicable source.

    The order is the same as in the caller before this was split out: the block itself, then the
    materialise kernel's pre-transpose buffer, then the STRICT-f64 upcast of the f32 hint, then a transpose.
    """
    import cupy as cp

    if data_is_cm:
        data_cm = cand_gpu if cand_gpu.flags.c_contiguous else cp.ascontiguousarray(cand_gpu)
    elif cm_hint is not None and cm_hint.shape == (K, n) and cm_hint.flags.c_contiguous and cm_hint.dtype == cand_gpu.dtype:
        data_cm = cm_hint
    # Intentional float64: dtype identity check on the candidate matrix, not a compute dtype
    elif cm_hint is not None and cm_hint.shape == (K, n) and cm_hint.flags.c_contiguous and cm_hint.dtype == cp.float32 and cand_gpu.dtype == cp.float64:
        # STRICT-f64 fusion recovery (nsys-driven): under MLFRAME_FE_GPU_BINNING_DTYPE=float64 the discretize sibling upcasts the f32 materialise output to f64
        # (cand_gpu.astype(f64)) BEFORE calling in, so the f32 cm_hint's dtype no longer equals cand_gpu's and the launch-fusion above was SILENTLY defeated -> a full
        # transpose_f64 of the (n,K) f64 cand ran EVERY block (nsys F2 1M STRICT: transpose_f64 = 8.04% of GPU time, 242 calls / 1.20s). But cand_gpu here ==
        # cm_hint.astype(f64) EXACTLY: cand is the elementwise f32->f64 upcast of the SAME materialise output the (K,n) f32 hint holds, and f32->f64 is LOSSLESS and
        # COMMUTES with transpose (upcast(transpose(x)) == transpose(upcast(x))). So upcast the already-computed hint (12 B/elem, coalesced elementwise) instead of
        # re-transposing the f64 cand (16 B/elem tiled transpose) -> BIT-IDENTICAL data_cm (same order statistics -> same edges -> same codes), restoring the intended
        # fusion and dropping the transpose_f64 kernel on this path.
        # Intentional float64: bit-identical to cp.percentile's linear interpolation, which computes in float64
        data_cm = cm_hint.astype(cp.float64)
    else:
        data_cm = _transpose_to_cm(cand_gpu)  # (K, n) C-order = column-major (coalesced tiled-transpose kernel)
    return data_cm


def _launch_radix_f32_v4(cp, data_cm, n: int, K: int, ranks_g, R: int, osv, threads: int, shmem: int) -> bool:
    """Launch the compaction v4 f32 select into ``osv``; False (nothing launched) when it is off, did not compile or its scratch does not fit the VRAM budget."""
    from ._gpu_resident_select_f32_compact import _get_radix_select_f32_v4_kernel, _get_radix_select_f32_v5_kernel

    kern = _get_radix_select_f32_v4_kernel()
    if kern is None:
        return False
    kern = _get_radix_select_f32_v5_kernel() or kern
    from ._gpu_resident_select_f32_wide import FIRST_DIGIT_SHARED_BYTES, _get_radix_select_f32_v6_kernel

    kern6 = _get_radix_select_f32_v6_kernel()  # None unless MLFRAME_RADIX_F32_V6=1 (rejected as a default, see the module)
    if kern6 is not None:
        kern, shmem = kern6, max(int(shmem), FIRST_DIGIT_SHARED_BYTES)
    cap = max(1024, int(n) // 4)
    if not _scratch_fits(K * cap * 4):
        return False
    try:
        scratch = cp.empty((K, cap), dtype=cp.uint32)
        kern((K,), (threads,), (data_cm, np.int64(n), np.int32(K), ranks_g, np.int32(R), osv, scratch, np.int64(cap)), shared_mem=shmem)
        return True
    except Exception as exc:
        log_throttle(logger, "radix_f32_v4_launch_failed", logging.WARNING, "radix select: the f32 v4 compaction launch failed (%s: %s); using v3.", type(exc).__name__, exc)
        return False


def launch_radix_f32_select(cp: Any, data_cm: Any, n: int, K: int, ranks_g: Any, R: int, osv: Any, threads: int, shmem: int) -> None:
    """The ``(R, K)`` f32 order statistics of the ``(K, n)`` column-major ``data_cm`` into ``osv``: the compaction kernel (``v5``) where the per-host variant is ``v5``
    and its scratch fits the VRAM, else the dispatched one-block-a-column kernel (``v3`` / ``bsearch`` / ``linear``). Every f32 select of the package goes through here,
    so the variant the KTC sweep forces is the kernel that runs. At 100000 rows, 1000 columns and 38 ranks: 24.4 ms against 55.5 (v3) and 96.8 (bsearch)."""
    if _resolve_radix_f32_variant(int(n)) == "v5" and _launch_radix_f32_v4(cp, data_cm, n, K, ranks_g, R, osv, threads, shmem):
        return
    ker = _get_radix_select_f32_dispatch(n)
    ker((K,), (threads,), (data_cm, np.int64(n), np.int32(K), ranks_g, np.int32(R), osv), shared_mem=shmem)


def _launch_radix_v3(cp, kern3, data_cm, n, K, threads, ranks_g, R, interp, ne_rows, edges, shmem):
    """Launch the f64 select+interp kernel with the compaction scratch; the filled ``edges``, or ``None`` when the scratch would take too much of the free VRAM or the launch fails (each logged), so the caller falls back to the v2 kernel."""
    bi, ai, w = interp
    try:
        cap = max(1024, int(n) // 4)
        if not _scratch_fits(K * cap * 8):
            log_throttle(
                logger, "radix_v3_scratch_skipped", logging.INFO,
                "radix select: the compaction scratch (%.2f GiB for n=%d, K=%d) does not fit the free VRAM with its margin; using the v2 kernel.",
                K * cap * 8 / (1 << 30), int(n), int(K),
            )
            return None
        cand = cp.empty((K, cap), dtype=cp.uint64)
        kern3((K,), (threads,),
            (data_cm, np.int64(n), np.int32(K), ranks_g, np.int32(R),
             bi, ai, cp.ascontiguousarray(w), np.int32(ne_rows),
             cand, np.int64(cap), edges), shared_mem=shmem)
        return edges
    except MemoryError as exc:
        log_throttle(
            logger, "radix_v3_scratch_oom", logging.WARNING,
            "radix select: the v3 compaction scratch allocation ran out of memory (%s) for n=%d, K=%d; using the v2 kernel.", exc, int(n), int(K),
        )
    except Exception as exc:
        log_throttle(
            logger, "radix_v3_launch_failed", logging.WARNING,
            "radix select: the v3 compaction launch failed (%s: %s) for n=%d, K=%d; using the v2 kernel.", type(exc).__name__, exc, int(n), int(K),
        )
    return None


def _radix_select_interior_edges(cand_gpu, nbins: int, cm_hint=None, with_extremes: bool = False, data_is_cm: bool = False):
    """Return the (nbins-1, K) INTERIOR quantile edges of the resident (n, K) cupy ``cand_gpu`` via the sort-free radix-select kernel + cupy's exact 'linear'
    interpolation (reproduced in double). The edges are BIT-IDENTICAL (in the resulting codes) to ``cp.percentile(cand, linspace(0,100,nbins+1))[1:-1]``. Returns
    ``None`` if the radix path is inapplicable (R over the kernel cap, shared-mem over the device limit) so the caller uses the cp.percentile fallback. ``cand_gpu``
    must be C-contiguous (n, K).

    ``with_extremes`` (ncu/nsys-driven, 2026-07-15): also emit the column min/max as extra EXACT order statistics (rank 0 and rank n-1, interp weight 0 -> the
    interp formula degenerates to the order stat itself, no special-casing needed) computed in the SAME select pass, returning the FULL (nbins+1, K) edge matrix
    (min, interior..., max) instead of interior-only. This lets ``batched_quantile_bin_gpu`` skip its separate ``Xd.min(axis=0)``/``Xd.max(axis=0)`` reduction
    kernels (nsys: ~18%% of GPU time in the cupy-search microbench) for the price of +2 order statistics in an already-shared-mem-bounded kernel - a no-op when
    nbins-1 interior ranks already include ranks near 0/n-1 (union dedups), and at worst +2 slots against the R<=64 cap. Cached under a SEPARATE key from the
    interior-only path - the two modes never share or corrupt each other's cache entries.

    ``cm_hint`` (LAUNCH-FUSION 2026-06-27): an OPTIONAL (K, n) C-order column-major view of the SAME data as ``cand_gpu`` (e.g. the materialise kernel's
    pre-transpose cm buffer). When supplied, the internal ``_transpose_to_cm(cand_gpu)`` is SKIPPED - the chunk path already produced this exact buffer (the
    materialise kernel wrote cm then transposed it to the rm ``cand_gpu``), so the round-trip transpose pair (rm->cm here + cm->rm in materialise) collapses to ONE.
    The order statistics read the same values -> BIT-IDENTICAL edges. Validated shape (K, n) == (cand_gpu.shape[1], cand_gpu.shape[0]); any mismatch ignores the
    hint and transposes (safe).

    ``data_is_cm``: ``cand_gpu`` is itself the ``(K, n)`` C-order column-major block (what ``fused_gen_cm`` writes), so there is nothing to transpose and no copy is made.
    """
    import cupy as cp

    K, n = cand_gpu.shape if data_is_cm else cand_gpu.shape[::-1]
    is_f32 = cand_gpu.dtype == cp.float32
    # ALL of the order-statistic geometry (ranks, R, shared-mem gate, the cupy 'linear' interp gathers bi/ai/w, the device rank vector ranks_g) depends ONLY on (n,
    # nbins) - NOT the candidate data - so compute it ONCE per (n, nbins) and cache it. Was recomputed on EVERY per-candidate call (~11.6k x on the FE pair scan): the
    # np.unique host sort (cProfile: 12,149 calls / 4.05s = the top host-CPU cost on this path), the linspace/floor, the per-call device-attribute lookup, AND the
    # ranks H2D - all data-independent. A cached None records the "radix inapplicable" verdict (R over the kernel cap / shared-mem over the device limit) so the
    # caller's cp.percentile fallback is taken without recomputing. Selection-IDENTICAL: same ranks -> same order statistics -> bit-identical edges.
    _ik = (int(n), int(nbins), bool(with_extremes))
    def _build_interp_entry():
        """Order-statistic geometry + device gather vectors for (n, nbins), or None when the radix path does not apply."""
        # cupy 'linear' positions for the nbins-1 interior quantiles (q in (0,1)), float64 throughout.
        qfr = np.linspace(0.0, 100.0, int(nbins) + 1)[1:-1] / 100.0  # (nbins-1,) fractions
        idx = qfr * (n - 1)
        bel = np.floor(idx).astype(np.int64)
        abv = np.minimum(bel + 1, n - 1)
        if with_extremes:
            # exact order stats: rank 0 (min) and rank n-1 (max), interp weight 0 (bel==abv==that rank).
            idx = np.concatenate([[0.0], idx, [float(n - 1)]])
            bel = np.concatenate([[0], bel, [n - 1]]).astype(np.int64)
            abv = np.concatenate([[0], abv, [n - 1]]).astype(np.int64)
        uniq = np.unique(np.concatenate([bel, abv]))  # the order-statistic ranks to extract
        R = int(uniq.size)
        # shared-mem budget: R*256 uint32 histogram (host gate vs the device's per-block shared limit). The gate must reserve the kernels' STATIC __shared__ footprint
        # too - dynamic ``shmem`` ALONE near the limit, plus the static arrays, overflows the per-block budget and cuLaunchKernel raises CUDA_ERROR_INVALID_VALUE.
        shmem = R * 256 * 4
        try:
            dev = cp.cuda.Device()
            sh_limit = int(dev.attributes.get("MaxSharedMemoryPerBlock", 48 * 1024))
        except Exception as e:
            logger.warning("querying MaxSharedMemoryPerBlock failed, using the 48KiB default: %s", e)
            sh_limit = 48 * 1024
        if R > _RADIX_SELECT_MAXR or shmem > sh_limit - _RADIX_STATIC_SHARED_BYTES:
            return None  # radix path inapplicable for this (n, nbins)
        else:
            # cupy 'linear' interp gather indices + weight (bi/ai/w) - needed BEFORE the kernel for the fused f64 path, which interpolates in-kernel.
            ranks_g = cp.asarray(uniq, dtype=cp.int64)
            pos = {int(r): i for i, r in enumerate(uniq)}
            bi = cp.asarray(np.asarray([pos[int(b)] for b in bel], dtype=np.int64))
            ai = cp.asarray(np.asarray([pos[int(a)] for a in abv], dtype=np.int64))
            w = cp.asarray(np.ascontiguousarray(idx - bel))  # double weight_above = idx - floor(idx)
            return (bi, ai, w, ranks_g, int(R), int(shmem))

    _ic = radix_interp_get_or_build(_ik, _build_interp_entry)
    if _ic is None:
        return None  # cached: radix inapplicable -> cp.percentile
    bi, ai, w, ranks_g, R, shmem = _ic
    # COLUMN-MAJOR input (nvprof-driven): one block/column previously read data[i*K+col] from the (n,K) row-major buffer -> stride-K, gld_efficiency 12.5% (1/8
    # coalesced) on the dominant n-loop (4 byte-passes x n reads). Transpose to (K,n) C-order so consecutive threads read consecutive memory (data[col*n+i]) - one
    # transpose pass buys ~8x coalescing across the 4 passes. Values unchanged -> bit-identical order statistics. (The bin_codes step still uses the original (n,K)
    # cand_gpu.) Reuse the materialise kernel's pre-transpose (K, n) cm buffer when handed in (launch-fusion: skip the rm->cm transpose that exactly inverts
    # materialise's cm->rm). Validate shape/contiguity/dtype; else transpose.
    data_cm = _radix_cm_view(cand_gpu, cm_hint, data_is_cm, n, K)
    threads = _resolve_radix_threads(n)  # Lever B: per-host KTC-tuned block size (bit-identical edges)
    ne_rows = int(bi.shape[0])
    if not is_f32:
        # FUSED select+interp (launch-reduction): the f64 radix select keeps its R order statistics in shared memory and emits the (ne, K) interior edges directly - ONE
        # launch, no osv global, no separate radix_interp launch. Bit-identical to the two-kernel f64 path (same select body + same f64 interp).
        try:
            # Intentional float64: bit-identical to cp.percentile's linear interpolation, which computes in float64
            edges = cp.empty((ne_rows, K), dtype=cp.float64)
            kern3 = _get_radix_select_interp_f64_v3_kernel()
            if kern3 is not None:
                v3_edges = _launch_radix_v3(cp, kern3, data_cm, n, K, threads, ranks_g, R, (bi, ai, w), ne_rows, edges, shmem)
                if v3_edges is not None:
                    return v3_edges  # (nbins-1, K) double
            _get_radix_select_interp_f64_kernel()((K,), (threads,),
                (data_cm, np.int64(n), np.int32(K), ranks_g, np.int32(R),
                 bi, ai, cp.ascontiguousarray(w), np.int32(ne_rows), edges), shared_mem=shmem)
            return edges                  # (nbins-1, K) double
        except Exception as exc:
            log_throttle(
                logger, "radix_fused_interp_failed", logging.WARNING,
                "radix select: the fused f64 select+interp failed (%s: %s) for n=%d, K=%d; using the two-kernel path.", type(exc).__name__, exc, int(n), int(K),
            )
    osv = cp.empty((R, K), dtype=cand_gpu.dtype)
    # Lever C: dispatch the f32 path to the binary-search window-match variant where the per-host KTC selects
    # it (bit-identical order statistics, less warp divergence; base linear-scan = fallback). f64 unchanged.
    if is_f32:
        launch_radix_f32_select(cp, data_cm, n, K, ranks_g, R, osv, threads, shmem)
    else:
        _get_radix_select_kernel(is_f32)((K,), (threads,), (data_cm, np.int64(n), np.int32(K), ranks_g, np.int32(R), osv), shared_mem=shmem)
    # FUSED interpolation (launch-reduction): the two fancy-index gathers + diff + cp.where linear-interp collapse into ONE RawKernel that reads the two
    # order-statistic rows from ``osv`` and writes the (nbins-1, K) interior edges directly. Bit-identical to the cupy 'linear' interp (same f64 formula).
    # Intentional float64: bit-identical to cp.percentile's linear interpolation, which computes in float64 (the kernel widens the order statistics in the register)
    edges = cp.empty((ne_rows, K), dtype=cp.float64)
    _ker_interp = _get_radix_interp_kernel(osv.dtype)
    _total = ne_rows * K
    _threads = block_size_for(_ker_interp, work_items=_total)
    _ker_interp(((_total + _threads - 1) // _threads,), (_threads,), (osv, bi, ai, cp.ascontiguousarray(w), np.int32(K), np.int32(ne_rows), edges))
    return edges  # (nbins-1, K) double


_QUANTILE_PLANS: dict = {}
_QUANTILE_PLANS_LOCK = threading.Lock()
_SHARED_LIMIT: list = []


def _quantile_plan(cp: Any, n: int, q_fracs: Any) -> "tuple | None":
    """``(R, shared bytes, ranks, below-index, above-index, weight, nq)`` of a quantile set on ``n`` rows, or ``None`` when the radix select does not apply; kept per ``(n, q_fracs, device)``.

    The plan is a few dozen bytes of order-statistic ranks and interpolation weights that the call used to rebuild and upload (four small host-to-device copies) and to check against the
    device's shared-memory limit (an attribute query) every time; 3516 calls in a 30000 x 60 fit asked for a handful of distinct plans."""
    key = (int(n), tuple(float(q) for q in np.asarray(q_fracs, dtype=np.float64).ravel()), int(cp.cuda.Device().id))  # Intentional float64: statistic / reference vector in double precision (compared exactly with its host twin)
    with _QUANTILE_PLANS_LOCK:
        if key in _QUANTILE_PLANS:
            plan: "tuple | None" = _QUANTILE_PLANS[key]
            return plan
    # Intentional float64: bit-identical to cp.percentile's linear interpolation, which computes in float64
    qfr = np.asarray(q_fracs, dtype=np.float64)
    idx = qfr * (n - 1)
    bel = np.floor(idx).astype(np.int64)
    abv = np.minimum(bel + 1, n - 1)
    uniq = np.unique(np.concatenate([bel, abv]))  # order-statistic ranks to extract
    R = int(uniq.size)
    plan = None
    if R <= _RADIX_SELECT_MAXR:
        shmem = R * 256 * 4
        if not _SHARED_LIMIT:
            try:
                _SHARED_LIMIT.append(int(cp.cuda.Device().attributes.get("MaxSharedMemoryPerBlock", 48 * 1024)))
            except Exception as e:
                logger.warning("querying MaxSharedMemoryPerBlock failed, using the 48KiB default: %s", e)
                _SHARED_LIMIT.append(48 * 1024)
        # Reserve the kernels' STATIC __shared__ footprint (see _RADIX_STATIC_SHARED_BYTES): dynamic + static must fit the per-block limit, else cuLaunchKernel raises CUDA_ERROR_INVALID_VALUE.
        if shmem <= _SHARED_LIMIT[0] - _RADIX_STATIC_SHARED_BYTES:
            pos = {int(r): i for i, r in enumerate(uniq)}
            plan = (
                R, shmem, cp.asarray(uniq, dtype=cp.int64),
                cp.asarray(np.asarray([pos[int(b)] for b in bel], dtype=np.int64)), cp.asarray(np.asarray([pos[int(a)] for a in abv], dtype=np.int64)),
                cp.ascontiguousarray(cp.asarray(idx - bel)), int(qfr.size),  # double weight_above
            )
    with _QUANTILE_PLANS_LOCK:
        if len(_QUANTILE_PLANS) >= 256:
            _QUANTILE_PLANS.pop(next(iter(_QUANTILE_PLANS)))  # evict-ok: a quantile plan is a pure function of its key; a miss rebuilds the identical plan
        _QUANTILE_PLANS[key] = plan
    return plan


def _radix_quantiles(cand_gpu, q_fracs, *, data_is_cm: bool = False):
    """Per-column quantiles at ``q_fracs`` (fractions in [0,1]) over the resident (n, K) cupy ``cand_gpu`` via the SAME sort-free radix-select kernel + cupy 'linear'
    interpolation as ``_radix_select_interior_edges``. Returns ``(len(q_fracs), K)`` double, BIT-IDENTICAL to ``cp.percentile(cand, [q*100 ...], axis=0)`` (and to
    ``cp.median`` at q=0.5 - even-n linear interp == mean of the two middle order statistics). Returns ``None`` when the radix path is inapplicable (R over the
    kernel cap / shared-mem over the device limit) so the caller takes the cp.percentile fallback. ``cand_gpu`` must be a finite (n, K) cupy array.

    This generalises ``_radix_select_interior_edges`` (which is locked to ``linspace(0,100,nbins+1)`` binning edges) to ARBITRARY quantiles so the robust-scale /
    heavy-tail path (median, MAD-median, q25/q75) reuses the radix machinery instead of cp.median/cp.percentile's full per-call sort - one select+interp launch pair
    per quantile-set vs the sort's ~6-8. ``data_is_cm``: ``cand_gpu`` is the ``(K, n)`` C-contiguous column-major block, read without the transpose."""
    import cupy as cp

    cand_gpu = cp.ascontiguousarray(cand_gpu)
    if cand_gpu.dtype not in (cp.float32, cp.float64):  # Intentional float64: the radix kernels read double* on the f64 path, and the quantiles are float64 anyway
        cand_gpu = cand_gpu.astype(cp.float64)
    n, K = cand_gpu.shape[::-1] if data_is_cm else cand_gpu.shape
    _fr = np.asarray(q_fracs, dtype=np.float64)  # Intentional float64: quantile fractions, as cp.percentile forms them
    if n < 1 or not bool(np.all((_fr >= 0.0) & (_fr <= 1.0))):
        raise ValueError(f"radix quantiles: need n >= 1 rows and fractions within [0, 1] (got n={n}, fractions in [{_fr.min() if _fr.size else 0}, {_fr.max() if _fr.size else 0}])")
    is_f32 = cand_gpu.dtype == cp.float32
    plan = _quantile_plan(cp, n, q_fracs)
    if plan is None:
        return None
    R, shmem, ranks_g, bi, ai, w, nq = plan
    data_cm = cand_gpu if data_is_cm else _transpose_to_cm(cand_gpu)  # (K, n) coalesced (same as edges path); ``data_is_cm``: the caller already wrote that layout
    threads = _resolve_radix_threads(n)
    # Intentional float64: bit-identical to cp.percentile's linear interpolation, which computes in float64
    out = cp.empty((nq, K), dtype=cp.float64)
    if not is_f32:
        # FUSED select+interp (launch-reduction): the f64 radix select keeps its order statistics in shared
        # memory and emits the nq interior quantiles directly - ONE launch, no osv global, no separate interp.
        try:
            _get_radix_select_interp_f64_kernel()(
                (K,), (threads,), (data_cm, np.int64(n), np.int32(K), ranks_g, np.int32(R), bi, ai, w, np.int32(nq), out), shared_mem=shmem
            )
            return out
        except Exception as exc:
            log_throttle(
                logger, "radix_quantiles_fused_failed", logging.WARNING,
                "radix quantiles: the fused f64 kernel failed (%s: %s) for n=%d, K=%d; using the two-kernel path.", type(exc).__name__, exc, int(n), int(K),
            )
    osv = cp.empty((R, K), dtype=cand_gpu.dtype)
    if is_f32:
        launch_radix_f32_select(cp, data_cm, n, K, ranks_g, R, osv, threads, shmem)
    else:
        _get_radix_select_kernel(is_f32)((K,), (threads,), (data_cm, np.int64(n), np.int32(K), ranks_g, np.int32(R), osv), shared_mem=shmem)
    _ker = _get_radix_interp_kernel(osv.dtype)  # widens the order statistics in the register: cp.percentile's double interpolation, no widening copy
    total = nq * K
    t = block_size_for(_ker, work_items=total)
    _ker(((total + t - 1) // t,), (t,), (osv, bi, ai, w, np.int32(K), np.int32(nq), out))
    return out  # (len(q_fracs), K) double


def radix_order_statistics(cand_gpu: Any, ranks: Any, *, data_is_cm: bool = False) -> "Any":
    """``(len(ranks), K)`` order statistics (0-based ranks, values in the input dtype) of every column of the finite ``(n, K)`` cupy matrix: the values a column
    sort puts at those ranks, from the sort-free radix select. ``None`` when the select does not apply (too many ranks for the shared histograms, another dtype).

    ``data_is_cm``: ``cand_gpu`` is the ``(K, n)`` C-contiguous column-major form (one row per column), read as it is instead of transposed."""
    import cupy as cp

    from ._gpu_resident_select_kernels import _get_radix_select_kernel, _resolve_radix_threads

    if cand_gpu.ndim != 2 or cand_gpu.dtype not in (cp.float32, cp.float64):  # Intentional float64: the NaN canonicalisation has a kernel per float type
        return None
    if data_is_cm:
        K, n = int(cand_gpu.shape[0]), int(cand_gpu.shape[1])
    else:
        n, K = int(cand_gpu.shape[0]), int(cand_gpu.shape[1])
    uniq = np.unique(np.asarray(ranks, dtype=np.int64))
    R = int(uniq.size)
    if n < 1 or K < 1 or R < 1 or int(uniq[0]) < 0 or int(uniq[-1]) >= n or R > _RADIX_SELECT_MAXR:
        return None
    shmem = R * 256 * 4
    if shmem > int(cp.cuda.Device().attributes.get("MaxSharedMemoryPerBlock", 48 * 1024)) - _RADIX_STATIC_SHARED_BYTES:
        return None
    data_cm = cp.ascontiguousarray(cand_gpu) if data_is_cm else _transpose_to_cm(cp.ascontiguousarray(cand_gpu))
    osv = cp.empty((R, K), dtype=cand_gpu.dtype)
    ranks_g = cp.asarray(uniq, dtype=cp.int64)
    if cand_gpu.dtype == cp.float32:
        launch_radix_f32_select(cp, data_cm, n, K, ranks_g, R, osv, _resolve_radix_threads(n), shmem)
    else:
        _get_radix_select_kernel(False)((K,), (_resolve_radix_threads(n),), (data_cm, np.int64(n), np.int32(K), ranks_g, np.int32(R), osv), shared_mem=shmem)
    row = {int(r): i for i, r in enumerate(uniq)}
    return osv[cp.asarray([row[int(r)] for r in np.asarray(ranks, dtype=np.int64)], dtype=cp.int64)]


_MEDIAN_BLOCK_BYTES = 256 << 20
"""Bytes of the columns of a row-major matrix one radix median pass copies (a contiguous slice and its column-major transpose, each this size at most)."""


def radix_column_medians(cand_gpu: Any) -> "Any":
    """``cp.median`` of every column of the finite ``(n, K)`` matrix, in its dtype: the two middle order statistics from the radix select and their mean as
    ``cp.median`` forms it (``(a + b) / 2`` in the input dtype). ``None`` when the select does not apply.

    The select reads one row per column, so a row-major matrix is transposed for it; that is done a block of columns at a time (at most ``_MEDIAN_BLOCK_BYTES`` and what the pool
    can hand out), where the whole transposed copy sat beside the matrix (1 GB at 100000 x 2500 in the conditional gate, the peak of the 100000 x 10000 fit). A column's
    order statistics do not depend on the other columns, so the medians are the same."""
    import cupy as cp

    from ._fe_gpu_vram import pool_column_block

    n, k = int(cand_gpu.shape[0]), int(cand_gpu.shape[1])
    ranks = [(n - 1) // 2, n // 2]
    item = int(cand_gpu.dtype.itemsize)
    block = pool_column_block(
        cp, n, bytes_per_column_row=2 * item, min_block=1, fallback=k, what="radix_column_medians", max_block=max(1, _MEDIAN_BLOCK_BYTES // max(1, n * item))
    )
    parts = []
    for j0 in range(0, k, block):
        st = radix_order_statistics(cand_gpu if block >= k else cand_gpu[:, j0 : j0 + block], ranks)
        if st is None:
            return None
        parts.append((st[0] + st[1]) / cand_gpu.dtype.type(2))
        del st
    return parts[0] if len(parts) == 1 else cp.concatenate(parts)


def radix_quantiles_grouped(cand_gpu: Any, q_fracs: Any, group: int = 16) -> "Any":
    """:func:`_radix_quantiles` for more fractions than one radix launch holds: the fractions in groups of ``group`` (each order statistic is selected
    independently, so the stacked groups equal one launch over all of them, and ``cp.percentile``). ``None`` when a group is inapplicable or ``MLFRAME_RADIX_GROUPED=0``.
    """
    import os

    import cupy as cp

    if os.environ.get("MLFRAME_RADIX_GROUPED", "1").strip() == "0":
        return None
    fr = np.asarray(q_fracs, dtype=np.float64)  # Intentional float64: quantile fractions, as cp.percentile forms them
    if fr.size == 0:
        return None
    parts = []
    for s in range(0, int(fr.size), int(group)):
        part = _radix_quantiles(cand_gpu, fr[s : s + int(group)])
        if part is None:
            return None
        parts.append(part)
    return parts[0] if len(parts) == 1 else cp.concatenate(parts, axis=0)


# --- Carve re-exports (sibling pattern): the kernel-source / lazy-getter / KTC-dispatch block -> _gpu_resident_select_kernels.py, the fused-binning /
# resident-discretize block -> _gpu_resident_discretize.py, the materialise / operand-table / host-fast-path block -> _gpu_resident_materialise.py (all carved
# VERBATIM under the 1k ceiling). Rebind EVERY moved name (public AND underscore-private) into THIS namespace so every existing ``from ._gpu_resident_select
# import X`` and ``_gpu_resident_select.X`` path still resolves byte-for-byte. At the BOTTOM so the siblings' top-level back-imports (from ._gpu_resident_fe
# import ...) resolve during the partial-init import chain.
from . import _gpu_resident_select_kernels as _grsk
from . import _gpu_resident_discretize as _grd
from . import _gpu_resident_materialise as _grm
from typing import Any
for _m in (_grsk, _grd, _grm):
    for _n in dir(_m):
        if not _n.startswith("__") and _n not in globals():
            globals()[_n] = getattr(_m, _n)
del _m, _n
