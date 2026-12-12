"""Single-launch, full-pass CuPy ``RawKernel`` pair-MI backend using OPT-IN extended dynamic shared memory.

Numerics: the per-cell terms of the MI are reduced by a warp shuffle tree and the warp partials then in a serial sum, while the CPU finalize sums
sequentially. The two agree to the last ulp, so an exact-equality argmax over pairs can break a tie differently on the device.

Motivation (2026-07-16, wellbore-100k profiling, quiet machine): the production shape (n_classes_y=20,
max_joint up to 441 for a 21x21 numeric-numeric pair) exceeds ``MAX_JOINT_BINS_CUDA=256`` /
``MAX_Y_BINS_CUDA=16`` - compile-time caps on :func:`batch_pair_mi_cuda`'s STATIC (``cuda.shared.array``
with a fixed shape) shared-memory histogram, sized to fit the conservative 48KB-per-block budget every
CUDA device guarantees without opt-in. Raising those two constants was already tried and rejected
(2026-07-14, see ``_batch_pair_mi_cuda_kernels.py``'s ``MAX_Y_BINS_CUDA`` docstring): even the max value
that still fits 48KB static shared memory (joint<=256) is smaller than this shape's ``max_joint=441``, so
the full kernel stays rejected regardless of the Y-bins cap. Every rejection falls through to
:func:`batch_pair_mi_cuda_row_chunked`, whose fragmentation-driven per-launch overhead measured 78-92s of
a ~500-585s wellbore-100k fit wall (cProfile, clean/uncontended machine) - the single largest reproducible
CPU-orchestration-adjacent hotspot in that profile.

The row-chunked kernel's OWN inner histogram kernel is already efficient (shared-memory-staged, see
``_cuda_hist_kernel_shared_factory``) - the actual cost is the OUTER row/pair-chunking loop, which exists
solely because that kernel accumulates into a device-PERSISTENT GLOBAL buffer across multiple launches (a
requirement of processing ``factors_data`` in row-chunks). At the wellbore-100k scale ``factors_data`` is
~206MB (99401 rows x 518 cols x int32) - it fits a 4GB card's VRAM whole, so row-chunking is unnecessary
architecturally; only the STATIC 48KB shared-memory cap forced the chunked fallback.

This module removes BOTH constraints in one step: a RawKernel (not ``numba.cuda.jit``, whose shared memory
is always a Python-level, compile-time-constant-shaped ``cuda.shared.array`` and offers no supported way to
opt into >48KB dynamic shared memory in this numba version - checked directly, no public API found) using
``extern __shared__`` DYNAMIC shared memory, sized at RUNTIME to the actual ``(max_joint, n_classes_y)``
of the call, with the kernel's ``max_dynamic_shared_size_bytes`` property (CuPy-native, verified working)
set to opt into the device's EXTENDED per-block budget wherever the driver allows it (cc>=7.0: 96KB+;
verified live on this host's RTX 500 Ada Laptop GPU, cc 8.9: 48KB static vs 99KB opt-in). One kernel
launch (grid=n_pairs blocks) walks the FULL ``n_samples`` in one pass per pair, accumulates the joint
histogram in shared memory, and reduces straight to the final ``(n_pairs,)`` MI vector - no global
accumulator, no row-chunking, no pair-subchunking.

Falls back cleanly (returns ``None`` from the gate function) whenever the shape doesn't fit even the
opt-in budget, or CUDA/CuPy/the opt-in probe are unavailable - the existing ``batch_pair_mi_cuda`` /
``batch_pair_mi_cuda_row_chunked`` / CPU njit chain is untouched and remains the fallback of last resort.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional

import numpy as np
from numba import njit, prange
from pyutilz.performance.gpu_hw_launch import block_size_for

from mlframe._numba_parallel_guard import parallel_kernel_entry
from mlframe.feature_selection.filters._fast_host_ops import take_columns
from mlframe.utils.log_throttle import log_throttle

from ._kernel_types import render

# Guards the max_dynamic_shared_size_bytes property-set +
# launch pair below so a concurrent call with a different shared_bytes requirement cannot race and
# under-provision another thread's launch (same pattern/fix as _gpu_pairs.py's _SHARED_MEM_SET_LOCK).
_SHARED_MEM_SET_LOCK = threading.Lock()

logger = logging.getLogger(__name__)

try:
    import cupy as _cp

    _CUPY_AVAIL = True
except ImportError:
    _cp = None
    _CUPY_AVAIL = False

# Driver-reserved shared memory per block (observed ~1KB on cc 8.9 via ncu "Driver Shared Memory Per
# Block"; mirrors the headroom ``_hist_kernel_shared_fits_budget`` already uses for the row-chunked
# kernel's own shared-memory gate).
_DRIVER_SHARED_MEM_HEADROOM_BYTES = 2048

_SHARED_FUSED_KERNEL: Any = None  # lazy-compiled cp.RawKernel, cached process-wide


_PAIR_MI_SHARED_FUSED_SRC = render(r"""
extern "C" __global__
void pair_mi_shared_fused(
    const int* __restrict__ factors_data,   // (n_columns, n_samples) column-major int32: the columns the pairs reference, pair indices point into it
    const long long* __restrict__ pair_a,   // (n_pairs,)
    const long long* __restrict__ pair_b,   // (n_pairs,)
    const int* __restrict__ nbins,          // (n_columns,)
    const int* __restrict__ classes_y,      // (n_samples,)
    const {ACC}* __restrict__ freqs_y,     // (n_classes_y,)
    const long long n_samples, const int n_features, const int n_pairs,
    const int max_joint, const int n_classes_y, const {ACC} inv_n,
    {ACC}* __restrict__ mi_out             // (n_pairs,)
) {
    // Dynamic shared int32 histogram: [0:max_joint*n_classes_y) joint counts, then [.. +max_joint)
    // marginal (fx) counts - same flat layout as the row-chunked kernel's shared-staged variant.
    extern __shared__ int sh[];
    __shared__ {ACC} warp_sums[32];
    int n_joint_cells = max_joint * n_classes_y;
    int total_cells = n_joint_cells + max_joint;
    int tid = threadIdx.x, nt = blockDim.x;
    for (int i = tid; i < total_cells; i += nt) sh[i] = 0;
    __syncthreads();

    int p = blockIdx.x;
    if (p >= n_pairs) return;
    long long a = pair_a[p];
    long long b = pair_b[p];
    int nb_b = nbins[b];
    for (long long i = tid; i < n_samples; i += nt) {
        int va = factors_data[a * n_samples + i];
        int vb = factors_data[b * n_samples + i];
        int cls_x = va * nb_b + vb;
        int cls_y = classes_y[i];
        atomicAdd(&sh[cls_x * n_classes_y + cls_y], 1);
    }
    __syncthreads();
    // The marginal counts of the joint code are the row sums of the joint table: summing them here (max_joint threads, n_classes_y cells each) replaces a second shared atomic per row.
    for (int i = tid; i < max_joint; i += nt) {
        int s = 0;
        for (int j = 0; j < n_classes_y; ++j) s += sh[i * n_classes_y + j];
        sh[n_joint_cells + i] = s;
    }
    __syncthreads();

    // PARALLEL reduction across all max_joint*n_classes_y joint cells (was a single-thread serial loop
    // over up to ~8800+ cells including a log() call per occupied cell - the single largest cost in an
    // earlier version of this kernel, measured ~6x slower end-to-end than doing the histogram-accumulate
    // phase alone would suggest; see bench_batch_pair_mi_shared_fused.py). Every thread strides over a
    // disjoint subset of cells; partials combine by a fixed-order warp shuffle tree and a serial sum over
    // warps, so the result is bit-identical run to run (a shared atomicAdd on a {ACC} is order-dependent).
    {ACC} loc = 0.0;
    for (int idx = tid; idx < n_joint_cells; idx += nt) {
        int jc = sh[idx];
        if (jc == 0) continue;
        int i = idx / n_classes_y;
        int j = idx - i * n_classes_y;
        int fx = sh[n_joint_cells + i];
        if (fx == 0) continue;
        {ACC} prob_y = freqs_y[j];
        if (prob_y <= 0.0) continue;
        {ACC} prob_x = ({ACC})fx * inv_n;
        {ACC} jf = ({ACC})jc * inv_n;
        loc += jf * log(jf / (prob_x * prob_y));
    }
    for (int off = 16; off > 0; off >>= 1) loc += __shfl_down_sync(0xffffffffu, loc, off);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = loc;
    __syncthreads();
    if (tid == 0) {
        {ACC} total = 0.0;
        for (int w = 0; w < (nt >> 5); ++w) total += warp_sums[w];
        mi_out[p] = total;
    }
}
""")


@njit(parallel=True, cache=True)
def _col_min_max_pass(factors_data: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> None:
    """Fill ``lo`` / ``hi`` with the per-column minimum / maximum of ``factors_data``: one row-major sweep, row blocks reduced in parallel."""
    n, k = factors_data.shape
    n_blocks = min(64, max(1, n // 4096))
    blk_lo = np.empty((n_blocks, k), dtype=np.int64)
    blk_hi = np.empty((n_blocks, k), dtype=np.int64)
    step = (n + n_blocks - 1) // n_blocks
    for b in prange(n_blocks):
        r0 = b * step
        r1 = min(n, r0 + step)
        for j in range(k):
            blk_lo[b, j] = factors_data[r0, j]
            blk_hi[b, j] = factors_data[r0, j]
        for r in range(r0 + 1, r1):
            for j in range(k):
                v = factors_data[r, j]
                blk_lo[b, j] = min(blk_lo[b, j], v)
                blk_hi[b, j] = max(blk_hi[b, j], v)
    for j in range(k):
        lo[j] = blk_lo[:, j].min()
        hi[j] = blk_hi[:, j].max()


def column_code_bounds(factors_data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column ``(min, max)`` int64 vectors of a non-empty 2-D integer code matrix, from one parallel pass."""
    lo = np.empty(factors_data.shape[1], dtype=np.int64)
    hi = np.empty(factors_data.shape[1], dtype=np.int64)
    with parallel_kernel_entry():  # callers fan out over threads (the binned-agg redundancy pool)
        _col_min_max_pass(factors_data, lo, hi)
    return lo, hi


def _bounds_auto(factors_data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``column_code_bounds`` on the side the kernel-tuning cache picks (imported here: the entry module imports this one)."""
    from ._batch_pair_mi_cuda_shared_fused_ktc import column_code_bounds_auto

    return column_code_bounds_auto(factors_data)


def _raise_on_code_bounds(
    col_lo: "np.ndarray | None",
    col_hi: "np.ndarray | None",
    y_lo: int,
    y_hi: int,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    nbins: np.ndarray,
    n_classes_y: int,
    require_nonneg_all: bool,
) -> None:
    """Raise ``ValueError`` from per-column code bounds (``None`` when the matrix is empty) and the ``classes_y`` bounds (``y_lo > y_hi`` when it is empty).

    With ``require_nonneg_all`` every column, referenced or not, must also be non-negative (the contract of the kernels that read the whole matrix).
    """
    if y_lo <= y_hi and (y_hi >= n_classes_y or y_lo < 0):
        raise ValueError(f"classes_y values must be in [0, n_classes_y={n_classes_y}); got [min={y_lo}, max={y_hi}]")
    if col_lo is None or col_hi is None:
        return
    if require_nonneg_all and int(col_lo.min()) < 0:
        raise ValueError(f"factors_data must be non-negative; got min={int(col_lo.min())} (merge_vars output should be >= 0 by contract)")
    for col in np.unique(np.concatenate([np.asarray(pair_a), np.asarray(pair_b)])):
        c = int(col)
        lo, hi = int(col_lo[c]), int(col_hi[c])
        if lo < 0 or hi >= int(nbins[c]):
            raise ValueError(f"factors_data[:, {c}] holds codes in [{lo}, {hi}] outside [0, nbins={int(nbins[c])})")


def validate_pair_codes(
    factors_data: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    nbins: np.ndarray,
    classes_y: np.ndarray,
    n_classes_y: int,
    bounds: "tuple[np.ndarray, np.ndarray] | None" = None,
) -> None:
    """Raise ``ValueError`` unless every referenced column holds codes in ``[0, nbins[col])`` and ``classes_y`` lies in ``[0, n_classes_y)``.

    The kernel indexes a shared-memory histogram with the raw codes, so a stray code is an out-of-bounds shared write that poisons the CUDA context.
    ``bounds`` is an optional precomputed :func:`column_code_bounds` result, so a caller that already swept the matrix does not sweep it again.
    This is the host check, for data that never reaches a device whole; :func:`check_codes_on_device` is the device twin.
    """
    col_lo = col_hi = None
    if factors_data.shape[0]:
        col_lo, col_hi = bounds if bounds is not None else _bounds_auto(factors_data)
    y_lo, y_hi = (int(classes_y.min()), int(classes_y.max())) if classes_y.size else (1, 0)
    _raise_on_code_bounds(col_lo, col_hi, y_lo, y_hi, pair_a, pair_b, nbins, n_classes_y, False)


_COL_MIN_MAX_SRC = r"""
extern "C" __global__
void col_min_max(const int* __restrict__ x, long long n, int k, long long stride, int* lo, int* hi) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long r0 = t / k;
    if (r0 >= stride) return;
    int col = (int)(t - r0 * (long long)k);
    int mn = 2147483647, mx = -2147483647 - 1;
    for (long long r = r0; r < n; r += stride) {
        int v = x[r * k + col];
        mn = min(mn, v);
        mx = max(mx, v);
    }
    atomicMin(lo + col, mn);
    atomicMax(hi + col, mx);
}
"""
_COL_MIN_MAX_KERNEL: Any = None


def _device_code_bounds(d_data: Any, d_cy: Any) -> "tuple[np.ndarray, np.ndarray, int, int]":
    """``(col_lo, col_hi, y_lo, y_hi)`` of a resident C-contiguous int32 ``(n, k)`` matrix and class vector: one RawKernel sweep, one small readback."""
    global _COL_MIN_MAX_KERNEL
    if _COL_MIN_MAX_KERNEL is None:
        _COL_MIN_MAX_KERNEL = _cp.RawKernel(_COL_MIN_MAX_SRC, "col_min_max")
    n, k = int(d_data.shape[0]), int(d_data.shape[1])
    out = _cp.empty(2 * k + 2, dtype=_cp.int32)
    out[:k] = 2147483647
    out[k : 2 * k] = -2147483647 - 1
    if n and k:
        stride = min(n, max(64, 32768 // k))
        threads = block_size_for(_COL_MIN_MAX_KERNEL, work_items=stride * k)
        _COL_MIN_MAX_KERNEL(((stride * k + threads - 1) // threads,), (threads,), (d_data, np.int64(n), np.int32(k), np.int64(stride), out[:k], out[k : 2 * k]))
    if d_cy.size:
        out[2 * k] = d_cy.min()
        out[2 * k + 1] = d_cy.max()
    host = _cp.asnumpy(out).astype(np.int64)
    return host[:k], host[k : 2 * k], int(host[2 * k]), int(host[2 * k + 1])


def check_codes_on_device(
    d_data: Any,
    d_cy: Any,
    factors_data: np.ndarray,
    classes_y: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    nbins: np.ndarray,
    n_classes_y: int,
) -> None:
    """Raise the :func:`validate_pair_codes` ``ValueError`` (plus the whole-matrix non-negative one) from a device reduction over the resident operands.

    One kernel sweep and one small readback replace a host pass over the matrix. If the device reduction itself fails (OOM, fault) a WARNING is logged and the host check runs instead, so the screen is never skipped.
    """
    col_lo: "np.ndarray | None"
    col_hi: "np.ndarray | None"
    try:
        col_lo, col_hi, y_lo, y_hi = _device_code_bounds(d_data, d_cy)
        if not factors_data.size:
            col_lo = col_hi = None
        if not classes_y.size:
            y_lo, y_hi = 1, 0
    except Exception as e:
        log_throttle(logger, "pair_codes_device_check_failed", logging.WARNING, "device code-range check failed (%s: %s); running the host check", type(e).__name__, e)
        col_lo = col_hi = None
        if factors_data.size:
            col_lo, col_hi = column_code_bounds(factors_data)
        y_lo, y_hi = (int(classes_y.min()), int(classes_y.max())) if classes_y.size else (1, 0)
    _raise_on_code_bounds(col_lo, col_hi, y_lo, y_hi, pair_a, pair_b, nbins, n_classes_y, True)


def _opt_in_shared_mem_budget() -> int:
    """The device's extended (opt-in) per-block shared-memory budget in bytes, or the conservative
    49152-byte static default if the probe is unavailable (matches ``_hist_kernel_shared_fits_budget``'s
    own fallback)."""
    try:
        from pyutilz.performance.gpu_hw_launch import launch_device_id
        from pyutilz.system.gpu_dispatch import get_shared_mem_budget_per_block, gpu_capability_summary

        summary = gpu_capability_summary(launch_device_id())
        if summary is None:
            return 49152
        return int(get_shared_mem_budget_per_block(summary["cc_major"], summary["cc_minor"], allow_opt_in=True))
    except Exception as e:
        # fallback: a failed capability probe keeps the 49152-byte static default, so the fused kernel budget stays valid.
        logger.debug("_opt_in_shared_mem_budget: probe failed (%s); using the 49152B static default", e)
        return 49152


def shared_fused_kernel_fits_budget(max_joint: int, n_classes_y: int) -> int:
    """Bytes needed for :data:`_PAIR_MI_SHARED_FUSED_SRC`'s dynamic shared buffer, or 0 if it would
    exceed the device's per-block shared-memory budget INCLUDING the opt-in extension (caller falls
    back to the row-chunked kernel in that case - gating the fast path on its safe condition rather
    than risking a launch failure)."""
    needed = (max_joint * n_classes_y + max_joint) * 4  # int32
    budget = _opt_in_shared_mem_budget()
    return needed if needed <= budget - _DRIVER_SHARED_MEM_HEADROOM_BYTES else 0


def _get_shared_fused_kernel() -> Any:
    """Lazy-compile + cache the ``pair_mi_shared_fused`` RawKernel."""
    global _SHARED_FUSED_KERNEL
    if _SHARED_FUSED_KERNEL is None:
        _SHARED_FUSED_KERNEL = _cp.RawKernel(_PAIR_MI_SHARED_FUSED_SRC, "pair_mi_shared_fused")
    return _SHARED_FUSED_KERNEL


def batch_pair_mi_cuda_shared_fused(
    factors_data: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    nbins: np.ndarray,
    classes_y: np.ndarray,
    freqs_y: np.ndarray,
    threads_per_block: Optional[int] = None,
) -> np.ndarray:
    """Single full-pass CUDA pair-MI kernel: one launch, one block per pair, dynamic (opt-in-extended)
    shared-memory histogram, no row/pair chunking. Requires the FULL ``factors_data`` to fit VRAM (the
    same precondition :func:`batch_pair_mi_cuda` uses) - callers must check
    :func:`shared_fused_kernel_fits_budget` themselves before calling (this function does not re-probe
    VRAM fit; that's the caller's ``_gpu_upload_fits`` responsibility, matching the sibling backends'
    contract).

    Bit-identical to :func:`batch_pair_mi_cuda_row_chunked`/:func:`batch_pair_mi_njit_prange` (the ``@njit`` host kernel) (same
    ``sum jf*log(jf/(px*py))`` reduction over occupied cells, same iteration order i-then-j) up to ~1e-15
    ULP floating-point reduction-order difference vs those backends (this kernel's own reduction order is fixed, so repeated
    launches are bit-identical) - verified in ``tests/feature_selection/gpu/test_batch_pair_mi_shared_fused.py``.
    """
    if not _CUPY_AVAIL:
        raise RuntimeError("cupy is not available on this host")

    n_pairs = int(pair_a.shape[0])
    if n_pairs == 0:
        return np.empty(0, dtype=np.float64)  # Intentional float64: MI statistic output compared at full precision

    if threads_per_block is not None and (threads_per_block % 32 != 0 or not 32 <= threads_per_block <= 1024):
        raise ValueError(f"threads_per_block must be a multiple of 32 in [32, 1024]; got {threads_per_block}")

    n_samples = int(factors_data.shape[0])
    n_features = int(factors_data.shape[1])
    n_classes_y = int(freqs_y.shape[0])
    if n_samples == 0:
        # Mirrors batch_pair_mi_cupy's explicit
        # `if n_samples == 0: return zeros` guard - without it, `inv_n = 1.0 / float(n_samples)` below
        # raises ZeroDivisionError for an empty input.
        return np.zeros(n_pairs, dtype=np.float64)  # Intentional float64: MI statistic output compared at full precision

    nbins_i = np.ascontiguousarray(nbins, dtype=np.int32)
    joint_cards = nbins_i[np.ascontiguousarray(pair_a, dtype=np.int64)].astype(np.int64) * nbins_i[np.ascontiguousarray(pair_b, dtype=np.int64)].astype(
        np.int64
    )
    if np.any(joint_cards < 1):
        bad = int(np.argmin(joint_cards))
        raise ValueError(f"degenerate pair ({int(pair_a[bad])}, {int(pair_b[bad])}): joint cardinality {int(joint_cards[bad])} < 1")
    max_joint = int(joint_cards.max())

    validate_pair_codes(factors_data, pair_a, pair_b, nbins_i, classes_y, n_classes_y)

    shared_bytes = shared_fused_kernel_fits_budget(max_joint, n_classes_y)
    if shared_bytes == 0:
        raise RuntimeError(f"batch_pair_mi_cuda_shared_fused: max_joint={max_joint} n_classes_y={n_classes_y} exceeds the opt-in shared-memory budget")

    kernel = _get_shared_fused_kernel()
    if threads_per_block is None:
        # One block per pair holds the whole joint table in shared memory, so a block per SM is all the table leaves room for and the threads of that one block are what hides the latency of the
        # shared atomics: 100000 rows x 2000 pairs x 441 joint cells x 20 classes, 128 threads 83 ms, 256 57, 512 48, 1024 38 ms. The occupancy rule picks the widest block the table allows.
        threads_per_block = block_size_for(kernel, dyn_smem=shared_bytes, work_items=n_samples, max_width=1024)
    static_budget = 49152 - _DRIVER_SHARED_MEM_HEADROOM_BYTES

    # Column blocks: the kernel needs the columns of its pairs on the card as a column-major int32 block. The whole referenced set goes up at once when the VRAM cushion admits it; otherwise
    # the pairs are split into chunks that touch a bounded set of columns and only those columns are gathered and uploaded for a chunk (``pair_chunks_by_operand_block``).
    from ._fe_gpu_vram import fe_gpu_has_vram_cushion
    from ._pair_operand_blocks import operand_block_limit, pair_chunks_by_operand_block

    pa_all = np.ascontiguousarray(pair_a, dtype=np.int64)
    pb_all = np.ascontiguousarray(pair_b, dtype=np.int64)
    n_used = int(np.unique(np.concatenate([pa_all, pb_all])).shape[0])
    row_bytes = n_samples * (int(factors_data.dtype.itemsize) + 8)  # the host-narrowed upload, its int32 widening and the transposed column block
    args = (kernel, shared_bytes, static_budget, max_joint, threads_per_block, n_samples, n_features, nbins_i, classes_y, freqs_y)
    if fe_gpu_has_vram_cushion(n_used * row_bytes):
        return _launch_pairs(
            factors_data, pa_all, pb_all, *args
        )  # the narrowed matrix goes up whole and the device gathers: 3x cheaper than gathering on the host (66.8 against 198.8 ms, 100000 x 100)
    limit = operand_block_limit(n_used, row_bytes, 16)
    if not limit:
        raise RuntimeError("batch_pair_mi_cuda_shared_fused: not even two operand columns fit the VRAM cushion")
    out = np.empty(n_pairs, dtype=np.float64)  # Intentional float64: MI statistic output compared at full precision
    pair_blocks = pair_chunks_by_operand_block(pa_all, pb_all, limit)
    for chunk in pair_blocks:
        out[chunk] = _launch_pairs(
            factors_data, pa_all[chunk], pb_all[chunk], *args, gather_on_host=True
        )  # the card cannot take the whole matrix: only the chunk's columns cross the bus
    return out


def _launch_pairs(
    factors_data: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    kernel: Any,
    shared_bytes: int,
    static_budget: int,
    max_joint: int,
    threads_per_block: int,
    n_samples: int,
    n_features: int,
    nbins_i: np.ndarray,
    classes_y: np.ndarray,
    freqs_y: np.ndarray,
    gather_on_host: bool = False,
) -> np.ndarray:
    """Gather the columns the given pairs reference, upload them column-major with the pair indices remapped into the block, and run the kernel once: the ``(len(pair_a),)`` MI vector."""
    from .info_theory.shared import host_codes_for_upload as _host_codes_for_upload
    from .info_theory.shared import widen_on_device as _widen_on_device

    n_pairs = int(pair_a.shape[0])
    n_classes_y = int(freqs_y.shape[0])
    # The kernel reads a column of its pair at consecutive rows, so the referenced columns are gathered into a (columns, n) column-major block on the device (the row-major read put
    # neighbouring threads n_features elements apart; 100000 rows, 2000 pairs: 173 ms -> 45 ms end to end). The gather happens on the HOST, so only the referenced columns cross the bus.
    used, inverse = np.unique(np.concatenate([pair_a, pair_b]), return_inverse=True)
    if gather_on_host:
        d_rows = _widen_on_device(_cp, _host_codes_for_upload(take_columns(factors_data, used)))
        d_factors = _cp.ascontiguousarray(d_rows.T)
    else:
        d_rows = _widen_on_device(_cp, _host_codes_for_upload(factors_data))
        d_factors = _cp.ascontiguousarray(d_rows[:, _cp.asarray(used)].T)
    del d_rows
    d_pair_a = _cp.asarray(np.ascontiguousarray(inverse[:n_pairs], dtype=np.int64))
    d_pair_b = _cp.asarray(np.ascontiguousarray(inverse[n_pairs:], dtype=np.int64))
    d_nbins = _cp.asarray(np.ascontiguousarray(nbins_i[used]))
    d_classes_y = _cp.asarray(np.ascontiguousarray(classes_y, dtype=np.int32))
    d_freqs_y = _cp.asarray(
        np.ascontiguousarray(freqs_y, dtype=np.float64)  # Intentional float64: statistic / reference vector in double precision (compared exactly with its host twin)
    )  # Intentional float64: the CUDA kernel signature declares double, so this must stay float64
    d_mi_out = _cp.zeros(n_pairs, dtype=_cp.float64)  # Intentional float64: the CUDA kernel signature declares double, so this must stay float64

    inv_n = 1.0 / float(n_samples)
    # The property set + launch must be atomic together, or a
    # concurrent call with a different shared_bytes requirement could race and under-provision this launch
    # (same shared singleton-kernel-attribute pattern as _gpu_pairs.py's identical fix; see its module note).
    with _SHARED_MEM_SET_LOCK:
        if shared_bytes > static_budget:
            # Only touch the opt-in property when actually needed - CuPy raises if this is set below the
            # device's static default on some driver versions, so avoid the call on the common (small-shape)
            # path where the static budget already suffices.
            kernel.max_dynamic_shared_size_bytes = shared_bytes
        kernel(
            (n_pairs,),
            (threads_per_block,),
            (
                d_factors,
                d_pair_a,
                d_pair_b,
                d_nbins,
                d_classes_y,
                d_freqs_y,
                np.int64(n_samples),
                np.int32(n_features),
                np.int32(n_pairs),
                np.int32(max_joint),
                np.int32(n_classes_y),
                np.float64(inv_n),  # Intentional float64: kernel ABI declares double inv_n
                d_mi_out,
            ),
            shared_mem=shared_bytes,
        )
    return np.asarray(_cp.asnumpy(d_mi_out))


__all__ = ["batch_pair_mi_cuda_shared_fused", "shared_fused_kernel_fits_budget"]
