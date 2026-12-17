"""Dyadic-Haar leg code matrices for the wavelet leg selection, built in two kernel launches.

The per-leg cupy build (:func:`_wavelet_basis_fe_batched._select_wavelet_legs_batched_device`) made, for each of the ``2**(max_scale+1) - 1`` candidate legs, a nested ``where``,
two support counts, ``+1``, an ``astype`` and two row gathers: ~16 launches per leg, ~366 per call, dozens of calls per fit. A leg ``psi_{j,k}`` is ``+1`` on ``[k/2^j,
(k+1/2)/2^j)``, ``-1`` on ``[(k+1/2)/2^j, (k+1)/2^j)`` and ``0`` elsewhere, and ``z * 2^j`` is exact (a power of two), so the cell and the half are read off ``floor`` and the
fractional part with exactly the comparisons the ``where`` chain makes.

* ``leg_supports``: per leg, how many rows are ``+1`` and how many ``-1`` (the eligibility counts).
* ``leg_codes``: for the eligible legs only, ``leg + 1`` written straight into the train and validation code matrices (the ``i % 3 == 0`` rows are validation), already in the
  row order and ``(rows, legs)`` layout the batched MI consumes.

Streaming: the builder produces every leg in one pass, so the caller (``_wavelet_basis_fe_batched._select_wavelet_legs_batched_device``) uses it only when all legs fit one column block
of ``_DEVICE_LEG_BLOCK_BYTES``; a larger leg set is built and scored per column block by the per-leg loop. Inside the builder the support histogram lives in shared memory (2 counters per
leg, which bounds ``max_scale`` at 10) and the code matrices are cushion-checked before they are allocated.
"""

from __future__ import annotations

from pyutilz.performance.gpu_hw_launch import block_size_for

from typing import Any, Optional

import numpy as np

from mlframe.feature_selection.filters._raw_module_cache import RawModuleCache

_SRC = r"""
// Leg value of row value z for level j, cell k: +1 left half, -1 right half, 0 outside the cell (also for z outside [0, 1) and NaN).
__device__ __forceinline__ int leg_value(const {ACC} z, const int j, const int k) {
    if (!(z >= 0.0 && z < 1.0)) return 0;
    const {ACC} t = z * ({ACC})(1LL << j);
    const {ACC} c = floor(t);
    if ((int)c != k) return 0;
    return (t - c < 0.5) ? 1 : -1;
}
extern "C" __global__ void leg_supports(const {REAL}* __restrict__ z, const long long n, const int max_scale, int* __restrict__ counts) {
    // Block-private histogram in shared memory (2 counters per leg; the caller bounds max_scale so it fits), one global atomic per counter per block at the end: the level-0 counters
    // took one global atomic per row from every thread before.
    extern __shared__ int sh_counts[];
    const int n_counters = 2 * ((1 << (max_scale + 1)) - 1);
    for (int c = threadIdx.x; c < n_counters; c += blockDim.x) sh_counts[c] = 0;
    __syncthreads();
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const {ACC} zi = z[i];
        if (!(zi >= 0.0 && zi < 1.0)) continue;
        for (int j = 0; j <= max_scale; ++j) {
            const {ACC} t = zi * ({ACC})(1LL << j);
            const {ACC} c = floor(t);
            const int leg = (1 << j) - 1 + (int)c;  // flat leg id: levels laid out one after the other
            const int sign_slot = (t - c < 0.5) ? 0 : 1;
            atomicAdd(&sh_counts[2 * leg + sign_slot], 1);
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < n_counters; c += blockDim.x) if (sh_counts[c]) atomicAdd(&counts[c], sh_counts[c]);
}
// leg_supports of several axes of one length in one launch: grid row y counts axis zs[y] into its own counters (counts + y * n_counters). The levels come from integer bits: with
// m = floor(z * 2^(max_scale+1)) (exact: a power-of-two scale and a floor), level j's cell is m >> (max_scale+1-j) and its sign slot (the fraction at or above one half) is bit
// max_scale-j of m, the same cells and slots as the {ACC} floor of every level in leg_supports, with one {ACC} multiply a row instead of one a level.
extern "C" __global__ void leg_supports_many(const unsigned long long* __restrict__ zs, const long long n, const int max_scale, int* __restrict__ counts) {
    extern __shared__ int sh_counts[];
    const int n_counters = 2 * ((1 << (max_scale + 1)) - 1);
    const {REAL}* __restrict__ z = (const {REAL}*)zs[blockIdx.y];
    const {ACC} scale = ({ACC})(1LL << (max_scale + 1));
    for (int c = threadIdx.x; c < n_counters; c += blockDim.x) sh_counts[c] = 0;
    __syncthreads();
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const {ACC} zi = z[i];
        if (!(zi >= 0.0 && zi < 1.0)) continue;
        const long long m = (long long)floor(zi * scale);
        for (int j = 0; j <= max_scale; ++j) {
            const int leg = (1 << j) - 1 + (int)(m >> (max_scale + 1 - j));
            const int sign_slot = (int)((m >> (max_scale - j)) & 1LL);
            atomicAdd(&sh_counts[2 * leg + sign_slot], 1);
        }
    }
    __syncthreads();
    int* out = counts + (long long)blockIdx.y * n_counters;
    for (int c = threadIdx.x; c < n_counters; c += blockDim.x) if (sh_counts[c]) atomicAdd(&out[c], sh_counts[c]);
}
extern "C" __global__ void leg_codes(const {REAL}* __restrict__ z, const long long n, const int* __restrict__ eligible_j, const int* __restrict__ eligible_k, const int n_legs,
                                     long long* __restrict__ tr, long long* __restrict__ va) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const {ACC} zi = z[i];
        const bool is_val = (i % 3) == 0;
        // position of the row within its split: validation rows are 0, 3, 6, ...; training rows are the rest, in order
        const long long pos = is_val ? i / 3 : i - (i / 3 + 1);
        long long* out = (is_val ? va : tr) + pos * n_legs;
        for (int e = 0; e < n_legs; ++e) out[e] = (long long)(leg_value(zi, eligible_j[e], eligible_k[e]) + 1);
    }
}
// leg_codes with one thread a (row, leg) cell, so a warp stores consecutive words of a row (a thread a row stored n_legs words n_legs apart from its neighbour's), and the cell and
// half from the integer bits of m = floor(z * 2^(max_scale+1)) as in leg_supports_many: the leg's cell is m >> (max_scale+1-j), its right half bit max_scale-j of m. The codes of
// leg_codes, cell for cell.
extern "C" __global__ void leg_codes_bits(const {REAL}* __restrict__ z, const long long n, const int max_scale, const int* __restrict__ eligible_j, const int* __restrict__ eligible_k,
                                          const int n_legs, long long* __restrict__ tr, long long* __restrict__ va) {
    const long long total = n * (long long)n_legs;
    const {ACC} scale = ({ACC})(1LL << (max_scale + 1));
    for (long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; t < total; t += (long long)gridDim.x * blockDim.x) {
        const long long i = t / n_legs;
        const int e = (int)(t - i * n_legs);
        const {ACC} zi = z[i];
        long long code = 1;  // leg value 0: outside the cell, or z outside [0, 1) or NaN
        if (zi >= 0.0 && zi < 1.0) {
            const long long m = (long long)floor(zi * scale);
            const int j = eligible_j[e];
            if ((m >> (max_scale + 1 - j)) == (long long)eligible_k[e]) code = ((m >> (max_scale - j)) & 1LL) ? 0 : 2;
        }
        const bool is_val = (i % 3) == 0;
        const long long pos = is_val ? i / 3 : i - (i / 3 + 1);
        (is_val ? va : tr)[pos * n_legs + e] = code;
    }
}
"""


_SRC_ACC = _SRC.replace("{ACC}", "double")  # Intentional float64: the leg cell boundaries are compared in double for every row type, matching the host reference
_MODULE_DOUBLE = RawModuleCache(_SRC_ACC.replace("{REAL}", "double"))  # Intentional float64: every caller hands the kernels a float64 axis, so only the double module exists


def launch_leg_supports(cp: Any, z: Any, max_scale: int) -> Any:
    """Launch the support-count kernel on the ``[0, 1]`` axis ``z``: the device vector of ``2 * (2^(max_scale+1) - 1)`` counts (rows below zero and above zero of every leg), not read."""
    n = int(z.shape[0])
    n_legs_all = (1 << (int(max_scale) + 1)) - 1
    mod = _MODULE_DOUBLE.get(cp)
    counts = cp.zeros(2 * n_legs_all, dtype=cp.int32)
    supports = mod.get_function("leg_supports")
    support_threads = block_size_for(supports, dyn_smem=2 * n_legs_all * 4, work_items=n)
    blocks = max(1, min(4096, (n + support_threads - 1) // support_threads))
    supports((blocks,), (support_threads,), (z, cp.int64(n), cp.int32(max_scale), counts), shared_mem=2 * n_legs_all * 4)
    return counts


def leg_support_counts_many(cp: Any, z_list: list, max_scale: int) -> "list | None":
    """The support counts of several columns with ONE read: ``[(n_legs, 2) host array, ...]`` in the order of ``z_list`` (double precision device axes of one length), or ``None`` when the fused path does not
    apply (``max_scale`` outside 0..10).

    Axes of one length are counted by one ``leg_supports_many`` launch into one zeroed buffer. GTX 1050 Ti (66 C, 1746 MHz), 6 axes of 100000 rows, max_scale 6: 201 us on the
    card against 6 x 128 us of ``leg_supports`` (the integer level bits drop the double floor a level: IPC 2.08 against 0.52, occupancy 0.95, 28 registers); the call 397 us against
    1040 us. A copy of the counters per warp (2, 4, 8 copies) ran 196 / 204 / 223 us against 190 us for one block copy, so the kernel keeps one."""
    if max_scale < 0 or max_scale > 10 or not z_list:
        return None
    n_legs_all = (1 << (int(max_scale) + 1)) - 1
    width = 2 * n_legs_all
    zs = [cp.ascontiguousarray(z, dtype=cp.float64) for z in z_list]  # Intentional float64: the device comparison runs at double
    n = int(zs[0].shape[0])
    if any(int(z.shape[0]) != n for z in zs) or len(zs) > 65535:
        flat = cp.asnumpy(cp.concatenate([launch_leg_supports(cp, z, int(max_scale)) for z in zs]))  # axes of different lengths: one launch each
    else:
        counts = cp.zeros(len(zs) * width, dtype=cp.int32)  # one memset and one launch for every axis (a memset and a launch per axis and a join before)
        many = _MODULE_DOUBLE.get(cp).get_function("leg_supports_many")
        threads = block_size_for(many, dyn_smem=width * 4, work_items=n)
        blocks = max(1, min(4096, (n + threads - 1) // threads, -(-4096 // len(zs))))
        ptrs = cp.asarray(np.array([z.data.ptr for z in zs], dtype=np.uint64))
        many((blocks, len(zs)), (threads,), (ptrs, cp.int64(n), cp.int32(max_scale), counts), shared_mem=width * 4)  # launch-ok: row blocks on x, one grid row per axis
        flat = cp.asnumpy(counts)
        del ptrs, zs
    return [flat[k * width : (k + 1) * width].reshape(n_legs_all, 2) for k in range(len(z_list))]


def _leg_codes_bits_on() -> bool:
    """Whether the leg codes come from ``leg_codes_bits`` (a thread a cell, integer level bits; default) or the kept ``leg_codes`` (a thread a row; ``MLFRAME_LEG_CODES_BITS=0``).

    GTX 1050 Ti, 100000 rows, 127 legs: span 2983 us against 7005 us; occupancy 0.96 against 0.73, load / store efficiency 76% / 91% against 15% / 25% (the row-threaded
    stores stride a column a lane).
    """
    import os

    return os.environ.get("MLFRAME_LEG_CODES_BITS", "1").strip().lower() not in ("0", "false", "off", "no")


def leg_code_matrices(cp: Any, z_g: Any, max_scale: int, min_half_rows: int, counts_host: Any = None) -> Optional[tuple]:
    """``(metas, tr_mat, va_mat)`` for the legs with at least ``min_half_rows`` rows on each sign, or ``None`` when the fused path does not apply.

    ``metas`` is the list of ``(j, k)`` in the order the per-leg loop produced (level by level, cell by cell); ``tr_mat`` / ``va_mat`` are resident C-contiguous int64 ``(rows, legs)``
    code matrices (``leg + 1``) of the training rows and of the ``i % 3 == 0`` validation rows. ``([], None, None)`` when no leg is eligible."""
    import numpy as np

    if max_scale < 0 or max_scale > 10:  # the shared histogram holds 2 * (2^(max_scale+1) - 1) counters: 16 KB at 10
        return None
    n = int(z_g.shape[0])
    z = cp.ascontiguousarray(z_g, dtype=cp.float64)  # Intentional float64: the device comparison runs at double, selected through this dtype
    n_legs_all = (1 << (int(max_scale) + 1)) - 1
    mod = _MODULE_DOUBLE.get(cp)  # ``z`` was cast to double above: the kernels read and compare it in double precision
    if counts_host is not None:
        host = np.asarray(counts_host).reshape(n_legs_all, 2)  # read by the caller together with the other columns of its group
    else:
        counts = launch_leg_supports(cp, z, int(max_scale))
        host = cp.asnumpy(counts).reshape(n_legs_all, 2)
    elig = np.flatnonzero((host[:, 0] >= min_half_rows) & (host[:, 1] >= min_half_rows))
    if elig.size == 0:
        return [], None, None
    levels = np.floor(np.log2(elig + 1)).astype(np.int64)
    cells = elig - ((1 << levels) - 1)
    n_va = (n + 2) // 3
    n_tr = n - n_va
    # Cushion-check BEFORE the tr/va code matrices: without it, a device pool already pinned at its limit fails this call's allocation on EVERY call with the SAME
    # OutOfMemoryError (the GPU11-13/14 pattern). The caller's own try/except (_wavelet_basis_fe_batched.py) returns None (host fallback) on ANY exception here, so
    # declining early is a pure latency win, not a new failure mode.
    from ._fe_gpu_vram import fe_gpu_has_vram_cushion

    if not fe_gpu_has_vram_cushion((n_tr + n_va) * int(elig.size) * 8):
        return None
    tr = cp.empty((n_tr, int(elig.size)), dtype=cp.int64)
    va = cp.empty((n_va, int(elig.size)), dtype=cp.int64)
    ej = cp.asarray(levels.astype(np.int32))
    ek = cp.asarray(cells.astype(np.int32))
    if _leg_codes_bits_on():
        bits_kernel = mod.get_function("leg_codes_bits")
        cells_total = n * int(elig.size)
        bits_threads = block_size_for(bits_kernel, work_items=cells_total)
        bits_kernel(
            (max(1, min(4096, (cells_total + bits_threads - 1) // bits_threads)),), (bits_threads,), (z, cp.int64(n), cp.int32(max_scale), ej, ek, cp.int32(elig.size), tr, va)
        )
    else:
        codes_kernel = mod.get_function("leg_codes")
        code_threads = block_size_for(codes_kernel, work_items=n)
        codes_kernel((max(1, min(4096, (n + code_threads - 1) // code_threads)),), (code_threads,), (z, cp.int64(n), ej, ek, cp.int32(elig.size), tr, va))
    return [(int(j), int(k)) for j, k in zip(levels, cells)], tr, va
