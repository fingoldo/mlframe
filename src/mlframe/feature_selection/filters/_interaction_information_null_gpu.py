"""GPU twin of the interaction-information permutation null (``_interaction_information._best_pair_ii`` over every shuffle of ``pooled_pair_ii_null_floor``).

The host runs one parallel njit pass per shuffle: the plug-in MI of every pool column against the shuffled target, then the joint MI of every pair, while
the GPU waits. Here every shuffle is scored in two launches:

- ``ii_col_mi``: one block per (column, shuffle) counts the ``k_x x k_y`` table in shared memory with integer atomics; thread 0 reduces the plug-in MI and
  the occupied X-bin count in double precision over the cells in row-major order, as ``_plug_in_mi_occupied`` does.
- ``ii_pair``: one block per (pair, shuffle) counts the ``(k_a * k_b) x k_y`` table of the ``a * k_b + b`` code the same way, applies the Miller-Madow
  correction to the three MIs as the host does and writes the pair's II.

The max over the pairs (floored at 0, as the host's ``top``) is one reduction. The largest pair table must fit in 48 KB of shared memory and the codes and
the shuffles must fit on the card, otherwise ``None`` is returned and the host kernel answers. Block size from ``threads_for``.

Versions (all kept; the dispatcher takes ``pe`` when every bin count is at most 128, else ``v1``). Win axis, measured on the pool of a 100000 x 500 fit (100000 rows,
15 columns, 61 pairs, 30 bins, 25 shuffles, binary target; GTX 1050 Ti at 1721 MHz, 72-76 C, interleaved, min of 7): host njit loop 139 ms.

- ``v1`` (int32 operands, thread-0 epilogue): 64 ms. The only version for codes of 128 bins or more.
- ``i8`` (byte operands, four rows per 4-byte load): 63 ms, bit-identical to ``v1``; the loads were not the limiter (load efficiency 99.6 percent).
- ``pe`` (``i8`` with the epilogue run by the whole block and the class shares passed in): 9.8 ms, the pair kernel 58 -> 4.0 ms. Execution-dependency stalls 89 -> 46 percent,
  warp execution efficiency 33 -> 99 percent, achieved occupancy 0.22 -> 0.53, 40 registers, no spill. Its sum order differs from the host's by rounding (9e-18 here).
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for

_SRC = r"""
__device__ __forceinline__ double mm_bias(const int k_x, const int k_y, const long long n)
{
    if (n <= 0 || k_x < 2 || k_y < 2) return 0.0;
    return (double)(k_x - 1) * (double)(k_y - 1) / (2.0 * (double)n);
}

// plug-in MI and occupied X bins of a k_x x k_y count table, in the host's summation order
__device__ void table_mi(const int* counts, const int k_x, const int k_y, const double inv_n, double* mi_out, int* occ_out)
{
    double py[64];
    for (int b = 0; b < k_y; ++b) py[b] = 0.0;
    int occ = 0;
    for (int a = 0; a < k_x; ++a) {
        double pxa = 0.0;
        for (int b = 0; b < k_y; ++b) { const double c = (double)counts[a * k_y + b]; pxa += c; py[b] += c; }
        if (pxa * inv_n > 0.0) ++occ;
    }
    for (int b = 0; b < k_y; ++b) py[b] *= inv_n;
    double mi = 0.0;
    for (int a = 0; a < k_x; ++a) {
        double pxa = 0.0;
        for (int b = 0; b < k_y; ++b) pxa += (double)counts[a * k_y + b];
        pxa *= inv_n;
        for (int b = 0; b < k_y; ++b) {
            const int c = counts[a * k_y + b];
            if (c == 0) continue;
            const double pj = (double)c * inv_n;
            const double denom = pxa * py[b];
            if (denom > 0.0) mi += pj * log(pj / denom);
        }
    }
    *mi_out = mi;
    *occ_out = occ;
}

extern "C" __global__ void ii_col_mi(const int* __restrict__ codes, const int* __restrict__ nb_col, const int* __restrict__ ys, const long long n,  // dtype-ok: mi_col is the double statistic buffer allocated by the launcher
        const int m, const int k_y, const double inv_n, double* __restrict__ mi_col, int* __restrict__ occ_col)
{
    extern __shared__ int counts[];
    const int c = blockIdx.x, s = blockIdx.y;
    const int k_x = nb_col[c];
    const int cells = k_x * k_y;
    for (int idx = threadIdx.x; idx < cells; idx += blockDim.x) counts[idx] = 0;
    __syncthreads();
    const int* xc = codes + (long long)c * n;
    const int* yc = ys + (long long)s * n;
    for (long long i = threadIdx.x; i < n; i += blockDim.x) atomicAdd(&counts[xc[i] * k_y + yc[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        double mi; int occ;
        table_mi(counts, k_x, k_y, inv_n, &mi, &occ);
        mi_col[(long long)s * m + c] = mi;
        occ_col[(long long)s * m + c] = occ;
    }
}

extern "C" __global__ void ii_pair(const int* __restrict__ codes, const int* __restrict__ nb_col, const int* __restrict__ ys, const long long n,  // dtype-ok: mi_col and ii are double statistic buffers allocated by the launcher
        const int m, const int n_pairs, const int* __restrict__ row_a, const int* __restrict__ row_b, const int k_y, const double inv_n, const int miller_madow,
        const double* __restrict__ mi_col, const int* __restrict__ occ_col, double* __restrict__ ii)
{
    extern __shared__ int counts[];
    const int p = blockIdx.x, s = blockIdx.y;
    const int a = row_a[p], b = row_b[p];
    const int nb_b = nb_col[b];
    const int k_x = nb_col[a] * nb_b;
    const int cells = k_x * k_y;
    for (int idx = threadIdx.x; idx < cells; idx += blockDim.x) counts[idx] = 0;
    __syncthreads();
    const int* ac = codes + (long long)a * n;
    const int* bc = codes + (long long)b * n;
    const int* yc = ys + (long long)s * n;
    for (long long i = threadIdx.x; i < n; i += blockDim.x) atomicAdd(&counts[(ac[i] * nb_b + bc[i]) * k_y + yc[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        double pair_mi; int k_j;
        table_mi(counts, k_x, k_y, inv_n, &pair_mi, &k_j);
        double mi_a = mi_col[(long long)s * m + a], mi_b = mi_col[(long long)s * m + b];
        if (miller_madow) {
            mi_a -= mm_bias(occ_col[(long long)s * m + a], k_y, n);
            mi_b -= mm_bias(occ_col[(long long)s * m + b], k_y, n);
            pair_mi -= mm_bias(k_j, k_y, n);
        }
        ii[(long long)s * n_pairs + p] = pair_mi - mi_a - mi_b;
    }
}

// v2 (``_i8``): codes and labels are bytes (every bin index and class below 128), each row padded to a multiple of 4 (``stride``), and a thread reads four rows
// of every operand with one 4-byte load (CUDA.md section 19, items 1 and 8); the counts are the same integers, so the statistics equal v1's. v1 stays for wider
// codes.
extern "C" __global__ void ii_col_mi_i8(const unsigned char* __restrict__ codes, const int* __restrict__ nb_col, const unsigned char* __restrict__ ys, const long long n,  // dtype-ok: mi_col is the double statistic buffer allocated by the launcher
        const long long stride, const int m, const int k_y, const double inv_n, double* __restrict__ mi_col, int* __restrict__ occ_col)
{
    extern __shared__ int counts[];
    const int c = blockIdx.x, s = blockIdx.y;
    const int k_x = nb_col[c];
    const int cells = k_x * k_y;
    for (int idx = threadIdx.x; idx < cells; idx += blockDim.x) counts[idx] = 0;
    __syncthreads();
    const unsigned char* xc = codes + (long long)c * stride;
    const unsigned char* yc = ys + (long long)s * stride;
    const unsigned int* x4 = reinterpret_cast<const unsigned int*>(xc);
    const unsigned int* y4 = reinterpret_cast<const unsigned int*>(yc);
    const long long n4 = n >> 2;
    for (long long q = threadIdx.x; q < n4; q += blockDim.x) {
        const unsigned int xw = x4[q], yw = y4[q];
#pragma unroll
        for (int j = 0; j < 4; ++j) atomicAdd(&counts[((xw >> (8 * j)) & 0xffu) * k_y + ((yw >> (8 * j)) & 0xffu)], 1);
    }
    for (long long i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x) atomicAdd(&counts[xc[i] * k_y + yc[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        double mi; int occ;
        table_mi(counts, k_x, k_y, inv_n, &mi, &occ);
        mi_col[(long long)s * m + c] = mi;
        occ_col[(long long)s * m + c] = occ;
    }
}

extern "C" __global__ void ii_pair_i8(const unsigned char* __restrict__ codes, const int* __restrict__ nb_col, const unsigned char* __restrict__ ys, const long long n,  // dtype-ok: mi_col and ii are double statistic buffers allocated by the launcher
        const long long stride, const int m, const int n_pairs, const int* __restrict__ row_a, const int* __restrict__ row_b, const int k_y, const double inv_n,
        const int miller_madow, const double* __restrict__ mi_col, const int* __restrict__ occ_col, double* __restrict__ ii)
{
    extern __shared__ int counts[];
    const int p = blockIdx.x, s = blockIdx.y;
    const int a = row_a[p], b = row_b[p];
    const int nb_b = nb_col[b];
    const int k_x = nb_col[a] * nb_b;
    const int cells = k_x * k_y;
    for (int idx = threadIdx.x; idx < cells; idx += blockDim.x) counts[idx] = 0;
    __syncthreads();
    const unsigned char* ac = codes + (long long)a * stride;
    const unsigned char* bc = codes + (long long)b * stride;
    const unsigned char* yc = ys + (long long)s * stride;
    const unsigned int* a4 = reinterpret_cast<const unsigned int*>(ac);
    const unsigned int* b4 = reinterpret_cast<const unsigned int*>(bc);
    const unsigned int* y4 = reinterpret_cast<const unsigned int*>(yc);
    const long long n4 = n >> 2;
    for (long long q = threadIdx.x; q < n4; q += blockDim.x) {
        const unsigned int aw = a4[q], bw = b4[q], yw = y4[q];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int code = (int)((aw >> (8 * j)) & 0xffu) * nb_b + (int)((bw >> (8 * j)) & 0xffu);
            atomicAdd(&counts[code * k_y + (int)((yw >> (8 * j)) & 0xffu)], 1);
        }
    }
    for (long long i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x) atomicAdd(&counts[(ac[i] * nb_b + bc[i]) * k_y + yc[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        double pair_mi; int k_j;
        table_mi(counts, k_x, k_y, inv_n, &pair_mi, &k_j);
        double mi_a = mi_col[(long long)s * m + a], mi_b = mi_col[(long long)s * m + b];
        if (miller_madow) {
            mi_a -= mm_bias(occ_col[(long long)s * m + a], k_y, n);
            mi_b -= mm_bias(occ_col[(long long)s * m + b], k_y, n);
            pair_mi -= mm_bias(k_j, k_y, n);
        }
        ii[(long long)s * n_pairs + p] = pair_mi - mi_a - mi_b;
    }
}

// v3 (``_pe``): the byte kernels of v2 with the epilogue run by the whole block. nvprof of v2 on the 100000-row pool of a 100000 x 500 fit (61 pairs, 30 bins,
// 25 shuffles): ii_pair_i8 58 ms of 61, 89 percent execution-dependency stalls, 33 percent warp execution efficiency, 22 percent achieved occupancy, load
// efficiency 99.6 percent: thread 0 walked up to 1800 cells with a double ``log`` while the block held its slot. Here each thread takes table rows (the class
// marginals are summed in the host's order) and the MI and occupied count are reduced with warp shuffles, so the sum order differs from the host's by rounding
// only.
__device__ __forceinline__ double warp_sum_d(double v)
{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ int warp_sum_i(int v)
{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
// every thread of the block calls it; thread 0 gets the result ``py`` holds the class shares: a shuffle keeps the class counts, so they are the same for every
// block (the host passes them, count * inv_n as the host table sum gives exactly)
__device__ void table_mi_block(const int* counts, const int k_x, const int k_y, const double inv_n, const double* py, double* wsum, int* wocc, double* mi_out, int* occ_out)
{
    double mi = 0.0;
    int occ = 0;
    for (int a = threadIdx.x; a < k_x; a += blockDim.x) {
        double pxa = 0.0;
        for (int b = 0; b < k_y; ++b) pxa += (double)counts[a * k_y + b];
        pxa *= inv_n;
        if (pxa > 0.0) ++occ;
        for (int b = 0; b < k_y; ++b) {
            const int c = counts[a * k_y + b];
            if (c == 0) continue;
            const double pj = (double)c * inv_n;
            const double denom = pxa * py[b];
            if (denom > 0.0) mi += pj * log(pj / denom);
        }
    }
    mi = warp_sum_d(mi);
    occ = warp_sum_i(occ);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n_warps = (blockDim.x + 31) >> 5;
    if (lane == 0) { wsum[warp] = mi; wocc[warp] = occ; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0; int o = 0;
        for (int w = 0; w < n_warps; ++w) { t += wsum[w]; o += wocc[w]; }
        *mi_out = t;
        *occ_out = o;
    }
}

extern "C" __global__ void ii_col_mi_pe(const unsigned char* __restrict__ codes, const int* __restrict__ nb_col, const unsigned char* __restrict__ ys, const long long n,  // dtype-ok: mi_col is the double statistic buffer allocated by the launcher
        const long long stride, const int m, const int k_y, const double inv_n, const double* __restrict__ py_in, double* __restrict__ mi_col, int* __restrict__ occ_col)
{
    extern __shared__ int counts[];
    __shared__ double py[64], wsum[32];
    __shared__ int wocc[32];
    for (int b = threadIdx.x; b < k_y; b += blockDim.x) py[b] = py_in[b];
    const int c = blockIdx.x, s = blockIdx.y;
    const int k_x = nb_col[c];
    const int cells = k_x * k_y;
    for (int idx = threadIdx.x; idx < cells; idx += blockDim.x) counts[idx] = 0;
    __syncthreads();
    const unsigned char* xc = codes + (long long)c * stride;
    const unsigned char* yc = ys + (long long)s * stride;
    const unsigned int* x4 = reinterpret_cast<const unsigned int*>(xc);
    const unsigned int* y4 = reinterpret_cast<const unsigned int*>(yc);
    const long long n4 = n >> 2;
    for (long long q = threadIdx.x; q < n4; q += blockDim.x) {
        const unsigned int xw = x4[q], yw = y4[q];
#pragma unroll
        for (int j = 0; j < 4; ++j) atomicAdd(&counts[((xw >> (8 * j)) & 0xffu) * k_y + ((yw >> (8 * j)) & 0xffu)], 1);
    }
    for (long long i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x) atomicAdd(&counts[xc[i] * k_y + yc[i]], 1);
    __syncthreads();
    double mi; int occ;
    table_mi_block(counts, k_x, k_y, inv_n, py, wsum, wocc, &mi, &occ);
    if (threadIdx.x == 0) {
        mi_col[(long long)s * m + c] = mi;
        occ_col[(long long)s * m + c] = occ;
    }
}

// the row-strided read is table_mi_block's walk of the block's own count table in shared memory (stride k_y words, at most a k_y-way bank conflict)
// coalescing-ok: shared count table walk; the codes and labels are read four consecutive rows per thread (load efficiency 99.7 percent, nvprof)
extern "C" __global__ void ii_pair_pe(const unsigned char* __restrict__ codes, const int* __restrict__ nb_col, const unsigned char* __restrict__ ys, const long long n,  // dtype-ok: mi_col and ii are double statistic buffers allocated by the launcher
        const long long stride, const int m, const int n_pairs, const int* __restrict__ row_a, const int* __restrict__ row_b, const int k_y, const double inv_n,
        const int miller_madow, const double* __restrict__ py_in, const double* __restrict__ mi_col, const int* __restrict__ occ_col, double* __restrict__ ii)
{
    extern __shared__ int counts[];
    __shared__ double py[64], wsum[32];
    __shared__ int wocc[32];
    for (int b = threadIdx.x; b < k_y; b += blockDim.x) py[b] = py_in[b];
    const int p = blockIdx.x, s = blockIdx.y;
    const int a = row_a[p], b = row_b[p];
    const int nb_b = nb_col[b];
    const int k_x = nb_col[a] * nb_b;
    const int cells = k_x * k_y;
    for (int idx = threadIdx.x; idx < cells; idx += blockDim.x) counts[idx] = 0;
    __syncthreads();
    const unsigned char* ac = codes + (long long)a * stride;
    const unsigned char* bc = codes + (long long)b * stride;
    const unsigned char* yc = ys + (long long)s * stride;
    const unsigned int* a4 = reinterpret_cast<const unsigned int*>(ac);
    const unsigned int* b4 = reinterpret_cast<const unsigned int*>(bc);
    const unsigned int* y4 = reinterpret_cast<const unsigned int*>(yc);
    const long long n4 = n >> 2;
    for (long long q = threadIdx.x; q < n4; q += blockDim.x) {
        const unsigned int aw = a4[q], bw = b4[q], yw = y4[q];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int code = (int)((aw >> (8 * j)) & 0xffu) * nb_b + (int)((bw >> (8 * j)) & 0xffu);
            atomicAdd(&counts[code * k_y + (int)((yw >> (8 * j)) & 0xffu)], 1);
        }
    }
    for (long long i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x) atomicAdd(&counts[(ac[i] * nb_b + bc[i]) * k_y + yc[i]], 1);
    __syncthreads();
    double pair_mi; int k_j;
    table_mi_block(counts, k_x, k_y, inv_n, py, wsum, wocc, &pair_mi, &k_j);
    if (threadIdx.x == 0) {
        double mi_a = mi_col[(long long)s * m + a], mi_b = mi_col[(long long)s * m + b];
        if (miller_madow) {
            mi_a -= mm_bias(occ_col[(long long)s * m + a], k_y, n);
            mi_b -= mm_bias(occ_col[(long long)s * m + b], k_y, n);
            pair_mi -= mm_bias(k_j, k_y, n);
        }
        ii[(long long)s * n_pairs + p] = pair_mi - mi_a - mi_b;
    }
}
"""


_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()
_SHARED_LIMIT = 48 * 1024
#: ``py`` of ``table_mi`` is a fixed register array: a target with more classes stays on the host.
_MAX_K_Y = 64


def _kernels(cp: Any, variant: str = "v1") -> tuple:
    """The column and pair kernels of ``variant`` (``"v1"``: int32 operands; ``"i8"``: byte operands read four rows at a time; ``"pe"``: ``"i8"`` with the block epilogue), compiled once each."""
    with _CACHE_LOCK:
        if variant not in _MODULES:
            if "module" not in _MODULES:
                _MODULES["module"] = cp.RawModule(code=_SRC, options=("--std=c++14",))  # every version in one module: one NVRTC build
            mod = _MODULES["module"]
            suffix = {"v1": "", "i8": "_i8", "pe": "_pe"}[variant]
            _MODULES[variant] = (mod.get_function(f"ii_col_mi{suffix}"), mod.get_function(f"ii_pair{suffix}"))
        return _MODULES[variant]


def _byte_rows(cp: Any, a: Any, stride: int) -> Any:
    """``a`` (``(k, n)`` non-negative integers below 256, host or device) as a ``(k, stride)`` uint8 device block, the pad columns zero."""
    k, n = int(a.shape[0]), int(a.shape[1])
    out = cp.zeros((k, stride), dtype=cp.uint8)
    if hasattr(a, "get"):
        out[:, :n] = a.astype(cp.uint8)
    else:
        out[:, :n] = cp.asarray(np.asarray(a).astype(np.uint8))  # one byte per value crosses the bus
    return out


def null_pair_ii_maxes_dev(ys: Any, codes: Any, nb_col: Any, row_a: Any, row_b: Any, k_y: int, miller_madow: bool, variant: "str | None" = None) -> Any:
    """Device twin of the per-shuffle maxima: ``ys`` is ``(rows, shuffles)`` (the transpose of a C-ordered ``(shuffles, rows)`` block), ``codes`` is ``(columns, rows)``.

    Returns the ``(shuffles,)`` double-precision device array of the largest MM-corrected II per shuffle (0 when none is positive), or ``None`` without a usable device,
    when a pair table exceeds shared memory, when the target has more than 64 classes or when the operands do not fit on the card. ``variant`` ``None`` takes the byte kernels
    with the block epilogue (``"pe"``) when every bin count is at most 128, else the int32 ones (``"v1"``); a benchmark or a test may force any of ``"v1"``, ``"i8"``, ``"pe"``.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    from ._device_budget import with_margin
    from ._device_sort_safe import device_room

    k_y = int(k_y)
    nb_host = np.asarray(nb_col.get() if hasattr(nb_col, "get") else nb_col, dtype=np.int64)
    ra_host = np.asarray(row_a.get() if hasattr(row_a, "get") else row_a, dtype=np.int64)
    rb_host = np.asarray(row_b.get() if hasattr(row_b, "get") else row_b, dtype=np.int64)
    n_pairs = int(ra_host.shape[0])
    if n_pairs == 0 or k_y < 1 or k_y > _MAX_K_Y:
        return None
    pair_cells = int((nb_host[ra_host] * nb_host[rb_host]).max()) * k_y
    col_cells = int(nb_host.max()) * k_y
    if max(pair_cells, col_cells) * 4 > _SHARED_LIMIT:
        return None
    m, n = int(codes.shape[0]), int(codes.shape[1])
    n_shuffles = int(ys.shape[1])
    if variant is None:
        variant = "pe" if int(nb_host.max()) <= 128 else "v1"
    byte = variant in ("i8", "pe")
    width = 1 if byte else 4
    stride = (n + 3) & ~3 if byte else n
    # the codes and shuffles at their kernel width plus the per-shuffle column and pair statistics
    need = width * (m + n_shuffles) * stride + 12 * n_shuffles * (m + n_pairs)
    if with_margin(need) > device_room(cp):
        return None
    if byte:
        codes_d = _byte_rows(cp, codes, stride)
        ys_d = _byte_rows(cp, ys.T, stride)  # (shuffles, rows): each shuffle's labels contiguous
    else:
        codes_d = cp.ascontiguousarray(cp.asarray(codes, dtype=cp.int32))
        ys_d = cp.ascontiguousarray(cp.asarray(ys, dtype=cp.int32).T)  # (shuffles, rows): each shuffle's labels contiguous
    nb_d = cp.asarray(nb_host.astype(np.int32))
    ra_d = cp.asarray(ra_host.astype(np.int32))
    rb_d = cp.asarray(rb_host.astype(np.int32))
    col_k, pair_k = _kernels(cp, variant)
    inv_n = 1.0 / n
    extra = (cp.int64(stride),) if byte else ()
    py_arg: tuple = ()
    if variant == "pe":
        y0 = ys[:, 0]
        cls = cp.bincount(y0.astype(cp.int32), minlength=k_y) if hasattr(y0, "get") else cp.asarray(np.bincount(np.asarray(y0, dtype=np.int64), minlength=k_y))
        py_arg = (cp.ascontiguousarray(cls[:k_y].astype(cp.float64) * inv_n),)  # Intentional float64: class shares, exactly the host's count * inv_n
    mi_col = cp.empty(n_shuffles * m, dtype=cp.float64)  # Intentional float64: plug-in MI per column, compared with the host at double precision
    occ_col = cp.empty(n_shuffles * m, dtype=cp.int32)
    ii = cp.empty((n_shuffles, n_pairs), dtype=cp.float64)  # Intentional float64: per-pair II, compared with the host at double precision
    warps = (lambda t: max(32, t // 32 * 32)) if variant == "pe" else (lambda t: t)  # the block epilogue reduces with full-warp shuffles
    t_col = warps(threads_for(col_k, n))
    col_k(
        (m, n_shuffles),
        (t_col,),
        (codes_d, nb_d, ys_d, cp.int64(n), *extra, cp.int32(m), cp.int32(k_y), cp.float64(inv_n), *py_arg, mi_col, occ_col),
        shared_mem=col_cells * 4,
    )  # Intentional float64: 1/n scale of the plug-in MI
    t_pair = warps(threads_for(pair_k, n))
    pair_k(
        (n_pairs, n_shuffles),
        (t_pair,),
        (
            codes_d,
            nb_d,
            ys_d,
            cp.int64(n),
            *extra,
            cp.int32(m),
            cp.int32(n_pairs),
            ra_d,
            rb_d,
            cp.int32(k_y),
            cp.float64(inv_n),
            cp.int32(1 if miller_madow else 0),
            *py_arg,
            mi_col,
            occ_col,
            ii,
        ),  # Intentional float64: 1/n scale of the plug-in MI
        shared_mem=pair_cells * 4,
    )
    return cp.maximum(ii.max(axis=1), 0.0)


__all__ = ["null_pair_ii_maxes_dev"]
