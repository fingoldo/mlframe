"""Fused column moments of a row-major ``(n, m)`` device block: the mean, the standard deviation (ddof 0), the min and the max of every column in ONE pass over the block.

Win axis: the basis router and the basis fits took these statistics in separate reductions (``col_minmax_tiled``, ``col_meanstd_tiled``, cupy ``mean(axis=0)`` / ``std`` / ``min`` / ``max``),
up to four reads of the same block. The tiled kernels launched one 32 x 8 block per 32 columns, so 64 columns of 100000 rows ran two blocks of threads that each walked 12500
rows (a flat 1.5 ms for any width), and compared and added in double per element, which the card runs at a thirtysecond of its float rate; cupy's axis-0 reductions read with
a column stride. Here a block is 32 columns x 8 row lanes (a warp reads 32 consecutive columns of one row) and the grid's y spreads the row chunks, so the launch fills the card
at any width, and one pass yields all four statistics.

Precision: each thread reads its rows in groups of ``G``; a group's sums ``s1 = sum(v - a)`` and ``s2 = sum((v - a)^2)`` run in the element type around the group's first value
``a`` (a member of the group, so ``(a - mean_g)^2 <= m2_g`` and a large common offset cancels exactly in ``v - a``). The thread re-expands them exactly in double around ``T``,
the mean of its first group, so its sums need no division per group (the card's double rate bounded the per-group Chan merge at about 55% of the memory bandwidth); ``T`` is
a mean of ``G`` of the thread's own values, so ``(T - mean)^2 <= m2 / G`` bounds the cancellation of ``m2 = S2 - S1^2 / cnt``. The 8 lanes and the row chunks are merged with
Chan's pairwise formula in double, in a fixed order, so the result does not depend on scheduling. The min and the max are order-free and equal any other min / max exactly. ``column_moments_host`` is the host twin (numpy, double).
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import numpy as np

from ._raw_module_cache import RawModuleCache

logger = logging.getLogger(__name__)

DEFAULT_ROWS_PER_CHUNK = 8192
DEFAULT_GROUP = 16
DEFAULT_MIN_BLOCKS = 4

_SRC = r"""
#define NSTAT 5
__device__ __forceinline__ void chan_merge(double& cnt, double& mean, double& m2, const double cb, const double mb, const double m2b) {
    if (cb <= 0.0) return;
    if (cnt <= 0.0) { cnt = cb; mean = mb; m2 = m2b; return; }
    const double nn = cnt + cb;
    const double r = cb / nn;
    const double delta = mb - mean;
    mean += delta * r;
    m2 += m2b + delta * delta * cnt * r;
    cnt = nn;
}

extern "C" __global__ void __launch_bounds__(256, {MINB}) col_moments_fused(const {REAL}* __restrict__ M, const long long n, const int m, const long long rows_per_chunk, double* __restrict__ part) {
    // part[(chunk * 5 + {0..4}) * m + col] = count, mean, m2, min, max of the chunk's rows of the column (stat-major per chunk: the finish pass reads it coalesced)
    __shared__ double sh[NSTAT][8][33];
    const int col = blockIdx.x * 32 + threadIdx.x;
    const int ly = threadIdx.y;
    const long long start = (long long)blockIdx.y * rows_per_chunk;
    long long stop = start + rows_per_chunk;
    if (stop > n) stop = n;
    // the thread's rows accumulate as double sums around T, the mean of its first group: S1 = sum(v - T), S2 = sum((v - T)^2), no division per group
    double cnt = 0.0, T = 0.0, S1 = 0.0, S2 = 0.0;
    {REAL} lo = {BIG}, hi = -{BIG};
    if (col < m) {
        const long long step = 8LL * (long long)m;
        const {REAL}* __restrict__ q = M + (start + ly) * (long long)m + col;
        for (long long i = start + ly; i < stop; i += 8LL * {G}) {
            // the rows i, i + 8, ... of this group that lie in the chunk: all G of them except in the chunk's last group
            const long long left = (stop - i + 7) >> 3;
            const int g = left < {G} ? (int)left : {G};
            const {REAL} a = q[0];
            {REAL} s1 = 0, s2 = 0;
            if (g == {G}) {
                #pragma unroll
                for (int k = 0; k < {G}; ++k) {
                    const {REAL} v = q[k * step];
                    const {REAL} d = v - a;
                    s1 += d; s2 += d * d;
                    lo = v < lo ? v : lo; hi = v > hi ? v : hi;
                }
            } else {
                for (int k = 0; k < g; ++k) {
                    const {REAL} v = q[k * step];
                    const {REAL} d = v - a;
                    s1 += d; s2 += d * d;
                    lo = v < lo ? v : lo; hi = v > hi ? v : hi;
                }
            }
            q += {G} * step;
            const double gd = (double)g, ds1 = (double)s1;
            if (cnt == 0.0) T = (double)a + ds1 / gd;
            // sum(v - T) = s1 + g e and sum((v - T)^2) = s2 + 2 e s1 + g e^2 with e = a - T, expanded exactly in double
            const double e = (double)a - T;
            S1 += ds1 + gd * e;
            S2 += (double)s2 + e * (2.0 * ds1 + gd * e);
            cnt += gd;
        }
    }
    double mean = 0.0, m2 = 0.0;
    if (cnt > 0.0) { const double dm = S1 / cnt; mean = T + dm; m2 = S2 - S1 * dm; }
    sh[0][ly][threadIdx.x] = cnt; sh[1][ly][threadIdx.x] = mean; sh[2][ly][threadIdx.x] = m2;
    sh[3][ly][threadIdx.x] = (double)lo; sh[4][ly][threadIdx.x] = (double)hi;
    __syncthreads();
    if (ly == 0 && col < m) {
        for (int l = 1; l < 8; ++l) {
            chan_merge(cnt, mean, m2, sh[0][l][threadIdx.x], sh[1][l][threadIdx.x], sh[2][l][threadIdx.x]);
            const double a = sh[3][l][threadIdx.x], b = sh[4][l][threadIdx.x];
            lo = a < (double)lo ? ({REAL})a : lo; hi = b > (double)hi ? ({REAL})b : hi;
        }
        double* __restrict__ o = part + (long long)blockIdx.y * NSTAT * m + col;
        o[0] = cnt; o[m] = mean; o[2LL * m] = m2; o[3LL * m] = (double)lo; o[4LL * m] = (double)hi;
    }
}

extern "C" __global__ void col_moments_finish(const double* __restrict__ part, const int chunks, const int m, double* __restrict__ mean_out, double* __restrict__ std_out,
                                              {REAL}* __restrict__ min_out, {REAL}* __restrict__ max_out) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= m) return;
    double cnt = 0.0, mean = 0.0, m2 = 0.0, lo = part[3LL * m + col], hi = part[4LL * m + col];
    for (int c = 0; c < chunks; ++c) {
        const double* o = part + (long long)c * NSTAT * m + col;
        chan_merge(cnt, mean, m2, o[0], o[m], o[2LL * m]);
        lo = o[3LL * m] < lo ? o[3LL * m] : lo; hi = o[4LL * m] > hi ? o[4LL * m] : hi;
    }
    mean_out[col] = mean;
    std_out[col] = cnt > 0.0 ? sqrt(fmax(m2, 0.0) / cnt) : 0.0;
    min_out[col] = ({REAL})lo; max_out[col] = ({REAL})hi;
}
"""

_BIG = {"float": "3.402823466e38f", "double": "1.7976931348623157e308"}
_MODULES: dict = {}
_MODULES_LOCK = threading.Lock()  # concurrent fits compile a module once: the get-or-create runs under it


def _module(cp: Any, real: str, group: int, min_blocks: int = 0) -> Any:
    """The compiled module of the element type ``real``, the group size ``group`` (a compile-time unroll) and ``min_blocks`` resident blocks of 256 threads per
    multiprocessor the compiler fits the registers to (``__launch_bounds__``; the default asks for 4, half the card's 2048 threads)."""
    min_blocks = int(min_blocks) if int(min_blocks) > 0 else DEFAULT_MIN_BLOCKS
    key = (real, int(group), min_blocks)
    with _MODULES_LOCK:
        mod = _MODULES.get(key)
        if mod is None:
            src = _SRC.replace("{REAL}", real).replace("{BIG}", _BIG[real]).replace("{G}", str(int(group))).replace("{MINB}", str(min_blocks))
            mod = _MODULES[key] = RawModuleCache(src)
    return mod.get(cp)


def kernel(cp: Any, real: Any) -> Any:
    """``col_moments_fused`` at the default group size for values of dtype ``real`` (the register-pressure registry compiles it per dtype)."""
    return _module(cp, "float" if np.dtype(real) == np.float32 else "double", DEFAULT_GROUP).get_function("col_moments_fused")


def _geometry(n: int, m: int) -> tuple:
    """``(rows_per_chunk, group)`` for an ``(n, m)`` block: ``MLFRAME_COL_MOMENTS_GEOMETRY=rows,group`` forces one, else the kernel-tuning cache, else the defaults."""
    env = os.environ.get("MLFRAME_COL_MOMENTS_GEOMETRY", "").strip()
    if env:
        rows, group = (int(v) for v in env.split(","))
        return rows, group
    try:
        from ._column_moments_fused_ktc import tuned_geometry

        got = tuned_geometry(n, m)
        if got is not None:
            return got
    except Exception as _silent_exc:  # the cache is advisory: an unreadable entry keeps the defaults
        logger.debug("_column_moments_fused_gpu: kernel-tuning lookup failed (%r); the default geometry is used", _silent_exc)
    return DEFAULT_ROWS_PER_CHUNK, DEFAULT_GROUP


def column_moments(cp: Any, M: Any, *, rows_per_chunk: "int | None" = None, group: "int | None" = None) -> tuple:
    """``(mean, std, min, max)`` of the columns of the finite C-contiguous ``(n, m)`` device block ``M``: mean and std (ddof 0) in double, min and max in ``M``'s dtype."""
    if M.ndim != 2 or not M.flags.c_contiguous:
        M = cp.ascontiguousarray(M.reshape(M.shape[0], -1))
    n, m = int(M.shape[0]), int(M.shape[1])
    real = "float" if M.dtype == cp.float32 else "double"
    # Intentional float64: dispatch on the input dtype, not a cast
    if real == "double" and M.dtype != cp.float64:
        M = M.astype(cp.float64)  # Intentional float64: a non-float block is summed as double
    if rows_per_chunk is None or group is None:
        rpc, grp = _geometry(n, m)
        rows_per_chunk = rpc if rows_per_chunk is None else rows_per_chunk
        group = grp if group is None else group
    rows_per_chunk = max(8, int(rows_per_chunk))
    chunks = max(1, (n + rows_per_chunk - 1) // rows_per_chunk)
    module = _module(cp, real, int(group))
    part = cp.empty((chunks, 5, m), dtype=cp.float64)  # Intentional float64: the per-chunk Chan statistics are double
    module.get_function("col_moments_fused")(((m + 31) // 32, chunks), (32, 8), (M, np.int64(n), np.int32(m), np.int64(rows_per_chunk), part))  # launch-ok: the 2-D block is the tile the kernel is written for
    mean = cp.empty(m, dtype=cp.float64)  # Intentional float64: the column mean is returned in double
    std = cp.empty(m, dtype=cp.float64)  # Intentional float64: the column std is returned in double
    mn = cp.empty(m, dtype=M.dtype)
    mx = cp.empty(m, dtype=M.dtype)
    module.get_function("col_moments_finish")(((m + 127) // 128,), (128,), (part, np.int32(chunks), np.int32(m), mean, std, mn, mx))  # launch-ok: one thread per column
    return mean, std, mn, mx


def column_moments_host(M: np.ndarray) -> tuple:
    """Host twin of :func:`column_moments`: ``(mean, std, min, max)`` of the columns of the finite ``(n, m)`` array, mean and std in double."""
    a = np.asarray(M)
    m = a.shape[1]
    mean = np.empty(m, dtype=np.float64)  # Intentional float64: the host twin is the double reference
    std = np.empty(m, dtype=np.float64)  # Intentional float64: the host twin is the double reference
    for j in range(0, m, 64):  # 64 columns at a time: a double copy of a whole wide block would double its size in host memory
        d = a[:, j : j + 64].astype(np.float64)  # Intentional float64: the host twin is the double reference
        mean[j : j + 64] = d.mean(axis=0)
        std[j : j + 64] = d.std(axis=0)
    return mean, std, a.min(axis=0), a.max(axis=0)


__all__ = ["DEFAULT_GROUP", "DEFAULT_ROWS_PER_CHUNK", "column_moments", "column_moments_host"]
