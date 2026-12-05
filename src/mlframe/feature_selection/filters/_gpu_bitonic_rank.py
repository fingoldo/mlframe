"""Device sort and average-tie rank for batches of rows, used by the rank-based twins (Spearman, leak score, two-sample KS).

A batch is a ``(rows, N)`` double matrix with ``N`` a power of two; row ``r`` holds ``lens[r]`` finite values and +inf padding. The sort is a bitonic
network over global memory: one launch per (k, j) stage, every launch fused over all rows and all compare-exchange pairs, so the sort never touches the
host. ``rank_rows`` then gives every valid value its 1-based average rank by binary search in the sorted row (the rank of a tie group is the mean of its
positions), which is the scipy ``rankdata(method="average")`` value. Block sizes come from ``threads_for``. A caller that cannot use the device gets
``None`` from its own entry point, not from here.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading

_SRC = r"""
// dtype-ok: the caller casts the rows to double before the launch (pad_rows and sort_rows allocate double): the sort and the rank positions are double so ties and order match the host values exactly
extern "C" __global__ void bitonic_stage(double* __restrict__ v, const long long N, const long long rows, const long long k, const long long j)
{
    const long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= rows * (N / 2)) return;
    const long long row = t / (N / 2);
    const long long r = t - row * (N / 2);
    const long long i = (r / j) * 2 * j + (r % j);
    const long long ixj = i + j;
    double* a = v + row * N;
    const double x = a[i], y = a[ixj];
    const bool ascending = ((i & k) == 0);
    if ((x > y) == ascending) {
        a[i] = y;
        a[ixj] = x;
    }
}

extern "C" __global__ void bitonic_stage_u64(unsigned long long* __restrict__ v, const long long N, const long long rows, const long long k, const long long j)
{
    const long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= rows * (N / 2)) return;
    const long long row = t / (N / 2);
    const long long r = t - row * (N / 2);
    const long long i = (r / j) * 2 * j + (r % j);
    const long long ixj = i + j;
    unsigned long long* a = v + row * N;
    const unsigned long long x = a[i], y = a[ixj];
    const bool ascending = ((i & k) == 0);
    if ((x > y) == ascending) {
        a[i] = y;
        a[ixj] = x;
    }
}

// dtype-ok: the caller casts the rows to double before the launch (pad_rows and sort_rows allocate double): the sort and the rank positions are double so ties and order match the host values exactly
extern "C" __global__ void rank_rows(const double* __restrict__ sv, const double* __restrict__ orig, const long long N, const long long rows,
        const int* __restrict__ lens, double* __restrict__ out)
{
    const long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= rows * N) return;
    const long long row = t / N;
    const long long i = t - row * N;
    const long long m = lens[row];
    if (i >= m) {
        out[t] = 0.0;
        return;
    }
    const double x = orig[t];
    const double* s = sv + row * N;
    long long lo = 0, hi = m;
    while (lo < hi) {
        const long long mid = (lo + hi) / 2;
        if (s[mid] < x) lo = mid + 1; else hi = mid;
    }
    const long long lower = lo;
    hi = m;
    while (lo < hi) {
        const long long mid = (lo + hi) / 2;
        if (s[mid] <= x) lo = mid + 1; else hi = mid;
    }
    out[t] = ((double)lower + (double)lo + 1.0) / 2.0;
}

// dtype-ok: the caller casts the rows to double before the launch (pad_rows and sort_rows allocate double): the sort and the rank positions are double so ties and order match the host values exactly
extern "C" __global__ void bitonic_tile(double* __restrict__ v, const long long N, const long long k, const int jmax)
{
    // one block per (row, tile): the j steps jmax .. 1 of stage k run on the tile in shared memory, in the same order and on the same pairs
    // as the global stages, so the result is the same network. The tile is blockDim.x * 2 elements, aligned on its own index range.
    extern __shared__ double tile[];
    const long long tw = 2 * (long long)blockDim.x;
    const long long base = (long long)blockIdx.x * tw;
    double* a = v + (long long)blockIdx.y * N;
    const int tid = threadIdx.x;
    tile[tid] = a[base + tid];
    tile[tid + blockDim.x] = a[base + tid + blockDim.x];
    __syncthreads();
    for (int j = jmax; j >= 1; j >>= 1) {
        const int r = tid;
        const int i = (r / j) * 2 * j + (r % j);
        const bool ascending = (((base + i) & k) == 0);
        const double x = tile[i], y = tile[i + j];
        if ((x > y) == ascending) {
            tile[i] = y;
            tile[i + j] = x;
        }
        __syncthreads();
    }
    a[base + tid] = tile[tid];
    a[base + tid + blockDim.x] = tile[tid + blockDim.x];
}

extern "C" __global__ void bitonic_tile_u64(unsigned long long* __restrict__ v, const long long N, const long long k, const int jmax)
{
    // the uint64 twin of bitonic_tile: the same network on the packed keys
    extern __shared__ unsigned long long tile64[];
    const long long tw = 2 * (long long)blockDim.x;
    const long long base = (long long)blockIdx.x * tw;
    unsigned long long* a = v + (long long)blockIdx.y * N;
    const int tid = threadIdx.x;
    tile64[tid] = a[base + tid];
    tile64[tid + blockDim.x] = a[base + tid + blockDim.x];
    __syncthreads();
    for (int j = jmax; j >= 1; j >>= 1) {
        const int i = (tid / j) * 2 * j + (tid % j);
        const bool ascending = (((base + i) & k) == 0);
        const unsigned long long x = tile64[i], y = tile64[i + j];
        if ((x > y) == ascending) {
            tile64[i] = y;
            tile64[i + j] = x;
        }
        __syncthreads();
    }
    a[base + tid] = tile64[tid];
    a[base + tid + blockDim.x] = tile64[tid + blockDim.x];
}

// dtype-ok: the caller casts the rows to double before the launch (pad_rows and sort_rows allocate double): the sort and the rank positions are double so ties and order match the host values exactly
extern "C" __global__ void bitonic_tile_pad(double* __restrict__ v, const long long N, const long long k, const int jmax)
{
    // bitonic_tile with one padding slot per 32 shared elements: element i sits at i + i / 32, so the pair (i, i + j) of a j that is a
    // multiple of 32 no longer lands on the same bank
    extern __shared__ double tilep[];
    const long long tw = 2 * (long long)blockDim.x;
    const long long base = (long long)blockIdx.x * tw;
    double* a = v + (long long)blockIdx.y * N;
    const int tid = threadIdx.x;
    const int t0 = tid, t1 = tid + blockDim.x;
    tilep[t0 + t0 / 32] = a[base + t0];
    tilep[t1 + t1 / 32] = a[base + t1];
    __syncthreads();
    for (int j = jmax; j >= 1; j >>= 1) {
        const int i = (tid / j) * 2 * j + (tid % j);
        const int ip = i + i / 32, jp = (i + j) + (i + j) / 32;
        const bool ascending = (((base + i) & k) == 0);
        const double x = tilep[ip], y = tilep[jp];
        if ((x > y) == ascending) {
            tilep[ip] = y;
            tilep[jp] = x;
        }
        __syncthreads();
    }
    a[base + t0] = tilep[t0 + t0 / 32];
    a[base + t1] = tilep[t1 + t1 / 32];
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _module(cp: Any) -> dict:
    """The stage and rank kernels, compiled once."""
    with _CACHE_LOCK:
        if not _MODULES:
            # Intentional float64: the device sort and the rank positions are double precision, so ties and ordering match the host values exactly
            mod = cp.RawModule(code=_SRC, options=("--std=c++14",))
            _MODULES["stage"] = mod.get_function("bitonic_stage")
            _MODULES["rank"] = mod.get_function("rank_rows")
            _MODULES["stage_u64"] = mod.get_function("bitonic_stage_u64")
            _MODULES["tile"] = mod.get_function("bitonic_tile")
            _MODULES["tile_pad"] = mod.get_function("bitonic_tile_pad")
            _MODULES["tile_u64"] = mod.get_function("bitonic_tile_u64")
        return dict(_MODULES)  # a copy: the cache itself is never handed out


def pad_rows(cp: Any, rows: "list[np.ndarray]") -> tuple:
    """``(matrix, lens, N)``: the rows as a device ``(R, N)`` double matrix with +inf padding, the device lengths and the power-of-two width ``N``."""
    # Intentional float64: values enter the device at double precision
    lens_h = np.asarray([len(r) for r in rows], dtype=np.int32)
    N = 2
    while N < int(lens_h.max()):
        N *= 2
    host = np.full((len(rows), N), np.inf, dtype=np.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
    for i, r in enumerate(rows):
        host[i, : len(r)] = np.asarray(r, dtype=np.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
    return cp.asarray(host), cp.asarray(lens_h), N


def sort_rows_global(cp: Any, M: Any, N: int) -> Any:
    """Sort every row of the device matrix ``M`` (shape ``(R, N)``) ascending, in place, with one launch per bitonic stage; returns ``M``. The reference of :func:`sort_rows`."""
    mods = _module(cp)
    rows = int(M.shape[0])
    total = rows * (N // 2)
    t = threads_for(mods["stage"], total)
    k = 2
    while k <= N:
        j = k // 2
        while j >= 1:
            mods["stage"](((total + t - 1) // t,), (t,), (M, cp.int64(N), cp.int64(rows), cp.int64(k), cp.int64(j)))
            j //= 2
        k *= 2
    return M


def sort_rows(cp: Any, M: Any, N: int) -> Any:
    """Sort every row of the device matrix ``M`` (shape ``(R, N)``) ascending, in place; returns ``M``. The tiled network, bit-identical to :func:`sort_rows_global`."""
    return sort_rows_tiled(cp, M, N)


def sort_rows_tiled(cp: Any, M: Any, N: int) -> Any:
    """Same network as :func:`sort_rows`: the global stages for the j steps of at least one tile, then one shared-memory launch per stage
    for the remaining j steps (about 24 launches for a 16384-wide row instead of 105). Sorts ``M`` in place and returns it."""
    mods = _module(cp)
    rows = int(M.shape[0])
    tile = min(N, 1024)
    half = tile // 2
    blocks = (N // tile, rows)
    k = 2
    while k <= N:
        j = k // 2
        while j >= tile:
            total = rows * (N // 2)
            t = threads_for(mods["stage"], total)
            mods["stage"](((total + t - 1) // t,), (t,), (M, cp.int64(N), cp.int64(rows), cp.int64(k), cp.int64(j)))
            j //= 2
        jmax = min(k // 2, half)
        mods["tile"](blocks, (half,), (M, cp.int64(N), cp.int64(k), jmax), shared_mem=8 * tile)
        k *= 2
    return M


def sort_u64_rows(cp: Any, M: Any, N: int) -> Any:
    """Sort every row of the device ``uint64`` matrix ``M`` ascending, in place; the tiled network, bit-identical to :func:`sort_u64_rows_global`.

    Use it for packed ``(rank, label)`` keys: the key order is the lexicographic order of the fields packed in it."""
    return sort_u64_rows_tiled(cp, M, N)


def sort_u64_rows_tiled(cp: Any, M: Any, N: int) -> Any:
    """The uint64 network with the j steps below one tile in shared memory (see :func:`sort_rows_tiled`); sorts ``M`` in place and returns it."""
    mods = _module(cp)
    rows = int(M.shape[0])
    tile = min(N, 1024)
    half = tile // 2
    blocks = (N // tile, rows)
    k = 2
    while k <= N:
        j = k // 2
        while j >= tile:
            total = rows * (N // 2)
            t = threads_for(mods["stage_u64"], total)
            mods["stage_u64"](((total + t - 1) // t,), (t,), (M, cp.int64(N), cp.int64(rows), cp.int64(k), cp.int64(j)))
            j //= 2
        jmax = min(k // 2, half)
        mods["tile_u64"](blocks, (half,), (M, cp.int64(N), cp.int64(k), jmax), shared_mem=8 * tile)
        k *= 2
    return M


def sort_u64_rows_global(cp: Any, M: Any, N: int) -> Any:
    """Sort every row of the device ``uint64`` matrix ``M`` (shape ``(R, N)``, ``N`` a power of two) ascending, in place, with the same bitonic stages; returns ``M``.

    Use it for packed ``(rank, label)`` keys: the key order is the lexicographic order of the fields packed in it."""
    mods = _module(cp)
    rows = int(M.shape[0])
    total = rows * (N // 2)
    t = threads_for(mods["stage_u64"], total)
    k = 2
    while k <= N:
        j = k // 2
        while j >= 1:
            mods["stage_u64"](((total + t - 1) // t,), (t,), (M, cp.int64(N), cp.int64(rows), cp.int64(k), cp.int64(j)))
            j //= 2
        k *= 2
    return M


def rank_rows(cp: Any, sorted_m: Any, orig: Any, lens: Any, N: int) -> Any:
    """1-based average ranks of the valid entries of ``orig`` against the sorted rows ``sorted_m`` (both ``(R, N)``); padding gets 0."""
    mods = _module(cp)
    rows = int(orig.shape[0])
    out = cp.empty((rows, N), dtype=cp.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
    total = rows * N
    t = threads_for(mods["rank"], total)
    mods["rank"](((total + t - 1) // t,), (t,), (sorted_m, orig, cp.int64(N), cp.int64(rows), lens, out))
    return out


__all__ = ["pad_rows", "sort_rows", "sort_rows_global", "sort_u64_rows", "sort_u64_rows_global", "rank_rows"]
