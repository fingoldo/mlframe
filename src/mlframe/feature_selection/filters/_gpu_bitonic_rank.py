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

_SRC = r"""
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
"""

_MODULES: dict = {}


def _module(cp: Any) -> dict:
    """The stage and rank kernels, compiled once."""
    if not _MODULES:
        # Intentional float64: the device sort and the rank positions are double precision, so ties and ordering match the host values exactly
        mod = cp.RawModule(code=_SRC, options=("--std=c++14",))
        _MODULES["stage"] = mod.get_function("bitonic_stage")
        _MODULES["rank"] = mod.get_function("rank_rows")
        _MODULES["stage_u64"] = mod.get_function("bitonic_stage_u64")
    return _MODULES


def pad_rows(cp: Any, rows: "list[np.ndarray]") -> tuple:
    """``(matrix, lens, N)``: the rows as a device ``(R, N)`` double matrix with +inf padding, the device lengths and the power-of-two width ``N``."""
    # Intentional float64: values enter the device at double precision
    lens_h = np.asarray([len(r) for r in rows], dtype=np.int32)
    N = 2
    while N < int(lens_h.max()):
        N *= 2
    host = np.full((len(rows), N), np.inf, dtype=np.float64)
    for i, r in enumerate(rows):
        host[i, : len(r)] = np.asarray(r, dtype=np.float64)
    return cp.asarray(host), cp.asarray(lens_h), N


def sort_rows(cp: Any, M: Any, N: int) -> Any:
    """Sort every row of the device matrix ``M`` (shape ``(R, N)``) ascending, in place, with one launch per bitonic stage; returns ``M``."""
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


def sort_u64_rows(cp: Any, M: Any, N: int) -> Any:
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
    out = cp.empty((rows, N), dtype=cp.float64)
    total = rows * N
    t = threads_for(mods["rank"], total)
    mods["rank"](((total + t - 1) // t,), (t,), (sorted_m, orig, cp.int64(N), cp.int64(rows), lens, out))
    return out


__all__ = ["pad_rows", "sort_rows", "sort_u64_rows", "rank_rows"]
