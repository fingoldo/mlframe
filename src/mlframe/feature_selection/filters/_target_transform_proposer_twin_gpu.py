"""GPU twin of ``_target_transform_search._proposer_scores_njit``: the plug-in MI between the equal-width codes of every column of ``X`` and each transform's codes, ``(T, p)``.

Two fused launches per block of columns. The count kernel has one block per (column, row chunk): each thread codes its rows against the column's edges
(``i * step + lo``, the count of edges at or below the value, as ``np.searchsorted(side="right")``), adds the pair of codes of every transform into a shared-memory table, and the block
flushes the table into the global ``(T, p, n_bins, n_bins)`` table with integer atomics. The reduce kernel has one thread per (transform, column) and reads the MI off its table with the
host's formula. A constant column scores 0. Type-generic source: ``{REAL}`` is the type of the column values, ``{ACC}`` the type of the probabilities and the sum.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void proposer_counts(const {REAL}* __restrict__ xt, const {REAL}* __restrict__ lo, const {REAL}* __restrict__ hi,
        const long long* __restrict__ zc, const long long n, const int p, const int T, const int nb, const int rows_per_block,
        unsigned long long* __restrict__ joint)
{
    extern __shared__ int cnt[];
    const int j = blockIdx.x;
    const int cells = nb * nb;
    for (int c = threadIdx.x; c < T * cells; c += blockDim.x) cnt[c] = 0;
    __syncthreads();
    const {ACC} l = ({ACC})lo[j];
    const {ACC} h = ({ACC})hi[j];
    if (h > l) {
        const {ACC} step = (h - l) / ({ACC})nb;
        const long long i0 = (long long)blockIdx.y * rows_per_block;
        long long i1 = i0 + rows_per_block;
        if (i1 > n) i1 = n;
        for (long long i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
            const {ACC} v = ({ACC})xt[(long long)j * n + i];
            int c = 0;
            while (c < nb - 1 && ((c + 1) * step + l) <= v) ++c;
            for (int t = 0; t < T; ++t) atomicAdd(&cnt[t * cells + c * nb + (int)zc[(long long)t * n + i]], 1);
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < T * cells; c += blockDim.x) {
        const int t = c / cells;
        if (cnt[c]) atomicAdd(&joint[((long long)t * p + j) * cells + (c - t * cells)], (unsigned long long)cnt[c]);
    }
}

// coalescing-ok: one thread owns one nb x nb table and reads it whole; the kernel takes 0.2 ms of 70 ms per call (nvprof, 100000 x 200, 4 transforms)
extern "C" __global__ void proposer_mi(const unsigned long long* __restrict__ joint, const long long n, const int p, const int T, const int nb,
        {ACC}* __restrict__ out)
{
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= T * p) return;
    const unsigned long long* J = joint + (long long)idx * nb * nb;
    {ACC} pa[32];
    {ACC} pb[32];
    for (int a = 0; a < nb; ++a) { pa[a] = 0; pb[a] = 0; }
    for (int a = 0; a < nb; ++a)
        for (int b = 0; b < nb; ++b) { const {ACC} c = ({ACC})J[a * nb + b]; pa[a] += c; pb[b] += c; }
    {ACC} mi = 0;
    for (int a = 0; a < nb; ++a)
        for (int b = 0; b < nb; ++b) {
            const {ACC} c = ({ACC})J[a * nb + b];
            if (c > 0) mi += (c / ({ACC})n) * log(c * ({ACC})n / (pa[a] * pb[b]));
        }
    out[idx] = mi;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()
_BLOCK_BYTES = 256 * 1024 * 1024
_ROWS_PER_BLOCK = 8192
_SHARED_LIMIT = 48 * 1024


def _kernels(cp: Any) -> tuple:
    """The count and reduce kernels, compiled once for double values and double accumulators."""
    with _CACHE_LOCK:
        if "k" not in _MODULES:
            # Intentional float64: the proposer scores columns by float64 edges, as the host does
            src = _SRC.replace("{REAL}", "double").replace("{ACC}", "double")
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES["k"] = (mod.get_function("proposer_counts"), mod.get_function("proposer_mi"))
        return _MODULES["k"]  # type: ignore[no-any-return]


def proposer_scores_dev(X: np.ndarray, zc: np.ndarray, kz: np.ndarray, n_bins: int) -> "np.ndarray | None":
    """Device form of ``_proposer_scores_njit``: the ``(T, p)`` MI table, or ``None`` without a usable device or for a table that does not fit shared memory or 32 bins."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    n, p = int(X.shape[0]), int(X.shape[1])
    T, nb = int(zc.shape[0]), int(n_bins)
    if T * nb * nb * 4 > _SHARED_LIMIT or nb > 32 or n == 0:
        return None
    count, reduce_ = _kernels(cp)
    zd = cp.asarray(np.ascontiguousarray(zc, dtype=np.int64))
    out = np.zeros((T, p), dtype=np.float64)  # Intentional float64: MI statistic
    width = max(1, _BLOCK_BYTES // (8 * n))
    for j0 in range(0, p, width):
        j1 = min(p, j0 + width)
        xt = cp.ascontiguousarray(cp.asarray(np.ascontiguousarray(X[:, j0:j1], dtype=np.float64)).T)  # Intentional float64: the values the host compares with float64 edges
        lo, hi = xt.min(axis=1), xt.max(axis=1)
        pb = j1 - j0
        joint = cp.zeros(T * pb * nb * nb, dtype=cp.uint64)
        chunks = (n + _ROWS_PER_BLOCK - 1) // _ROWS_PER_BLOCK
        threads = threads_for(count, _ROWS_PER_BLOCK)
        count((pb, chunks), (threads,), (xt, lo, hi, zd, np.int64(n), np.int32(pb), np.int32(T), np.int32(nb), np.int32(_ROWS_PER_BLOCK), joint), shared_mem=T * nb * nb * 4)
        res = cp.zeros(T * pb, dtype=cp.float64)  # Intentional float64: MI accumulator
        rt = threads_for(reduce_, T * pb)
        reduce_(((T * pb + rt - 1) // rt,), (rt,), (joint, np.int64(n), np.int32(pb), np.int32(T), np.int32(nb), res))
        out[:, j0:j1] = res.get().reshape(T, pb)
    return out


__all__ = ["proposer_scores_dev"]
