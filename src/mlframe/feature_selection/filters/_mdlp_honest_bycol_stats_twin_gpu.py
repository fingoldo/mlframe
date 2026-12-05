"""GPU twin of ``_mdlp_honest_bycol_stats._bycol_perm_label_stats``: per permutation, the number of target-code slots, the number of occupied codes on the evaluation rows, and the same-labels test.

Integer-only: every quantity is a count or an equality, so no floating-point type enters the device and the source has no ``{REAL}`` placeholder. Three kernels, one module.
``perm_top`` (one block per permutation) takes the maximum code on the evaluation rows with a block reduction. ``perm_occupied`` (one block per permutation) marks the codes present in a per-permutation presence buffer of the exact size ``top``, counts them, and compares the raw labels with the codes row by row. The wrapper fixes the presence offsets from the tops, which is the only host step, and combines the per-permutation mismatch flags into ``same_labels``, which also requires the evaluation rows to be every row in order.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
__device__ long long block_isum(long long v, long long* red)
{
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const long long r = red[0];
    __syncthreads();
    return r;
}

__device__ long long block_imax(long long v, long long* red)
{
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && red[tid + s] > red[tid]) red[tid] = red[tid + s];
        __syncthreads();
    }
    const long long r = red[0];
    __syncthreads();
    return r;
}

extern "C" __global__ void perm_top(const int* __restrict__ y_codes_perm, const long long* __restrict__ eval_rows, const int m, const int n,
        int* __restrict__ tops)
{
    extern __shared__ unsigned char smem[];
    long long* red = (long long*)smem;
    const int b = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    const int* yc = y_codes_perm + (long long)b * n;
    long long top = 0;
    for (int t = tid; t < m; t += bd) {
        const long long v = (long long)yc[eval_rows[t]] + 1;
        if (v > top) top = v;
    }
    top = block_imax(top, red);
    if (tid == 0) tops[b] = (int)top;
}

extern "C" __global__ void perm_occupied(const int* __restrict__ y_codes_perm, const int* __restrict__ y_raw_perm, const long long* __restrict__ eval_rows,
        const int m, const int n, const int* __restrict__ tops, const int* __restrict__ offsets, int* __restrict__ presence,
        int* __restrict__ occupied, int* __restrict__ mismatch)
{
    extern __shared__ unsigned char smem[];
    long long* red = (long long*)smem;
    const int b = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    const int top = tops[b];
    const int off = offsets[b];
    const int* yc = y_codes_perm + (long long)b * n;
    const int* yr = y_raw_perm + (long long)b * n;
    for (int c = tid; c < top; c += bd) presence[off + c] = 0;
    __syncthreads();
    for (int t = tid; t < m; t += bd) presence[off + yc[eval_rows[t]]] = 1;
    __syncthreads();
    long long occ = 0;
    for (int c = tid; c < top; c += bd) occ += presence[off + c] ? 1 : 0;
    occ = block_isum(occ, red);
    long long mis = 0;
    for (int i = tid; i < n; i += bd) mis += (yr[i] != yc[i]) ? 1 : 0;
    mis = block_isum(mis, red);
    if (tid == 0) {
        occupied[b] = (int)occ;
        mismatch[b] = mis > 0 ? 1 : 0;
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernels(cp: Any) -> dict:
    """The two kernels, compiled once (integer-only, so no type module)."""
    with _CACHE_LOCK:
        if "k" not in _MODULES:
            mod = cp.RawModule(code=_SRC, options=("--std=c++14",))
            _MODULES["k"] = {n: mod.get_function(n) for n in ("perm_top", "perm_occupied")}
        return _MODULES["k"]  # type: ignore[no-any-return]


def _block(threads: int) -> int:
    """The largest power of two not above ``threads``."""
    b = 1
    while b * 2 <= max(1, threads):
        b *= 2
    return b


def bycol_perm_label_stats_dev(n_perm_rows: int, y_codes_perm: np.ndarray, m: int, eval_rows: np.ndarray, n: int, y_raw_perm: np.ndarray) -> "tuple | None":
    """Device twin of ``_bycol_perm_label_stats``: ``(ky_eff_perm, ny_perm, same_labels)``, or ``None`` without a usable device.

    ``ky_eff_perm`` is double (the host's dtype), ``ny_perm`` is int64, ``same_labels`` is a bool.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    K = _kernels(cp)
    P = int(n_perm_rows)
    yc = cp.asarray(np.ascontiguousarray(y_codes_perm, dtype=np.int32))
    yr = cp.asarray(np.ascontiguousarray(y_raw_perm, dtype=np.int32))
    er = cp.asarray(np.ascontiguousarray(eval_rows, dtype=np.int64))
    tops = cp.zeros(max(P, 1), dtype=cp.int32)
    bd = _block(threads_for(K["perm_top"], max(int(m), 1)))
    K["perm_top"]((P,), (bd,), (yc, er, cp.int32(m), cp.int32(n), tops), shared_mem=8 * bd)
    tops_h = tops[:P].get().astype(np.int64)
    offsets_h = np.zeros(max(P, 1), dtype=np.int32)
    if P > 1:
        offsets_h[1:P] = np.cumsum(tops_h)[:-1]
    total = int(tops_h.sum())
    presence = cp.zeros(max(total, 1), dtype=cp.int32)
    occupied = cp.zeros(max(P, 1), dtype=cp.int32)
    mismatch = cp.zeros(max(P, 1), dtype=cp.int32)
    bd = _block(threads_for(K["perm_occupied"], max(int(n), 1)))
    K["perm_occupied"](
        (P,), (bd,), (yc, yr, er, cp.int32(m), cp.int32(n), cp.asarray(tops), cp.asarray(offsets_h), presence, occupied, mismatch), shared_mem=8 * bd
    )
    ky_eff = occupied[:P].get().astype(np.float64)  # Intentional float64: statistic input, as the host builds it
    ny = tops_h.astype(np.int64)
    all_rows = int(m) == int(n) and bool(np.array_equal(np.asarray(eval_rows)[: int(m)], np.arange(int(m))))
    same_labels = bool(all_rows and int(mismatch[:P].get().sum()) == 0)
    return ky_eff, ny, same_labels
