"""Joint entropy of ``(x, y, stratum)`` for shuffled columns when the ``(x, y)`` table of a stratum is too wide for a private histogram (``_cmi_null_strata_gpu`` stops at 64 cells).

A continuous target binned to 20 classes against a 20-level candidate is a 400-cell table, while the strata of a gate support are short (about 9 rows at 100000 rows and 11717 strata). The dense route zeroes and
scans ``Kx * Kyz`` cells per permutation (21 ms per null of 25 permutations at 100000 rows: 9.5 ms entropy scan, 7.1 ms counting, 5.2 ms zeroing, nvprof) although a stratum holds a few occupied cells. Two kernels:

* short strata (at most ``SHORT_ROWS`` rows): one thread per stratum sorts the ``x * Ky + y`` keys of its rows in registers / local memory and reads the occupied cells off the runs;
* long strata (the few above that): one block per stratum counts into a shared ``(x, y)`` histogram and scans it.

Counts are integers and the entropy is summed in double precision from a table, so the value equals the dense route up to the order of the summation.
"""
from __future__ import annotations

import threading
from typing import Any

import numpy as np

from ._cmi_null_strata_gpu import partials_sum
from ._kernel_types import render

#: Rows of a stratum up to which a thread sorts it itself; the key array of a thread is this long.
SHORT_ROWS = 32
#: Largest ``Kx * Ky`` table of a long stratum: the shared histogram of one block (4 bytes a cell).
MAX_CELLS_WIDE = 12288
_THREADS = 128

_SRC_SHORT = r"""
#define SHORT_ROWS 32
// coalescing-ok: one thread per stratum reads its own short run (the lanes' runs are one stratum apart), the same access pattern as the direct kernel of _cmi_null_strata_gpu
extern "C" __global__
void strata_xy_entropy_sorted(const unsigned char* __restrict__ xs, const unsigned char* __restrict__ ys, const int* __restrict__ starts,
                              const int S, const int n, const int Ky, const {ACC}* __restrict__ ent,
                              {ACC}* __restrict__ h_out, int* __restrict__ k_out) {
    __shared__ {ACC} red_h[128];
    __shared__ int red_k[128];
    const int tid = threadIdx.x;
    const int p = blockIdx.y;
    const int s = blockIdx.x * blockDim.x + tid;
    {ACC} h = 0;
    int k = 0;
    if (s < S) {
        const int lo = starts[s], hi = starts[s + 1];
        const int len = hi - lo;
        if (len <= SHORT_ROWS) {
            const unsigned char* xp = xs + (long long)p * n;
            unsigned short key[SHORT_ROWS];
            for (int i = 0; i < len; ++i) {
                const unsigned short v = (unsigned short)((int)xp[lo + i] * Ky + (int)ys[lo + i]);
                int j = i;
                while (j > 0 && key[j - 1] > v) { key[j] = key[j - 1]; --j; }
                key[j] = v;
            }
            int run = 0;
            for (int i = 0; i < len; ++i) {
                ++run;
                if (i + 1 == len || key[i + 1] != key[i]) { h += ent[run]; ++k; run = 0; }
            }
        }
    }
    red_h[tid] = h;
    red_k[tid] = k;
    __syncthreads();
    for (int t = blockDim.x >> 1; t > 0; t >>= 1) {
        if (tid < t) { red_h[tid] += red_h[tid + t]; red_k[tid] += red_k[tid + t]; }
        __syncthreads();
    }
    if (tid == 0) { h_out[(long long)p * gridDim.x + blockIdx.x] = red_h[0]; k_out[(long long)p * gridDim.x + blockIdx.x] = red_k[0]; }
}
"""
_SRC_LONG = r"""
extern "C" __global__
void strata_xy_entropy_long(const unsigned char* __restrict__ xs, const unsigned char* __restrict__ ys, const int* __restrict__ starts, const int* __restrict__ which,
                            const int n, const int Ky, const int cells, const {ACC}* __restrict__ ent,
                            {ACC}* __restrict__ h_out, int* __restrict__ k_out) {
    extern __shared__ int hist[];
    __shared__ {ACC} red_h[128];
    __shared__ int red_k[128];
    const int tid = threadIdx.x;
    const int p = blockIdx.y;
    const int s = which[blockIdx.x];
    for (int c = tid; c < cells; c += blockDim.x) hist[c] = 0;
    __syncthreads();
    const unsigned char* xp = xs + (long long)p * n;
    const int lo = starts[s], hi = starts[s + 1];
    for (int r = lo + tid; r < hi; r += blockDim.x) atomicAdd(&hist[(int)xp[r] * Ky + (int)ys[r]], 1);
    __syncthreads();
    {ACC} h = 0;
    int k = 0;
    for (int c = tid; c < cells; c += blockDim.x) {
        const int v = hist[c];
        if (v > 0) { h += ent[v]; ++k; }
    }
    red_h[tid] = h;
    red_k[tid] = k;
    __syncthreads();
    for (int t = blockDim.x >> 1; t > 0; t >>= 1) {
        if (tid < t) { red_h[tid] += red_h[tid + t]; red_k[tid] += red_k[tid + t]; }
        __syncthreads();
    }
    if (tid == 0) { h_out[(long long)p * gridDim.x + blockIdx.x] = red_h[0]; k_out[(long long)p * gridDim.x + blockIdx.x] = red_k[0]; }
}
"""
_MODULES: dict = {}
_LOCK = threading.Lock()


def _function(cp: Any, key: str, src: str, name: str) -> Any:
    """``name`` of the module compiled once per process from ``src`` (the entropy sums are double precision; ``SHORT_ROWS`` is also defined in the short kernel's source and the two must agree)."""
    with _LOCK:
        mod = _MODULES.get(key)
        if mod is None:
            mod = _MODULES[key] = cp.RawModule(code=render(src, acc=np.float64))  # Intentional float64: the entropy sums are the statistic compared with a threshold
        return mod.get_function(name)


def kernel_short(cp: Any, real: Any = None) -> Any:
    """``strata_xy_entropy_sorted`` (one thread per short stratum, keys sorted in thread-private memory) compiled once per process."""
    return _function(cp, "short", _SRC_SHORT, "strata_xy_entropy_sorted")


def kernel_long(cp: Any, real: Any = None) -> Any:
    """``strata_xy_entropy_long`` (one block per long stratum, shared histogram) compiled once per process."""
    return _function(cp, "long", _SRC_LONG, "strata_xy_entropy_long")


_LONG_CACHE: list[tuple[int, Any, Any]] = []  # [(buffer address of starts, starts, indices of the long strata)], newest last
_LONG_CACHE_MAX = 4
_LONG_LOCK = threading.Lock()


def _long_strata(cp: Any, starts: Any) -> Any:
    """Indices of the strata longer than ``SHORT_ROWS`` as an int32 device vector, read once per stratum layout (one device sync; every candidate of a gate round shares the layout)."""
    key = int(starts.data.ptr)
    with _LONG_LOCK:
        for k, ref, which in _LONG_CACHE:
            if k == key and ref is starts:
                return which
    which = cp.flatnonzero((starts[1:] - starts[:-1]) > SHORT_ROWS).astype(cp.int32)
    with _LONG_LOCK:
        _LONG_CACHE.append((key, starts, which))
        del _LONG_CACHE[:-_LONG_CACHE_MAX]
    return which


def wide_joint_entropy(cp: Any, xs: Any, ys: Any, starts: Any, kx: int, ky: int, ent: Any) -> "tuple[Any, Any]":
    """``(h, k)`` device vectors of the ``(x, y, stratum)`` joint of every row of ``xs`` ``(P, n)`` uint8, for tables of up to ``MAX_CELLS_WIDE`` cells: entropy in nats (``ent`` is the table
    ``-(v / n) ln(v / n)``) and the occupied-cell count, summed over the strata ``starts`` delimits. ``ys=None`` gives the ``(x, stratum)`` joint of a single row (the row is read as its own
    cell with a zero ``y`` stride), for an ``x`` too wide for the private histograms of ``_cmi_null_strata_gpu``."""
    P, n = int(xs.shape[0]), int(xs.shape[1])
    S = int(starts.shape[0]) - 1
    if ys is None:
        if P != 1:
            raise ValueError("the (x, stratum) joint without y reads one row")
        ys, ky, cells_x = xs, 0, int(kx)  # cell = x * 0 + x
    else:
        cells_x = int(kx) * int(ky)
    blocks = (S + _THREADS - 1) // _THREADS
    # Intentional float64: the kernels write double entropy partials
    h_part = cp.empty((P, blocks), dtype=cp.float64)
    k_part = cp.empty((P, blocks), dtype=cp.int32)
    kernel_short(cp)((blocks, P), (_THREADS,), (xs, ys, starts, np.int32(S), np.int32(n), np.int32(ky), ent, h_part, k_part))  # launch-ok: 128 threads each own a stratum
    which = _long_strata(cp, starts)
    n_long = int(which.shape[0])
    if n_long:
        cells = cells_x
        h_long = cp.empty((P, n_long), dtype=cp.float64)  # Intentional float64: double entropy partials
        k_long = cp.empty((P, n_long), dtype=cp.int32)
        kernel_long(cp)((n_long, P), (_THREADS,), (xs, ys, starts, which, np.int32(n), np.int32(ky), np.int32(cells), ent, h_long, k_long), shared_mem=cells * 4)  # launch-ok: one block per long stratum
        return partials_sum(cp, h_part, k_part, h_long, k_long)
    return partials_sum(cp, h_part, k_part)
