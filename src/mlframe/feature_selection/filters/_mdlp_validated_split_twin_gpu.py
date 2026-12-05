"""GPU twin of ``_mdlp_validated_split._permutation_null_gain_njit``: the null gain of the MDLP best split under ``n_permutations`` label shuffles.

One block per permutation. Thread 0 draws the Fisher-Yates shuffle with the xorshift64* generator of ``_numba_utils_shuffle`` (the same splitmix seeding, so the draw is a pure function of ``seed + p``, as on the host), and the other threads copy the labels in parallel. The split search then runs in the block: the class totals and the entropy by block reductions, the left and right ``k log k`` sums per candidate by one block scan per class (the scan of the indicator of each class over the sorted rows, as in the honest-cut twin), and the best gain by a block max. A candidate is accepted under the host's rules: both sides at least ``min_split_size``, a class boundary, and distinct ``x``. The null gain is the best gain, clamped at zero.

Permutations run in chunks so the per-block label and prefix buffers fit a fixed byte budget.

Type-generic source: ``{REAL}`` is the type of the sorted column; the counts are integers and the gains and ``k log k`` sums are 64-bit floating point (``acc_t``), since the gains are compared with zero. Selection equivalence is the bar: the gains agree with the host to round-off.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_MASK64 = (1 << 64) - 1
_BUDGET_BYTES = 256 * 1024 * 1024
_SHARED_LIMIT = 48 * 1024

_SRC_PREFIX = r"""
typedef {ACC} acc_t; // Intentional float64: the entropy, the k log k sums and the gains are float64, as the host accumulates them

__device__ acc_t xlogx(long long k)
{
    return k > 0 ? (acc_t)k * log((acc_t)k) : (acc_t)0;
}

__device__ acc_t block_sum(acc_t v, acc_t* red)
{
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const acc_t r = red[0];
    __syncthreads();
    return r;
}

__device__ acc_t block_max(acc_t v, acc_t* red)
{
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && red[tid + s] > red[tid]) red[tid] = red[tid + s];
        __syncthreads();
    }
    const acc_t r = red[0];
    __syncthreads();
    return r;
}

extern "C" __global__ void perm_null_gain(const {REAL}* __restrict__ x, const int* __restrict__ y, const long long n, const int C,
        const int min_split, const unsigned long long seed, const int p_base, int* __restrict__ ybuf, acc_t* __restrict__ Sl,
        acc_t* __restrict__ Sr, acc_t* __restrict__ gains)
{
    extern __shared__ unsigned char smem[];
    acc_t* red = (acc_t*)smem;
    int* si = (int*)(red + blockDim.x);
    int* tot = si + blockDim.x;
    int* carry = tot + C;
    const int b = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    int* yp = ybuf + (long long)b * n;
    acc_t* sl = Sl + (long long)b * n;
    acc_t* sr = Sr + (long long)b * n;
    for (long long i = tid; i < n; i += bd) yp[i] = y[i];
    __syncthreads();
    if (tid == 0) {
        unsigned long long z = seed + (unsigned long long)(p_base + b) + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        unsigned long long xs = z ^ (z >> 31);
        if (xs == 0ULL) xs = 1ULL;
        for (long long i = n - 1; i > 0; --i) {
            xs ^= xs >> 12;
            xs ^= xs << 25;
            xs ^= xs >> 27;
            const unsigned long long r = (xs * 2685821657736338717ULL) >> 32;
            const long long j = (long long)((r * (unsigned long long)(i + 1)) >> 32);
            const int t = yp[i];
            yp[i] = yp[j];
            yp[j] = t;
        }
    }
    __syncthreads();
    for (int c = tid; c < C; c += bd) tot[c] = 0;
    __syncthreads();
    for (long long i = tid; i < n; i += bd) atomicAdd(&tot[yp[i]], 1);
    __syncthreads();
    const acc_t nn = (acc_t)n;
    acc_t h_part = 0;
    for (int c = tid; c < C; c += bd) {
        if (tot[c] > 0) {
            const acc_t p = (acc_t)tot[c] / nn;
            h_part -= p * log(p);
        }
    }
    const acc_t h_full = block_sum(h_part, red);
    if (n < 2LL * min_split || !(h_full > 0)) {
        if (tid == 0) gains[b] = 0;
        return;
    }
    for (long long i = tid; i < n; i += bd) {
        sl[i] = 0;
        sr[i] = 0;
    }
    __syncthreads();
    for (int c = 0; c < C; ++c) {
        const int tc = tot[c];
        if (tc == 0) continue;
        if (tid == 0) *carry = 0;
        __syncthreads();
        for (long long b0 = 0; b0 < n - 1; b0 += bd) {
            const long long i = b0 + tid;
            si[tid] = (i < n - 1 && yp[i] == c) ? 1 : 0;
            __syncthreads();
            for (int off = 1; off < bd; off <<= 1) {
                const int v = (tid >= off) ? si[tid - off] : 0;
                __syncthreads();
                si[tid] += v;
                __syncthreads();
            }
            const int pref = *carry + si[tid];
            if (i < n - 1) {
                sl[i] += xlogx(pref);
                sr[i] += xlogx(tc - pref);
            }
            __syncthreads();
            if (tid == bd - 1) *carry = *carry + si[tid];
            __syncthreads();
        }
    }
    acc_t best = (acc_t)-1e300;
    for (long long i = tid; i < n - 1; i += bd) {
        const long long nl = i + 1, nr = n - nl;
        if (nl < min_split || nr < min_split) continue;
        if (yp[i] == yp[i + 1]) continue;
        if ((acc_t)x[i] == (acc_t)x[i + 1]) continue;
        const acc_t fl = (acc_t)nl, fr = (acc_t)nr;
        const acc_t h_split = (fl * (log(fl) - sl[i] / fl) + fr * (log(fr) - sr[i] / fr)) / nn;
        const acc_t gain = h_full - h_split;
        if (gain > best) best = gain;
    }
    best = block_max(best, red);
    if (tid == 0) gains[b] = best > 0 ? best : (acc_t)0;
}
"""

_MODULES_PREFIX: dict = {}
_CACHE_LOCK = threading.RLock()
_NP_REAL = {"double": np.float64, "float": np.float32}  # Intentional float64: the double entry is the float64 criterion type


def _kernel_prefix(cp: Any, real: str) -> Any:
    """The per-class prefix-scan kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_PREFIX:
            src = _SRC_PREFIX.replace("{REAL}", real).replace("{ACC}", "double")  # Intentional float64: accumulator type
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES_PREFIX[real] = mod.get_function("perm_null_gain")
        return _MODULES_PREFIX[real]


def _block(threads: int) -> int:
    """The largest power of two not above ``threads``."""
    b = 1
    while b * 2 <= max(1, threads):
        b *= 2
    return b


def permutation_null_gain_prefix_dev(
    x_sorted: np.ndarray,
    y_compact: np.ndarray,
    n_classes: int,
    min_split_size: int,
    n_permutations: int,
    seed: int,
    real: str = "double",
) -> "np.ndarray | None":
    """The first device form of ``_permutation_null_gain_njit``, kept as a reference: one block per permutation, one block-wide prefix scan per class. ``permutation_null_gain_dev`` is the chunked-scan form."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    P = int(n_permutations)
    out = np.zeros(P, dtype=np.float64)  # Intentional float64: null-gain accumulator for the MDLP permutation test
    n = len(x_sorted)
    C = int(n_classes)
    if P == 0 or n == 0:
        return out
    K = _kernel_prefix(cp, real)
    x = cp.asarray(np.ascontiguousarray(x_sorted, dtype=_NP_REAL[real]))
    y = cp.asarray(np.ascontiguousarray(y_compact, dtype=np.int32))
    bd = _block(threads_for(K, n))
    shared = 8 * bd + 4 * bd + 4 * C + 8
    if shared > _SHARED_LIMIT:
        return None
    per_block = n * (4 + 2 * 8)
    chunk = max(1, min(P, _BUDGET_BYTES // per_block))
    ybuf = cp.zeros(chunk * n, dtype=cp.int32)
    Sl = cp.zeros(chunk * n, dtype=cp.float64)  # Intentional float64: per-candidate k log k sums
    Sr = cp.zeros(chunk * n, dtype=cp.float64)  # Intentional float64: as above
    gains = cp.zeros(chunk, dtype=cp.float64)  # Intentional float64: gains kept in double precision
    seed_u = np.uint64(int(seed) & _MASK64)
    for p0 in range(0, P, chunk):
        cnt = min(chunk, P - p0)
        K(
            (cnt,),
            (bd,),
            (x, y, cp.int64(n), cp.int32(C), cp.int32(min_split_size), cp.uint64(seed_u), cp.int32(p0), ybuf, Sl, Sr, gains),
            shared_mem=shared,
        )
        out[p0 : p0 + cnt] = gains[:cnt].get()
    return out


_SRC = r"""
typedef {ACC} acc_t; // Intentional float64: the entropy, the k log k sums and the gains are 64-bit, as the host accumulates them

__device__ __forceinline__ unsigned long long next_draw(unsigned long long& xs)
{
    xs ^= xs >> 12;
    xs ^= xs << 25;
    xs ^= xs >> 27;
    return (xs * 2685821657736338717ULL) >> 32;
}

// the walk is bound by the latency of the random read yp[j], and j depends on the generator alone: a second copy of the generator runs LOOKAHEAD steps ahead and prefetches the line of
// the position a later step swaps with, so the read of that step hits the cache
#define LOOKAHEAD 16

// one thread per permutation: the host's Fisher-Yates shuffle (splitmix seed + xorshift64*, the same draw as _permutation_null_gain_njit) of its row of ybuf, which holds y on entry.
// The shuffle is a serial walk of n dependent steps, so the permutations are what run side by side: the device holds as many walks in flight as it has resident warps.
// coalescing-ok: one thread per permutation walks its own row of ybuf with data-dependent Fisher-Yates swaps, so neighbouring threads touch unrelated bytes whatever the layout; nvprof: global load efficiency 3.1 %, read 9.6 GB/s of 112, multiprocessor activity 98 %, the serial walk is the cost (n dependent steps), the permutations in flight hide it
extern "C" __global__ void fy_shuffle(unsigned char* __restrict__ ybuf, const long long n, const int count, const unsigned long long seed, const int p_base)
{
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count || n < 2) return;
    unsigned char* yp = ybuf + (long long)b * n;
    unsigned long long z = seed + (unsigned long long)(p_base + b) + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    unsigned long long xs = z ^ (z >> 31);
    if (xs == 0ULL) xs = 1ULL;
    unsigned long long xa = xs;
    for (int k = 0; k < LOOKAHEAD; ++k) {
        const long long ia = n - 1 - k;
        if (ia > 0) {
            const long long ja = (long long)((next_draw(xa) * (unsigned long long)(ia + 1)) >> 32);
            asm volatile("prefetch.global.L1 [%0];" :: "l"(yp + ja));
        }
    }
    long long j = (long long)((next_draw(xs) * (unsigned long long)n) >> 32);
    for (long long i = n - 1; i > 0; --i) {
        const long long ia = i - LOOKAHEAD;
        if (ia > 0) {
            const long long ja = (long long)((next_draw(xa) * (unsigned long long)(ia + 1)) >> 32);
            asm volatile("prefetch.global.L1 [%0];" :: "l"(yp + ja));
        }
        // the draw of the next step does not depend on the labels: it is made before this step's loads, so the generator and the memory latency overlap
        const long long jn = i > 1 ? (long long)((next_draw(xs) * (unsigned long long)i) >> 32) : 0;
        const unsigned char t = yp[i];
        yp[i] = yp[j];
        yp[j] = t;
        j = jn;
    }
}

__device__ acc_t block_max(acc_t v, acc_t* red)
{
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && red[tid + s] > red[tid]) red[tid] = red[tid + s];
        __syncthreads();
    }
    const acc_t r = red[0];
    __syncthreads();
    return r;
}

// one block per permuted label row: the best-split gain. The n - 1 split points are one contiguous chunk per thread: a chunk histogram, an exclusive prefix over the chunks per class,
// and each thread walks its chunk updating the two k log k sums by the one class that moves (table T[k] = k log k, so no logarithm in the scan).
// coalescing-ok: each thread owns one contiguous chunk of the row so the chunk histogram and the prefix need no atomics; nvprof: global load efficiency 18 %, read 16.9 GB/s of 112, multiprocessor activity 93 %: the scan is bound by its serial walk of the chunk, not by memory throughput
extern "C" __global__ void perm_null_gain_scan(const {REAL}* __restrict__ x, const unsigned char* __restrict__ ybuf, const acc_t* __restrict__ T, const long long n, const int C,
        const int min_split, acc_t* __restrict__ gains)
{
    extern __shared__ unsigned char smem[];
    acc_t* red = (acc_t*)smem;
    int* tot = (int*)(red + blockDim.x);
    const int cs = (C & 1) ? C : C + 1;  // an odd stride: the lanes of a warp hit distinct banks of the chunk histograms
    int* hc = tot + C;
    const int b = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    const unsigned char* yp = ybuf + (long long)b * n;
    for (int c = tid; c < C; c += bd) tot[c] = 0;
    __syncthreads();
    for (long long i = tid; i < n; i += bd) atomicAdd(&tot[yp[i]], 1);
    __syncthreads();
    const acc_t nn = (acc_t)n;
    acc_t h_part = 0;
    for (int c = tid; c < C; c += bd) {
        if (tot[c] > 0) {
            const acc_t p = (acc_t)tot[c] / nn;
            h_part -= p * log(p);
        }
    }
    red[tid] = h_part;
    __syncthreads();
    for (int s = bd / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const acc_t h_full = red[0];
    __syncthreads();
    if (n < 2LL * min_split || !(h_full > 0)) {
        if (tid == 0) gains[b] = 0;
        return;
    }
    const long long m1 = n - 1;
    const long long ch = (m1 + bd - 1) / bd;
    const long long lo = (long long)tid * ch;
    const long long hi = lo + ch < m1 ? lo + ch : m1;
    int* cl = hc + (long long)tid * cs;
    for (int c = 0; c < C; ++c) cl[c] = 0;
    for (long long i = lo; i < hi; ++i) cl[yp[i]] += 1;
    __syncthreads();
    for (int c = tid; c < C; c += bd) {
        int run = 0;
        for (int t = 0; t < bd; ++t) {
            const int v = hc[(long long)t * cs + c];
            hc[(long long)t * cs + c] = run;
            run += v;
        }
    }
    __syncthreads();
    acc_t sl = 0, sr = 0;
    for (int c = 0; c < C; ++c) {
        sl += T[cl[c]];
        sr += T[tot[c] - cl[c]];
    }
    acc_t best = (acc_t)-1e300;
    for (long long i = lo; i < hi; ++i) {
        const int c = yp[i];
        const int a = cl[c];
        const int r = tot[c] - a - 1;
        sl += T[a + 1] - T[a];
        sr += T[r] - T[r + 1];
        cl[c] = a + 1;
        const long long nl = i + 1, nr = n - nl;
        if (nl < min_split || nr < min_split) continue;
        if (c == yp[i + 1]) continue;
        if (x[i] == x[i + 1]) continue;
        const acc_t gain = h_full - (T[nl] - sl + T[nr] - sr) / nn;
        if (gain > best) best = gain;
    }
    best = block_max(best, red);
    if (tid == 0) gains[b] = best > 0 ? best : (acc_t)0;
}
"""

_MODULES: dict = {}
_SCAN_MAX_CLASSES = 64  # the chunk histograms are (block width, classes) integers of shared memory
_SCAN_BLOCK = 64


def _kernels(cp: Any, real: str) -> dict:
    """The shuffle and chunked-scan kernels compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")  # Intentional float64: accumulator type
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES[real] = {"shuffle": mod.get_function("fy_shuffle"), "scan": mod.get_function("perm_null_gain_scan")}
        return _MODULES[real]  # type: ignore[no-any-return]


def permutation_null_gain_dev(
    x_sorted: np.ndarray,
    y_compact: np.ndarray,
    n_classes: int,
    min_split_size: int,
    n_permutations: int,
    seed: int,
    real: str = "double",
) -> "np.ndarray | None":
    """Device twin of ``_permutation_null_gain_njit``: the ``(n_permutations,)`` null gains, or ``None`` without a usable device.

    The draw of a permutation is the host's (``seed + p``): a shuffle kernel with one thread per permutation, then a scan kernel with one block per permutation. A problem the
    shared-memory budget cannot hold (more than ``_SCAN_MAX_CLASSES`` classes) runs the per-class prefix-scan form ``permutation_null_gain_prefix_dev``.

    Device memory: permutations run in row blocks (chunks of permuted label rows, one byte per row each) that fit ``_BUDGET_BYTES``, so the footprint does not grow with ``n_permutations``.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    P = int(n_permutations)
    out = np.zeros(P, dtype=np.float64)  # Intentional float64: null-gain accumulator for the MDLP permutation test
    n = len(x_sorted)
    C = int(n_classes)
    if P == 0 or n == 0:
        return out
    if C > _SCAN_MAX_CLASSES or C > 255:
        return permutation_null_gain_prefix_dev(x_sorted, y_compact, n_classes, min_split_size, n_permutations, seed, real)
    K = _kernels(cp, real)
    x = cp.asarray(np.ascontiguousarray(x_sorted, dtype=_NP_REAL[real]))
    y = cp.asarray(np.ascontiguousarray(y_compact, dtype=np.uint8))
    k = cp.arange(n + 1, dtype=cp.float64)  # Intentional float64: the k log k table the gains are summed from
    T = k * cp.log(cp.maximum(k, 1.0))
    bd = _SCAN_BLOCK
    cs = C if C % 2 else C + 1
    shared = 8 * bd + 4 * C + 4 * bd * cs
    chunk = max(1, min(P, _BUDGET_BYTES // max(1, n)))
    ybuf = cp.empty((chunk, n), dtype=cp.uint8)
    gains = cp.zeros(chunk, dtype=cp.float64)  # Intentional float64: gains kept in double precision
    seed_u = np.uint64(int(seed) & _MASK64)
    for p0 in range(0, P, chunk):
        cnt = min(chunk, P - p0)
        ybuf[:cnt] = y
        K["shuffle"](((cnt + 31) // 32,), (32,), (ybuf, cp.int64(n), cp.int32(cnt), cp.uint64(seed_u), cp.int32(p0)))  # launch-ok: one thread per permutation; a warp-sized block keeps the serial shuffle chains independent
        K["scan"]((cnt,), (bd,), (x, ybuf, T, cp.int64(n), cp.int32(C), cp.int32(min_split_size), gains), shared_mem=shared)
        out[p0 : p0 + cnt] = gains[:cnt].get()
    return out
