"""GPU twins of the bin-count and bin-edge searches in ``discretization._discretization_edges``: ``_knuth_best_M`` and the Bayesian Blocks core ``_bayesian_blocks_inner``, with the edge assembly ``_bayesian_blocks_bin_edges``.

``knuth_best_M_dev`` is one block. It counts the distinct values by a block reduction and scores every candidate ``M`` in ``[2, M_max]`` with the lgamma posterior, one thread per candidate stride. Each uniform-bin count is a lower-bound binary search on the sorted column, the same ``side='left'`` convention as ``np.searchsorted``. The argmax keeps the smallest ``M`` on a tie, as the host's strict ``>`` does.

``bayesian_blocks_inner_dev`` is the O(N^2) dynamic programme. Its dependence is sequential in ``R``, so one block walks ``R`` in order and reduces the candidate start points ``cp`` of each ``R`` in parallel with the same tie rule (the smallest ``cp`` wins). The backtrack runs on thread 0.

Device memory: a call handles one column, a column block of one: the sorted values, the edges and the dynamic-programme arrays are O(N) of that column (the caller's subsample bounds N), so the footprint does not grow with the number of columns the caller loops over.

Type-generic source: ``{REAL}`` is the type of the sorted data. The posterior, the block likelihoods and the edges are double (``acc_t``), since they are compared against each other at full precision.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._gpu_bitonic_rank import sort_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading
from ._twin_launch import pow2_floor as _block

_SRC = r"""
typedef {ACC} acc_t; // Intentional float64: the lgamma posterior, the block likelihoods and the edges are compared at full precision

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

__device__ long long lower_bound_real(const {REAL}* a, long long n, acc_t v)
{
    long long lo = 0, hi = n;
    while (lo < hi) {
        const long long mid = (lo + hi) / 2;
        if ((acc_t)a[mid] < v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

extern "C" __global__ void knuth_best_M(const {REAL}* __restrict__ a, const long long n, const acc_t a_min, const acc_t a_max, const int M_max,
        int* __restrict__ out_M)
{
    extern __shared__ unsigned char smem[];
    const int tid = threadIdx.x, bd = blockDim.x;
    acc_t* red = (acc_t*)smem;
    int* redM = (int*)(red + bd);
    if (n < 1 || !(a_max > a_min)) {
        if (tid == 0) out_M[0] = 2;
        return;
    }
    acc_t chg = 0;
    for (long long i = 1 + tid; i < n; i += bd) {
        if ((acc_t)a[i] != (acc_t)a[i - 1]) chg += 1;
    }
    const long long n_distinct = 1 + (long long)(block_sum(chg, red) + (acc_t)0.5);
    const int eff = (n_distinct >= 2 && n_distinct < M_max) ? (int)n_distinct : M_max;
    const acc_t log_gamma_half = lgamma((acc_t)0.5);
    const acc_t nn = (acc_t)n;
    acc_t best_s = (acc_t)-1e300;
    int best_M = 2;
    for (int M = 2 + tid; M <= eff; M += bd) {
        const acc_t width = (a_max - a_min) / (acc_t)M;
        long long prev = 0;
        acc_t s = nn * log((acc_t)M) + lgamma((acc_t)M / (acc_t)2) - (acc_t)M * log_gamma_half - lgamma(nn + (acc_t)M / (acc_t)2);
        for (int j = 0; j < M; ++j) {
            long long hi;
            if (j == M - 1) hi = n;
            else hi = lower_bound_real(a, n, a_min + (acc_t)(j + 1) * width);
            s += lgamma((acc_t)(hi - prev) + (acc_t)0.5);
            prev = hi;
        }
        if (s > best_s) {
            best_s = s;
            best_M = M;
        }
    }
    red[tid] = best_s;
    redM[tid] = best_M;
    __syncthreads();
    for (int st = bd / 2; st > 0; st >>= 1) {
        if (tid < st) {
            const acc_t s2 = red[tid + st];
            const int M2 = redM[tid + st];
            if (s2 > red[tid] || (s2 == red[tid] && M2 < redM[tid])) {
                red[tid] = s2;
                redM[tid] = M2;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_M[0] = redM[0];
}

extern "C" __global__ void knuth_scores_multi(const {REAL}* __restrict__ a, const long long n, const acc_t a_min, const acc_t a_max,
        acc_t* __restrict__ scores)
{
    // one block per candidate M = 2 + blockIdx.x; the threads split the M bin edges
    extern __shared__ unsigned char smem[];
    acc_t* red = (acc_t*)smem;
    const int M = 2 + blockIdx.x, tid = threadIdx.x;
    const acc_t width = (a_max - a_min) / (acc_t)M;
    acc_t part = 0;
    for (int j = tid; j < M; j += blockDim.x) {
        const long long lo_i = (j == 0) ? 0 : lower_bound_real(a, n, a_min + (acc_t)j * width);
        const long long hi_i = (j == M - 1) ? n : lower_bound_real(a, n, a_min + (acc_t)(j + 1) * width);
        part += lgamma((acc_t)(hi_i - lo_i) + (acc_t)0.5);
    }
    const acc_t tot = block_sum(part, red);
    if (tid == 0) {
        const acc_t nn = (acc_t)n;
        scores[blockIdx.x] = nn * log((acc_t)M) + lgamma((acc_t)M / (acc_t)2) - (acc_t)M * lgamma((acc_t)0.5) - lgamma(nn + (acc_t)M / (acc_t)2) + tot;
    }
}

extern "C" __global__ void bayesian_blocks_inner(const {REAL}* __restrict__ t, const long long N, const acc_t ncp_prior, acc_t* __restrict__ edges,
        acc_t* __restrict__ best, int* __restrict__ last, int* __restrict__ cps, int* __restrict__ n_out)
{
    extern __shared__ unsigned char smem[];
    const int tid = threadIdx.x, bd = blockDim.x;
    acc_t* red = (acc_t*)smem;
    int* redC = (int*)(red + bd);
    if (blockIdx.x != 0) return;
    edges[0] = (acc_t)t[0];
    for (long long i = 1 + tid; i < N; i += bd) edges[i] = (acc_t)0.5 * ((acc_t)t[i - 1] + (acc_t)t[i]);
    if (tid == 0) edges[N] = (acc_t)t[N - 1];
    for (long long i = tid; i < N; i += bd) {
        best[i] = (acc_t)-1e300;
        last[i] = 0;
    }
    __syncthreads();
    const acc_t span = edges[N] - edges[0];
    const acc_t t_floor = span > 0 ? (acc_t)1e-12 * span : (acc_t)0;
    for (long long R = 0; R < N; ++R) {
        acc_t s = (acc_t)-1e300;
        int c = 0;
        const acc_t bl_R1 = edges[N] - edges[R + 1];
        for (long long cp = tid; cp <= R; cp += bd) {
            acc_t T = (edges[N] - edges[cp]) - bl_R1;
            const long long N_cp = R - cp + 1;
            if (T <= 0 || N_cp <= 0) continue;
            if (T < t_floor) T = t_floor;
            const acc_t fit = (acc_t)(({FIT})N_cp * log(({FIT})N_cp / ({FIT})T));
            const acc_t prev = cp > 0 ? best[cp - 1] : (acc_t)0;
            const acc_t score = prev + fit - ncp_prior;
            if (score > s) {
                s = score;
                c = (int)cp;
            }
        }
        red[tid] = s;
        redC[tid] = c;
        __syncthreads();
        for (int st = bd / 2; st > 0; st >>= 1) {
            if (tid < st) {
                const acc_t s2 = red[tid + st];
                const int c2 = redC[tid + st];
                if (s2 > red[tid] || (s2 == red[tid] && c2 < redC[tid])) {
                    red[tid] = s2;
                    redC[tid] = c2;
                }
            }
            __syncthreads();
        }
        if (tid == 0 && red[0] > best[R]) {
            best[R] = red[0];
            last[R] = redC[0];
        }
        __syncthreads();
    }
    if (tid == 0) {
        int cnt = 0;
        long long R = N - 1;
        while (R >= 0) {
            cps[cnt++] = last[R];
            R = (long long)last[R] - 1;
        }
        n_out[0] = cnt;
    }
}

// the same dynamic programme with a warp-shuffle argmax: two block barriers per R instead of one per level of a shared-memory tree. The tie rule is unchanged (the smallest cp wins).
extern "C" __global__ void bayesian_blocks_inner_warp(const {REAL}* __restrict__ t, const long long N, const acc_t ncp_prior, acc_t* __restrict__ edges,
        acc_t* __restrict__ best, int* __restrict__ last, int* __restrict__ cps, int* __restrict__ n_out)
{
    extern __shared__ unsigned char smem[];
    const int tid = threadIdx.x, bd = blockDim.x;
    acc_t* red = (acc_t*)smem;
    int* redC = (int*)(red + 32);
    if (blockIdx.x != 0) return;
    edges[0] = (acc_t)t[0];
    for (long long i = 1 + tid; i < N; i += bd) edges[i] = (acc_t)0.5 * ((acc_t)t[i - 1] + (acc_t)t[i]);
    if (tid == 0) edges[N] = (acc_t)t[N - 1];
    for (long long i = tid; i < N; i += bd) {
        best[i] = (acc_t)-1e300;
        last[i] = 0;
    }
    __syncthreads();
    const acc_t span = edges[N] - edges[0];
    const acc_t t_floor = span > 0 ? (acc_t)1e-12 * span : (acc_t)0;
    const int lane = tid & 31, warp = tid >> 5, n_warps = bd >> 5;
    for (long long R = 0; R < N; ++R) {
        acc_t s = (acc_t)-1e300;
        int c = 0;
        const acc_t bl_R1 = edges[N] - edges[R + 1];
        for (long long cp = tid; cp <= R; cp += bd) {
            acc_t T = (edges[N] - edges[cp]) - bl_R1;
            const long long N_cp = R - cp + 1;
            if (T <= 0 || N_cp <= 0) continue;
            if (T < t_floor) T = t_floor;
            const acc_t fit = (acc_t)(({FIT})N_cp * log(({FIT})N_cp / ({FIT})T));
            const acc_t prev = cp > 0 ? best[cp - 1] : (acc_t)0;
            const acc_t score = prev + fit - ncp_prior;
            if (score > s) {
                s = score;
                c = (int)cp;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const acc_t s2 = __shfl_down_sync(0xffffffffu, s, off);
            const int c2 = __shfl_down_sync(0xffffffffu, c, off);
            if (s2 > s || (s2 == s && c2 < c)) {
                s = s2;
                c = c2;
            }
        }
        if (lane == 0) {
            red[warp] = s;
            redC[warp] = c;
        }
        __syncthreads();
        if (warp == 0) {
            s = lane < n_warps ? red[lane] : (acc_t)-1e300;
            c = lane < n_warps ? redC[lane] : 0;
            for (int off = 16; off > 0; off >>= 1) {
                const acc_t s2 = __shfl_down_sync(0xffffffffu, s, off);
                const int c2 = __shfl_down_sync(0xffffffffu, c, off);
                if (s2 > s || (s2 == s && c2 < c)) {
                    s = s2;
                    c = c2;
                }
            }
            if (lane == 0 && s > best[R]) {
                best[R] = s;
                last[R] = c;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        int cnt = 0;
        long long R = N - 1;
        while (R >= 0) {
            cps[cnt++] = last[R];
            R = (long long)last[R] - 1;
        }
        n_out[0] = cnt;
    }
}
"""

_MODULES: dict = {}
_BB_BLOCK = 512  # threads of the dynamic-programme block: the argmax over the start points of one R is spread over them
_CACHE_LOCK = threading.RLock()
_NP_REAL = {"double": np.float64, "float": np.float32}  # Intentional float64: the double entry is the float64 criterion type


def _kernels(cp: Any, real: str, fit: str = "double") -> dict:
    """The kernels compiled for ``real`` (``"double"`` or ``"float"``), one module per (value type, block-fit type): ``fit`` is the type of the ``N log(N / T)`` term of the dynamic
    programme, whose sums stay 64-bit."""
    with _CACHE_LOCK:
        if (real, fit) not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{FIT}", fit).replace("{ACC}", "double")  # Intentional float64: accumulator type
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES[(real, fit)] = {n: mod.get_function(n) for n in ("knuth_best_M", "knuth_scores_multi", "bayesian_blocks_inner", "bayesian_blocks_inner_warp")}
        return _MODULES[(real, fit)]  # type: ignore[no-any-return]


def knuth_best_M_dev(a_sorted: np.ndarray, a_min: float, a_max: float, M_max: int, real: str = "double", variant: str = "multi") -> "int | None":
    """Device twin of ``_knuth_best_M``: the optimal bin count in ``[2, M_max]`` for the sorted column, or ``None`` without a usable device.

    ``variant="multi"`` (default) scores every candidate ``M`` in its own block; ``"single"`` is the one-block kernel (kept). A tie keeps the smallest ``M`` in both.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    K = _kernels(cp, real)
    a = cp.asarray(a_sorted, dtype=_NP_REAL[real])
    n = int(a.shape[0])
    if variant == "single":
        bd = _block(threads_for(K["knuth_best_M"], max(n, int(M_max))))
        out = cp.zeros(1, dtype=cp.int32)
        K["knuth_best_M"]((1,), (bd,), (a, cp.int64(n), cp.float64(a_min), cp.float64(a_max), cp.int32(M_max), out), shared_mem=12 * bd)  # Intentional float64: the twin's statistic is compared with the host at double precision
        return int(out.get()[0])
    if n < 1 or not (a_max > a_min):
        return 2
    n_distinct = 1 + int(cp.count_nonzero(a[1:] != a[:-1])) if n > 1 else 1
    eff = n_distinct if (n_distinct >= 2 and n_distinct < M_max) else int(M_max)
    if eff < 2:
        return 2
    scores = cp.empty(eff - 1, dtype=cp.float64)  # Intentional float64: posterior scores
    bd = 64
    K["knuth_scores_multi"]((eff - 1,), (bd,), (a, cp.int64(n), cp.float64(a_min), cp.float64(a_max), scores), shared_mem=8 * bd)  # Intentional float64: the twin's statistic is compared with the host at double precision
    return 2 + int(cp.argmax(scores))  # argmax returns the first maximum: the smallest M on a tie


def _crit_fit(cp: Any) -> str:
    """The type of the block-fit term: ``float`` under the relaxed criterion dtype (the default), ``double`` otherwise."""
    from ._fe_gpu_batch._devices import crit_float_dtype

    return "float" if crit_float_dtype() == cp.float32 else "double"


def bayesian_blocks_inner_dev(t_sorted: np.ndarray, ncp_prior: float, real: str = "double", fit: "str | None" = None, variant: str = "warp") -> "np.ndarray | None":
    """Device twin of ``_bayesian_blocks_inner``: change-point indices of the sorted unique points ``t_sorted``, or ``None`` without a usable device.

    ``fit`` types the block term ``N log(N / T)`` (``None``: the criterion type of ``crit_float_dtype``, float32 by default; the interval ``T`` is still the double difference of the
    edges, and the sums and the argmax stay double). ``"double"`` is the host's arithmetic. ``variant``: ``"warp"`` reduces the argmax of each ``R`` by warp shuffles (two barriers
    per ``R``), ``"tree"`` is the first form with a shared-memory tree.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    t = cp.asarray(np.ascontiguousarray(t_sorted, dtype=_NP_REAL[real]))
    cps, cnt = _bb_dp(cp, t, int(t.shape[0]), ncp_prior, real, fit, variant)
    collected = cps[:cnt].get().astype(np.int64)
    return collected[::-1].copy()  # type: ignore[no-any-return]


_EDGE_SRC = r"""
typedef {ACC} acc_t; // Intentional float64: edge values and midpoints are compared at full precision against the data

extern "C" __global__ void finite_flag(const acc_t* __restrict__ x, const long long n, int* __restrict__ flag)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    flag[i] = isfinite(x[i]) ? 1 : 0;
}

extern "C" __global__ void unique_flag(const acc_t* __restrict__ x, const long long n, int* __restrict__ flag)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    flag[i] = (i == 0 || x[i] != x[i - 1]) ? 1 : 0;
}

// Exclusive positions of the set flags: one block, chunked inclusive scan with a carry in shared memory.
extern "C" __global__ void scan_flags(const int* __restrict__ flag, const long long n, long long* __restrict__ pos, long long* __restrict__ total)
{
    if (blockIdx.x != 0) return;
    extern __shared__ int sh[];
    int* si = sh;
    int* carry = sh + blockDim.x;
    const int tid = threadIdx.x, bd = blockDim.x;
    if (tid == 0) *carry = 0;
    __syncthreads();
    for (long long b0 = 0; b0 < n; b0 += bd) {
        const long long i = b0 + tid;
        const int v = i < n ? flag[i] : 0;
        si[tid] = v;
        __syncthreads();
        for (int off = 1; off < bd; off <<= 1) {
            const int add = (tid >= off) ? si[tid - off] : 0;
            __syncthreads();
            si[tid] += add;
            __syncthreads();
        }
        const int pref = *carry + si[tid];
        if (i < n) pos[i] = (long long)(pref - v);
        __syncthreads();
        if (tid == bd - 1) *carry = pref;
        __syncthreads();
    }
    if (tid == 0) total[0] = (long long)*carry;
}

extern "C" __global__ void scatter_flagged(const acc_t* __restrict__ x, const int* __restrict__ flag, const long long* __restrict__ pos,
        const long long n, acc_t* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    if (flag[i]) out[pos[i]] = x[i];
}

// coalescing-ok: gather with a caller-chosen step: the stride is the operation itself, a subsample of every step-th element, nothing to coalesce
extern "C" __global__ void gather_stride(const acc_t* __restrict__ src, const long long step, const long long nout, acc_t* __restrict__ out)
{
    const long long j = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (j >= nout) return;
    out[j] = src[j * step];
}

// Edges at the cell boundaries of the sorted points t (N points, N + 1 edges), the Scargle 2013 convention.
extern "C" __global__ void midpoints(const acc_t* __restrict__ t, const long long N, acc_t* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i > N) return;
    if (i == 0) out[i] = t[0];
    else if (i == N) out[i] = t[N - 1];
    else out[i] = (acc_t)0.5 * (t[i - 1] + t[i]);
}

// out[i] = src[collected[selpos[i]]] for the k cut points, then out[k] = src[last_idx].
extern "C" __global__ void assemble(const acc_t* __restrict__ src, const int* __restrict__ collected, const long long* __restrict__ selpos,
        const long long k, const long long last_idx, acc_t* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i > k) return;
    out[i] = (i < k) ? src[collected[selpos[i]]] : src[last_idx];
}

extern "C" __global__ void prefix_copy(const acc_t* __restrict__ src, const long long n, const acc_t val, acc_t* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i > n) return;
    out[i] = (i == 0) ? val : src[i - 1];
}
"""

_EDGE_MODULE: dict = {}
_EDGE_NAMES = ("finite_flag", "unique_flag", "scan_flags", "scatter_flagged", "gather_stride", "midpoints", "assemble", "prefix_copy")


def _edge_kernels(cp: Any) -> dict:
    """The edge-assembly kernels, compiled once."""
    with _CACHE_LOCK:
        if "k" not in _EDGE_MODULE:
            mod = cp.RawModule(code=_EDGE_SRC.replace("{ACC}", "double"), options=("--std=c++14",))
            _EDGE_MODULE["k"] = {n: mod.get_function(n) for n in _EDGE_NAMES}
        return _EDGE_MODULE["k"]  # type: ignore[no-any-return]


def _scan(cp: Any, E: dict, flag: Any, n: int) -> tuple:
    """Exclusive positions of the set flags of ``flag`` (length ``n``) and their count."""
    pos = cp.zeros(max(n, 1), dtype=cp.int64)
    tot = cp.zeros(1, dtype=cp.int64)
    bd = _block(threads_for(E["scan_flags"], max(n, 1)))
    E["scan_flags"]((1,), (bd,), (flag, cp.int64(n), pos, tot), shared_mem=4 * (bd + 1))
    return pos, int(tot.get()[0])


def _flags_of(cp: Any, E: dict, kern: str, x: Any, n: int) -> Any:
    """An int32 flag array over the ``n`` values of ``x`` from the flag kernel ``kern``."""
    flag = cp.zeros(max(n, 1), dtype=cp.int32)
    t = threads_for(E[kern], max(n, 1))
    E[kern](((n + t - 1) // t,), (t,), (x, cp.int64(n), flag))
    return flag


def _bb_dp(cp: Any, t_d: Any, N: int, ncp_prior: float, real: str = "double", fit: "str | None" = None, variant: str = "warp") -> tuple:
    """The Bayesian Blocks DP on the device: ``(collected, count)`` with the change points in backtrack order (the host reverses them)."""
    D = _kernels(cp, real, fit or _crit_fit(cp))  # audit-exempt: default_via_or -- the left operand is None or a non-empty object, never a falsy value that should be kept
    edges = cp.zeros(N + 1, dtype=cp.float64)  # Intentional float64: block edges and likelihoods are float64
    best = cp.zeros(max(N, 1), dtype=cp.float64)  # Intentional float64: as above
    last = cp.zeros(max(N, 1), dtype=cp.int32)
    cps = cp.zeros(max(N, 1), dtype=cp.int32)
    n_out = cp.zeros(1, dtype=cp.int32)
    kern = D["bayesian_blocks_inner_warp" if variant == "warp" else "bayesian_blocks_inner"]
    bd = max(32, _block(min(_BB_BLOCK, int(kern.max_threads_per_block), max(32, N))))
    kern((1,), (bd,), (t_d, cp.int64(N), cp.float64(ncp_prior), edges, best, last, cps, n_out), shared_mem=12 * bd)  # Intentional float64: the twin's statistic is compared with the host at double precision
    return cps, int(n_out.get()[0])


def bayesian_blocks_bin_edges_dev(
    a: np.ndarray,
    p0: float = 0.05,
    edge_placement: str = "start",
    subsample_threshold: int = 0,
    m_max_cap: int = 500,
    real: str = "double",
) -> "np.ndarray | None":
    """Device twin of ``_bayesian_blocks_bin_edges``: finite filter, sort, subsample, DP and edge assembly all on the device.

    The finite filter is a flag and a scan with a scatter into a padded row, the sort is ``_gpu_bitonic_rank.sort_rows``, the subsample is a strided gather, the DP
    is ``bayesian_blocks_inner``, and the edges are assembled from the cut indices, deduplicated by flag and scan, with the host's prepend of the minimum. The host
    reads only scalars (the counts, the first and last sorted value, the two middle values when the edge count is below three) and the final edge array.
    Returns ``None`` without a usable device.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    if not (0.0 < p0 < 1.0):
        raise ValueError(f"_bayesian_blocks_bin_edges: p0 (false-alarm probability) must be in (0, 1); got {p0}.")
    E = _edge_kernels(cp)
    a_h = np.asarray(a, dtype=np.float64).ravel()  # Intentional float64: Bayesian-block likelihood accumulators need f64 precision
    n_raw = int(a_h.size)
    m = 0
    if n_raw:
        a_d = cp.asarray(np.ascontiguousarray(a_h))
        flag = _flags_of(cp, E, "finite_flag", a_d, n_raw)
        pos, m = _scan(cp, E, flag, n_raw)
    if m < 2:
        vals = a_h[np.isfinite(a_h)]
        return np.array([vals.min() if vals.size else 0.0, vals.max() + 1e-9 if vals.size else 1.0])
    N2 = 2
    while N2 < m:
        N2 *= 2
    M = cp.full((1, N2), cp.inf, dtype=cp.float64)  # Intentional float64: sorted operand of the bitonic helper
    t = threads_for(E["scatter_flagged"], n_raw)
    E["scatter_flagged"](((n_raw + t - 1) // t,), (t,), (a_d, flag, pos, cp.int64(n_raw), M[0]))
    sort_rows(cp, M, N2)
    a_sorted = M[0]
    a_min = float(a_sorted[0].get())
    a_max = float(a_sorted[m - 1].get())

    if subsample_threshold > 0 and m > subsample_threshold:
        step = max(1, m // subsample_threshold)
        n_dp = (m + step - 1) // step
        dp = cp.empty(n_dp, dtype=cp.float64)  # Intentional float64: as above
        t = threads_for(E["gather_stride"], n_dp)
        E["gather_stride"](((n_dp + t - 1) // t,), (t,), (a_sorted, cp.int64(step), cp.int64(n_dp), dp))
    else:
        n_dp = m
        dp = a_sorted[:m]
    ncp_prior = 4.0 - math.log(73.53 * p0 * (float(n_dp) ** -0.478))
    collected, c = _bb_dp(cp, dp, n_dp, ncp_prior)

    if m_max_cap > 0 and c > m_max_cap:
        sel_asc = np.unique(np.linspace(0, c - 1, num=m_max_cap, dtype=np.int64))
    else:
        sel_asc = np.arange(c, dtype=np.int64)
    k = int(sel_asc.size)
    sel_pos = cp.asarray(c - 1 - sel_asc)
    if edge_placement == "midpoint":
        src = cp.empty(n_dp + 1, dtype=cp.float64)  # Intentional float64: block edges
        t = threads_for(E["midpoints"], n_dp + 1)
        E["midpoints"](((n_dp + 1 + t - 1) // t,), (t,), (dp, cp.int64(n_dp), src))
        last_idx = n_dp
    else:
        src = dp
        last_idx = n_dp - 1
    out = cp.empty(k + 1, dtype=cp.float64)  # Intentional float64: edge values
    t = threads_for(E["assemble"], k + 1)
    E["assemble"](((k + 1 + t - 1) // t,), (t,), (src, collected, sel_pos, cp.int64(k), cp.int64(last_idx), out))

    fl = _flags_of(cp, E, "unique_flag", out, k + 1)
    pos, u_n = _scan(cp, E, fl, k + 1)
    edges = cp.empty(u_n, dtype=cp.float64)  # Intentional float64: edge values
    t = threads_for(E["scatter_flagged"], k + 1)
    E["scatter_flagged"](((k + 1 + t - 1) // t,), (t,), (out, fl, pos, cp.int64(k + 1), edges))

    if float(edges[0].get()) > a_min:
        pre = cp.empty(u_n + 1, dtype=cp.float64)  # Intentional float64: edge values
        t = threads_for(E["prefix_copy"], u_n + 1)
        E["prefix_copy"](((u_n + 1 + t - 1) // t,), (t,), (edges, cp.int64(u_n), cp.float64(a_min), pre))  # Intentional float64: the twin's statistic is compared with the host at double precision
        edges = pre
        u_n += 1
    if u_n < 3:
        med = float(a_sorted[m // 2].get()) if m % 2 else (float(a_sorted[m // 2 - 1].get()) + float(a_sorted[m // 2].get())) / 2.0
        return np.unique(np.array([a_min, med, a_max]))  # type: ignore[no-any-return,unused-ignore]
    return edges.get()  # type: ignore[no-any-return]
