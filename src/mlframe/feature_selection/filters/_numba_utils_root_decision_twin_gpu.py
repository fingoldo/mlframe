"""Device twin of ``root_decision_packed`` (``_numba_utils_root_decision``): the root-split decision of the binary MDLP search on a bit-packed label stream.

One block per column. The host decision is reproduced step for step: the weighted-cell stream ``bits`` of ``m`` points (``dedup_label_bits``: all rows, each tie run as its zeros then its ones) with its forbidden boundaries
``forb`` (sorted), then the uniform early exits (``m < 2 * min_split``, the analytic gate on ``m``, a column with one class), the candidate count, the
threshold ``x*`` from the chi-square(1) tail, the existence scan that exits early when no candidate's bound reaches ``x*``, and only then the exact gain
scan and the analytic p-value. The verdict is an int (``ACCEPTED`` 1, ``REJECTED`` 0, ``UNDECIDED`` -1) and must match the host exactly.

The block is split into contiguous chunks of positions: each thread takes its chunk's ones once (the prefix count of the chunk start comes from one
serial scan of the per-thread sums in shared memory), then walks its chunk. The existence scan stops every thread once any thread has found a
candidate, which is the early exit of the host. Reductions are tree reductions, so the block size is a power of two taken from ``threads_for``.

Intentional float64: the decision compares p-values with alpha and gains with a threshold, so every real quantity here is double.
The gamma and p-value device functions are shared with ``_numba_utils_cross_module_twin_gpu``. Returns ``None`` without a usable CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._numba_utils_cross_module_twin_gpu import GAMMA_SRC
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

REJECTED = 0
ACCEPTED = 1
UNDECIDED = -1
_MAX_THREADS = 1024

_ROOT_SRC = r"""
// Intentional float64: the threshold x* and the gains are compared at full precision, so {REAL} is double here.
__device__ {REAL} tail_threshold_dev({REAL} p_star)
{
    if (p_star >= ({REAL})1) return ({REAL})0;
    {REAL} lo = 0, hi = 1;
    while (erfc(sqrt(hi)) > p_star && hi < 1e7) hi *= 2;
    for (int k = 0; k < 60; ++k) {
        const {REAL} mid = ({REAL})0.5 * (lo + hi);
        if (erfc(sqrt(mid)) > p_star) lo = mid;
        else hi = mid;
    }
    return lo;
}

// k * log(k), with 0 at k = 0 (the host _xlogx table stores log(0) as 0).
__device__ inline {REAL} xlogx_dev(long long k)
{
    return k > 0 ? (double)k * log((double)k) : 0.0;
}

__device__ inline int bit_at(const unsigned long long* B, long long i)
{
    return (int)((B[i >> 6] >> (i & 63)) & 1ULL);
}

// Ones among the first n bits of word w (the stream is masked past its end, so the padding bits of the last word never count).
__device__ inline unsigned long long word_masked(const unsigned long long* B, long long w, long long n)
{
    unsigned long long v = B[w];
    const long long rem = n - (w << 6);
    if (rem < 64) v &= (1ULL << rem) - 1ULL;
    return v;
}

__device__ long long block_sum_ll(long long v, long long* s)
{
    const unsigned t = threadIdx.x;
    s[t] = v;
    __syncthreads();
    for (unsigned k = blockDim.x >> 1; k > 0; k >>= 1) {
        if (t < k) s[t] += s[t + k];
        __syncthreads();
    }
    const long long r = s[0];
    __syncthreads();
    return r;
}

__device__ {REAL} block_max_d({REAL} v, {REAL}* s)
{
    const unsigned t = threadIdx.x;
    s[t] = v;
    __syncthreads();
    for (unsigned k = blockDim.x >> 1; k > 0; k >>= 1) {
        if (t < k && s[t + k] > s[t]) s[t] = s[t + k];
        __syncthreads();
    }
    const {REAL} r = s[0];
    __syncthreads();
    return r;
}

// Membership of i in the sorted forbidden boundaries fb[0..nf).
__device__ inline bool is_forbidden(const long long* fb, long long nf, long long i)
{
    long long lo = 0, hi = nf;
    while (lo < hi) {
        const long long mid = (lo + hi) >> 1;
        if (fb[mid] < i) lo = mid + 1;
        else hi = mid;
    }
    return lo < nf && fb[lo] == i;
}

// One block per column c. bits holds W words per column; m[c] points; forb[c] holds nf[c] sorted boundaries (row stride F).
extern "C" __global__ void root_decision_packed(const unsigned long long* __restrict__ bits, const long long W,
                                                const long long* __restrict__ m_arr, const long long* __restrict__ forb, const long long F,
                                                const long long* __restrict__ nf_arr, const long long min_split,
                                                const {REAL} alpha, const long long analytic_min_n, const {REAL} analytic_min_cell,
                                                int* __restrict__ verdict)
{
    __shared__ long long s_ll[_MAX_T];
    __shared__ long long s_pre[_MAX_T];
    __shared__ {REAL} s_d[_MAX_T];
    __shared__ int s_flag;
    const int c = blockIdx.x;
    const unsigned t = threadIdx.x;
    const long long T = (long long)blockDim.x;
    const long long n = m_arr[c];
    const long long nf = nf_arr[c];
    const unsigned long long* B = bits + (long long)c * W;
    const long long* FB = forb + (long long)c * F;

    // Uniform early exits: every thread of the block takes the same branch, so the block returns together.
    if (n < 2 * min_split) { if (t == 0) verdict[c] = REJECTED; return; }
    if (!(n >= analytic_min_n && (double)n / fmax(1.0, 2.0 * 2.0) >= analytic_min_cell)) { if (t == 0) verdict[c] = UNDECIDED; return; }

    const long long nw = (n + 63) >> 6;
    long long part = 0;
    for (long long w = t; w < nw; w += T) part += __popcll(word_masked(B, w, n));
    const long long tot1 = block_sum_ll(part, s_ll);

    const {REAL} fn = (double)n;
    const {REAL} ft1 = (double)tot1;
    const long long c0_tot = n - tot1;
    {REAL} h_full = 0;
    if (c0_tot > 0) { const {REAL} p = (double)c0_tot / fn; h_full -= p * log(p); }
    if (tot1 > 0) { const {REAL} p = (double)tot1 / fn; h_full -= p * log(p); }
    if (h_full <= 0) { if (t == 0) verdict[c] = REJECTED; return; }

    const long long lo = min_split - 1;
    const long long hi = n - min_split - 1;
    long long part_c = 0;
    for (long long i = lo + t; i <= hi; i += T) part_c += (bit_at(B, i) != bit_at(B, i + 1)) ? 1 : 0;
    for (long long k = t; k < nf; k += T) if (FB[k] >= lo && FB[k] <= hi) part_c -= 1;
    const long long n_cand = block_sum_ll(part_c, s_ll);

    const {REAL} x_star = tail_threshold_dev(alpha / (double)(n_cand > 1 ? n_cand : 1)) * (1.0 - 1e-6);
    const {REAL} scale = expm1(x_star / fn) * ft1 * (double)(n - tot1);

    // Chunk the positions [0, hi] over the threads; the chunk-start count of ones is an exclusive prefix over the chunk sums.
    const long long L = (hi + 1 + T - 1) / T;
    const long long a0 = (long long)t * L;
    const long long a1 = (a0 + L < hi + 1) ? a0 + L : hi + 1;
    long long cs = 0;
    for (long long i = a0; i < a1; ++i) cs += bit_at(B, i);
    s_ll[t] = cs;
    __syncthreads();
    if (t == 0) {
        long long acc = 0;
        for (long long k = 0; k < T; ++k) { s_pre[k] = acc; acc += s_ll[k]; }
    }
    __syncthreads();
    const long long off = s_pre[t];

    // Existence scan: does any candidate's bound reach the threshold? Threads stop once one has found one (the host's early exit).
    if (t == 0) s_flag = 0;
    __syncthreads();
    long long c1 = off;
    for (long long i = a0; i < a1; ++i) {
        c1 += bit_at(B, i);
        if (i < lo) continue;
        if (s_flag) break;
        const {REAL} fl = (double)(i + 1);
        const {REAL} dd = (double)c1 * fn - fl * ft1;
        if (dd * dd >= scale * fl * (fn - fl)) { s_flag = 1; break; }
    }
    __syncthreads();
    if (s_flag == 0) { if (t == 0) verdict[c] = REJECTED; return; }

    // Exact gain of every candidate whose bound reaches the threshold (the scan of _best_gain_over_bound), block maximum.
    const {REAL} inv_n = 1.0 / fn;
    {REAL} best = -1e300;
    long long c1l = off;
    for (long long i = a0; i < a1; ++i) {
        const int y_i = bit_at(B, i);
        c1l += y_i;
        if (i < lo) continue;
        const long long n_l = i + 1;
        const long long n_r = n - n_l;
        const {REAL} d = (double)(c1l * n - n_l * tot1);
        if (d * d < scale * (double)n_l * (double)n_r) continue;
        if (y_i == bit_at(B, i + 1)) continue;
        if (is_forbidden(FB, nf, i)) continue;
        const long long c0l = n_l - c1l;
        const long long c1r = tot1 - c1l;
        const long long c0r = n_r - c1r;
        const {REAL} h_split = (xlogx_dev(n_l) - xlogx_dev(c0l) - xlogx_dev(c1l) + xlogx_dev(n_r) - xlogx_dev(c0r) - xlogx_dev(c1r)) * inv_n;
        const {REAL} gain = h_full - h_split;
        if (gain > best) best = gain;
    }
    const {REAL} best_gain = block_max_d(best, s_d);
    if (best_gain <= 0) { if (t == 0) verdict[c] = REJECTED; return; }

    if (t == 0) {
        const {REAL} p_value = fmin((double)1, analytic_p_value_dev(best_gain, n, 2) * (double)(n_cand > 1 ? n_cand : 1));
        verdict[c] = (p_value < alpha) ? ACCEPTED : REJECTED;
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


# The static version sizes its three per-thread arrays for _MAX_THREADS (24 KB per block) although the launch uses 64..256 threads, which caps the resident blocks
# per SM (measured occupancy 9%). The dynamic version takes 24 bytes per launched thread from the dynamic shared memory; the decision is the same code.
_STATIC_SHARED = "    __shared__ long long s_ll[_MAX_T];\n" "    __shared__ long long s_pre[_MAX_T];\n" "    __shared__ {REAL} s_d[_MAX_T];\n"
_DYN_SHARED = (
    "    extern __shared__ unsigned char smem_raw[];\n"
    "    long long* s_ll = (long long*)smem_raw;\n"
    "    long long* s_pre = s_ll + blockDim.x;\n"
    "    {REAL}* s_d = (double*)(s_pre + blockDim.x);\n"
)
_KERNEL_HEAD = 'extern "C" __global__ void root_decision_packed('
_ROOT_HELPERS, _kernel_sep, _kernel_rest = _ROOT_SRC.partition(_KERNEL_HEAD)
if not (_kernel_sep and _STATIC_SHARED in _kernel_rest):
    raise RuntimeError("root kernel layout changed")
_ROOT_DYN_KERNEL = (_kernel_sep + _kernel_rest).replace(_KERNEL_HEAD, 'extern "C" __global__ void root_decision_packed_dyn(', 1).replace(_STATIC_SHARED, _DYN_SHARED, 1)


def _mods(cp: Any, max_threads: int) -> dict:
    """Both kernels compiled once, double throughout (intentional: the decision compares p-values and gains with a threshold)."""
    with _CACHE_LOCK:
        if "f64" not in _MODULES:
            # Intentional float64: the root decision compares the analytic p-value with alpha at full precision
            src = (GAMMA_SRC + _ROOT_SRC + _ROOT_DYN_KERNEL).replace("{REAL}", "double")
            src = src.replace("_MAX_T", str(_MAX_THREADS))
            src = src.replace("ACCEPTED", str(ACCEPTED)).replace("REJECTED", str(REJECTED)).replace("UNDECIDED", str(UNDECIDED))
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES["f64"] = {"root_decision_packed": mod.get_function("root_decision_packed"), "root_decision_packed_dyn": mod.get_function("root_decision_packed_dyn")}
        return _MODULES["f64"]  # type: ignore[no-any-return]


def _pow2_threads(kern: Any, work_items: int) -> int:
    """A power-of-two block size from the device's occupancy (``threads_for``), at least a warp and at most the static shared arrays."""
    t = max(32, min(_MAX_THREADS, int(threads_for(kern, work_items))))
    return 1 << (t.bit_length() - 1)


def root_decision_packed_dev(bits: np.ndarray, m: np.ndarray, forb: np.ndarray, n_forb: np.ndarray, min_split_size: int, alpha: float,
                             analytic_min_n: int, analytic_min_cell: float, *, variant: str = "dyn") -> "np.ndarray | None":
    """Device root verdicts of ``C`` columns: ``bits`` is ``(C, W)`` uint64 (weighted-cell packed streams, as ``dedup_label_bits`` writes them), ``m`` the point
    counts, ``forb`` ``(C, F)`` int64 sorted boundaries with ``n_forb`` valid per column. Returns int32 verdicts (ACCEPTED, REJECTED or UNDECIDED per column),
    or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    if min_split_size < 1:
        raise ValueError("min_split_size must be at least 1")
    try:
        import cupy as cp
    except Exception as exc:
        logger.debug("root_decision_packed_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    bits_h = np.ascontiguousarray(bits, dtype=np.uint64)
    n_cols, W = int(bits_h.shape[0]), int(bits_h.shape[1])
    forb_h = np.ascontiguousarray(np.asarray(forb).reshape(n_cols, -1), dtype=np.int64)
    if forb_h.shape[1] == 0:
        forb_h = np.zeros((n_cols, 1), dtype=np.int64)
    if n_cols == 0:
        return np.empty(0, dtype=np.int32)
    d_bits = cp.asarray(bits_h)
    d_m = cp.asarray(np.ascontiguousarray(m, dtype=np.int64))
    d_forb = cp.asarray(forb_h)
    d_nf = cp.asarray(np.ascontiguousarray(n_forb, dtype=np.int64))
    out = cp.empty(n_cols, dtype=cp.int32)
    if variant not in ("static", "dyn"):
        raise ValueError("variant must be 'static' or 'dyn'")
    mods = _mods(cp, _MAX_THREADS)
    kern = mods["root_decision_packed" if variant == "static" else "root_decision_packed_dyn"]
    t = _pow2_threads(mods["root_decision_packed"], max(W, 1))
    shared = 0 if variant == "static" else 24 * t  # three per-thread arrays of 8 bytes each, sized by the launched block
    kern((n_cols,), (t,), (d_bits, np.int64(W), d_m, d_forb, np.int64(forb_h.shape[1]), d_nf, np.int64(min_split_size),
                           np.float64(alpha), np.int64(analytic_min_n), np.float64(analytic_min_cell), out), shared_mem=shared)  # Intentional float64: the twin's statistic is compared with the host at double precision
    return cp.asnumpy(out)  # type: ignore[no-any-return]


__all__ = ["root_decision_packed_dev", "ACCEPTED", "REJECTED", "UNDECIDED"]
