"""Device twins of the sorted-value steps of the honest bycol MDLP null (``_mdlp_honest_bycol_njit``).

Kernels, each fused (one launch per step, one block per column or per table):

* ``supervised_edges_branch`` + ``supervised_edges_dedup`` -- ``_supervised_edges_sorted``. The cut-bin sizes come from a block-wide
  binary search over the sorted column; the merged cut set is sorted on the device by ``_gpu_bitonic_rank.sort_rows`` and deduplicated.
* ``joint_from_sorted`` -- ``_joint_from_sorted``: a shared-memory histogram of (bin, class) over the sorted values.
* ``joint_from_bits`` -- ``_joint_from_bits``: bin boundaries by binary search, one-counts by popcount over the packed 0/1 labels.
* ``occupied_rows`` -- ``_occupied_rows``: rows of a joint table with a nonzero count.
* ``codes_at_rows_nan`` -- ``_codes_at_rows_nan``: the bin code of each evaluation row, or the NaN code.

``_mi_from_joint`` is not ported here: ``_mah_twin_gpu.mi_from_joint_dev`` is its device twin and is reused by the callers.

Type-generic source: ``{REAL}`` is the type of the sorted values (crit dtype); the cut and edge vectors are double at full precision, because
they are compared with the values exactly. Counts and indices are integers. Block sizes come from ``threads_for``. Every wrapper returns ``None``
without a usable CUDA device, and ``None`` for a table whose histogram does not fit the 48 KB shared-memory budget.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_bitonic_rank import sort_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SHARED_BUDGET = 48 * 1024

_SRC = r"""
__device__ __forceinline__ unsigned long long popc_range(const unsigned long long* w, long long start, long long stop)
{
    if (stop <= start) return 0ULL;
    unsigned long long total = 0ULL;
    const long long w0 = start >> 6, w1 = (stop - 1) >> 6;
    for (long long q = w0; q <= w1; ++q) {
        unsigned long long word = w[q];
        const int lo = (q == w0) ? (int)(start & 63) : 0;
        const int hi = (q == w1) ? (int)(((stop - 1) & 63) + 1) : 64;
        if (lo > 0) word = (word >> lo) << lo;
        if (hi < 64) word &= (1ULL << hi) - 1ULL;
        total += (unsigned long long)__popcll(word);
    }
    return total;
}

// One block per column. Bin b of the cut set holds the sorted values from cut[b-1] up to cut[b]; cmax is the largest bin.
// The merged candidate row is cuts ++ q_refine (padded with +inf to N) and goes to the bitonic sort; flag 0 = fallback edges, 1 = cuts, 2 = merged.
extern "C" __global__ void supervised_edges_branch(const {REAL}* __restrict__ xs, const double* __restrict__ cuts, const int* __restrict__ kc,
                                                   const double* __restrict__ qf, const int* __restrict__ kf,
                                                   const double* __restrict__ qr, const int* __restrict__ kr,
                                                   const long long n, const int KC, const int KF, const int KR, const int KO, const int N,
                                                   double* __restrict__ out, int* __restrict__ outlen, int* __restrict__ flag, double* __restrict__ M)
{
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const double INF = __longlong_as_double(0x7FF0000000000000LL);
    const {REAL}* x = xs + (long long)c * n;
    double* o = out + (long long)c * KO;
    double* m = M + (long long)c * N;
    const int k = kc[c];
    if (k == 0) {
        if (tid == 0) { flag[c] = 0; outlen[c] = kf[c]; }
        for (int i = tid; i < kf[c]; i += bd) o[i] = qf[(long long)c * KF + i];
        for (int i = tid; i < N; i += bd) m[i] = INF;
        return;
    }
    extern __shared__ int sh[];
    int* pos = sh;
    int* cmax = sh + KC + 1;
    if (tid == 0) *cmax = 0;
    __syncthreads();
    for (int b = tid; b <= k; b += bd) {
        long long p = n;
        if (b < k) {
            const double cv = cuts[(long long)c * KC + b];  // Intentional float64: cut compared with the values at full precision
            long long lo = 0, hi = n;
            while (lo < hi) {
                const long long mid = (lo + hi) / 2;
                if ((double)x[mid] < cv) lo = mid + 1; else hi = mid;
            }
            p = lo;
        }
        pos[b] = (int)p;
    }
    __syncthreads();
    for (int b = tid; b <= k; b += bd) {
        const int prev = (b == 0) ? 0 : pos[b - 1];
        atomicMax(cmax, pos[b] - prev);
    }
    __syncthreads();
    // host: (1.0 - 1.0 / (2.0 * 5)) is the largest bin share a cut set may leave before the refinement is merged in
    const double thr = (1.0 - 1.0 / (2.0 * 5));  // Intentional float64: share threshold compared with the bin sizes
    const bool keep_cuts = ((double)(*cmax) <= thr * (double)n) || (kr[c] == 0);
    if (keep_cuts) {
        for (int i = tid; i < k; i += bd) o[i] = cuts[(long long)c * KC + i];
        if (tid == 0) { flag[c] = 1; outlen[c] = k; }
        for (int i = tid; i < N; i += bd) m[i] = INF;
    } else {
        const int L = k + kr[c];
        for (int i = tid; i < N; i += bd) {
            if (i < k) m[i] = cuts[(long long)c * KC + i];
            else if (i < L) m[i] = qr[(long long)c * KR + (i - k)];
            else m[i] = INF;
        }
        if (tid == 0) { flag[c] = 2; outlen[c] = L; }
    }
}

// One block per column with flag 2: the sorted merged row (valid entries first) is compacted to its distinct values.
// Entry i is kept when it differs from its predecessor; its output slot is the number of kept entries before it (O(N) per thread, N small).
// dtype-ok: M and out are allocated as double in this module right before the launch (cp.full / cp.zeros dtype=double), the cut vectors are padded as double
extern "C" __global__ void supervised_edges_dedup(const double* __restrict__ M, const int* __restrict__ flag, const int* __restrict__ merged_len,
                                                  const int N, const int KO, double* __restrict__ out, int* __restrict__ outlen)
{
    const int c = blockIdx.x;
    if (flag[c] != 2) return;
    const double* m = M + (long long)c * N;
    double* o = out + (long long)c * KO;
    const int L = merged_len[c];
    for (int i = threadIdx.x; i < L; i += blockDim.x) {
        int cnt = 0;
        for (int j = 0; j < i; ++j) cnt += (j == 0 || m[j] != m[j - 1]) ? 1 : 0;
        if (i == 0 || m[i] != m[i - 1]) o[cnt] = m[i];
    }
    if (threadIdx.x == 0) {
        int t = 0;
        for (int j = 0; j < L; ++j) t += (j == 0 || m[j] != m[j - 1]) ? 1 : 0;
        outlen[c] = t;
    }
}

// One block per table b: histogram of (bin, class) in shared memory; the bin is the number of edges at or below the value.
extern "C" __global__ void joint_from_sorted(const {REAL}* __restrict__ xs, const int* __restrict__ ys, const double* __restrict__ edges,
                                             const int* __restrict__ ne, const long long n, const int EK, const int NX, const int NY,
                                             long long* __restrict__ joint)
{
    extern __shared__ int hist[];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const int ntab = NX * NY;
    for (int t = tid; t < ntab; t += bd) hist[t] = 0;
    __syncthreads();
    const {REAL}* x = xs + (long long)b * n;
    const int* y = ys + (long long)b * n;
    const double* e = edges + (long long)b * EK;  // Intentional float64: edge vector compared with the values at full precision
    const int nb = ne[b];
    for (long long i = tid; i < n; i += bd) {
        const double v = (double)x[i];
        int lo = 0, hi = nb;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (e[mid] <= v) lo = mid + 1; else hi = mid;
        }
        atomicAdd(&hist[lo * NY + y[i]], 1);
    }
    __syncthreads();
    long long* jt = joint + (long long)b * ntab;
    for (int t = tid; t < ntab; t += bd) jt[t] = (long long)hist[t];
}

// One block per table b: bin ends by binary search over the sorted values; ones of a bin are a popcount over its run of packed labels.
extern "C" __global__ void joint_from_bits(const {REAL}* __restrict__ xs, const unsigned long long* __restrict__ bits, const double* __restrict__ edges,
                                           const int* __restrict__ ne, const long long n, const int EK, const int NX, const int NY, const int NW,
                                           long long* __restrict__ joint)
{
    extern __shared__ long long stop[];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const {REAL}* x = xs + (long long)b * n;
    const unsigned long long* w = bits + (long long)b * NW;
    const double* e = edges + (long long)b * EK;  // Intentional float64: edge vector compared with the values at full precision
    const int nb = ne[b];
    const int nbins = nb + 1;
    for (int t = tid; t < nbins; t += bd) {
        long long p = n;
        if (t < nb) {
            long long lo = 0, hi = n;
            while (lo < hi) {
                const long long mid = (lo + hi) >> 1;
                if ((double)x[mid] < e[t]) lo = mid + 1; else hi = mid;
            }
            p = lo;
        }
        stop[t] = p;
    }
    long long* jt = joint + (long long)b * NX * NY;
    __syncthreads();
    for (int t = tid; t < NX * NY; t += bd) jt[t] = 0;
    __syncthreads();
    for (int t = tid; t < nbins; t += bd) {
        const long long start = (t == 0) ? 0 : stop[t - 1];
        const long long stp = stop[t];
        const long long ones = (long long)popc_range(w, start, stp);
        if (NY > 1) {
            jt[t * NY + 0] = (stp - start) - ones;
            jt[t * NY + 1] = ones;
        } else {
            jt[t * NY] = stp - start;
        }
    }
}

// One block per table: the rows of joint[b] (nx[b] of them) with a nonzero sum.
// coalescing-ok: one block per table, threads walk the table contiguously
extern "C" __global__ void occupied_rows(const long long* __restrict__ joint, const int* __restrict__ nx, const int NX, const int NY,
                                         long long* __restrict__ out)
{
    __shared__ int cnt;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    if (tid == 0) cnt = 0;
    __syncthreads();
    const long long* jt = joint + (long long)b * NX * NY;
    for (int a = tid; a < nx[b]; a += bd) {
        long long s = 0;
        for (int c = 0; c < NY; ++c) s += jt[a * NY + c];
        if (s > 0) atomicAdd(&cnt, 1);
    }
    __syncthreads();
    if (tid == 0) out[b] = (long long)cnt;
}

// One block per column b: out[b, t] = number of edges <= col[rows[t]], or nb_reg[b] where the row was NaN before the fill.
extern "C" __global__ void codes_at_rows_nan(const {REAL}* __restrict__ col, const unsigned char* __restrict__ nan_rows,
                                             const long long* __restrict__ rows, const long long m, const long long n, const double* __restrict__ cuts,
                                             const int* __restrict__ ne, const int EK, const long long* __restrict__ nb_reg, long long* __restrict__ out)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const {REAL}* x = col + (long long)b * n;
    const unsigned char* nr = nan_rows + (long long)b * n;
    const double* cu = cuts + (long long)b * EK;  // Intentional float64: cut vector compared with the values at full precision
    const int nc = ne[b];
    long long* o = out + (long long)b * m;
    for (long long t = tid; t < m; t += bd) {
        const long long r = rows[t];
        if (nr[r]) { o[t] = nb_reg[b]; continue; }
        const double v = (double)x[r];
        int lo = 0, hi = nc;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (cu[mid] <= v) lo = mid + 1; else hi = mid;
        }
        o[t] = (long long)lo;
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernels(cp: Any, real: str) -> dict:
    """The kernels for one value type (``"double"`` or ``"float"``), compiled once per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real)
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            names = ("supervised_edges_branch", "supervised_edges_dedup", "joint_from_sorted", "joint_from_bits", "occupied_rows", "codes_at_rows_nan")
            _MODULES[real] = {nm: mod.get_function(nm) for nm in names}
        return _MODULES[real]  # type: ignore[no-any-return]


def _device() -> Any:
    """``cupy`` when a usable device exists and the run allows the GPU, else ``None``."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    try:
        import cupy as cp
    except Exception as exc:
        logger.debug("_device: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    return cp


def _real_name(values: np.ndarray) -> "tuple[str, np.dtype]":
    """The device type name and the numpy dtype of the sorted values: float32 or double."""
    if np.dtype(values.dtype) == np.float32:
        return "float", np.dtype(np.float32)
    return "double", np.dtype(np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision


def _pad(arrs: list, width: int, dtype: Any) -> "tuple[np.ndarray, np.ndarray]":
    """``(matrix, lengths)``: the vectors as rows of a ``(len(arrs), max(1, width))`` matrix, zero-padded, and their int32 lengths."""
    host = np.zeros((len(arrs), max(1, width)), dtype=dtype)
    lens = np.zeros(len(arrs), dtype=np.int32)
    for i, a in enumerate(arrs):
        a = np.asarray(a, dtype=dtype)
        host[i, : a.shape[0]] = a
        lens[i] = a.shape[0]
    return host, lens


def _ceil_pow2(v: int) -> int:
    """Return the smallest power of two that is at least ``v`` and at least 2."""
    p = 2
    while p < v:
        p *= 2
    return p


def supervised_edges_sorted_dev(xsrt: np.ndarray, cuts: list, q_fallback: list, q_refine: list) -> "list[np.ndarray] | None":
    """Device ``_supervised_edges_sorted`` for ``C`` columns: ``xsrt`` is ``(C, n)`` with each row sorted, the rest are per-column vectors. Returns the edge vectors."""
    cp = _device()
    if cp is None:
        return None
    real, dt = _real_name(np.asarray(xsrt))
    xs_h = np.ascontiguousarray(xsrt, dtype=dt)
    C, n = int(xs_h.shape[0]), int(xs_h.shape[1])
    kc_h = np.asarray([len(a) for a in cuts], dtype=np.int32)
    kr_h = np.asarray([len(a) for a in q_refine], dtype=np.int32)
    KC = max(1, int(kc_h.max(initial=0)))
    KF = max(1, max((len(a) for a in q_fallback), default=0))
    KR = max(1, int(kr_h.max(initial=0)))
    KO = max(1, KF, KC, KC + KR)
    N = _ceil_pow2(max(2, KC + KR))
    d_cuts_h, _ = _pad(cuts, KC, np.float64)  # Intentional float64: cut vectors enter the device at double precision
    d_qf_h, kf_h = _pad(q_fallback, KF, np.float64)  # Intentional float64: fallback edge vectors at double precision
    d_qr_h, _ = _pad(q_refine, KR, np.float64)  # Intentional float64: refinement edge vectors at double precision
    ker = _kernels(cp, real)
    d_x = cp.asarray(xs_h)
    d_cuts, d_kc = cp.asarray(d_cuts_h), cp.asarray(kc_h)
    d_qf, d_kf = cp.asarray(d_qf_h), cp.asarray(kf_h)
    d_qr, d_kr = cp.asarray(d_qr_h), cp.asarray(kr_h)
    out = cp.zeros((C, KO), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    outlen = cp.zeros(C, dtype=cp.int32)
    flag = cp.zeros(C, dtype=cp.int32)
    M = cp.full((C, N), np.inf, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kA = ker["supervised_edges_branch"]
    tA = threads_for(kA, KC + 1)
    kA((C,), (tA,), (d_x, d_cuts, d_kc, d_qf, d_kf, d_qr, d_kr, np.int64(n), np.int32(KC), np.int32(KF), np.int32(KR), np.int32(KO), np.int32(N),
                     out, outlen, flag, M), shared_mem=(KC + 2) * 4)
    sort_rows(cp, M, N)
    mlen = cp.asarray(kc_h + kr_h)
    kB = ker["supervised_edges_dedup"]
    tB = threads_for(kB, N)
    kB((C,), (tB,), (M, flag, mlen, np.int32(N), np.int32(KO), out, outlen))
    o_h = cp.asnumpy(out)
    l_h = cp.asnumpy(outlen)
    return [o_h[c, : int(l_h[c])].copy() for c in range(C)]


def joint_from_sorted_dev(xsrt: np.ndarray, ysrt: np.ndarray, edges: list, n_y: int) -> "list[np.ndarray] | None":
    """Device ``_joint_from_sorted`` for ``B`` tables: ``xsrt`` and ``ysrt`` are ``(B, n)``; table ``b`` is ``(len(edges[b]) + 1, n_y)`` int64."""
    cp = _device()
    if cp is None:
        return None
    real, dt = _real_name(np.asarray(xsrt))
    xs_h = np.ascontiguousarray(xsrt, dtype=dt)
    ys_h = np.ascontiguousarray(ysrt, dtype=np.int32)
    B, n = int(xs_h.shape[0]), int(xs_h.shape[1])
    ne_h = np.asarray([len(e) for e in edges], dtype=np.int32)
    EK = max(1, int(ne_h.max(initial=0)))
    NX = EK + 1
    if NX * n_y * 4 > _SHARED_BUDGET:
        return None
    e_h, _ = _pad(edges, EK, np.float64)  # Intentional float64: edge vectors compared with the values at full precision
    ker = _kernels(cp, real)
    joint = cp.zeros((B, NX, n_y), dtype=cp.int64)
    k = ker["joint_from_sorted"]
    t = threads_for(k, n)
    k((B,), (t,), (cp.asarray(xs_h), cp.asarray(ys_h), cp.asarray(e_h), cp.asarray(ne_h), np.int64(n), np.int32(EK), np.int32(NX), np.int32(n_y),
                   joint), shared_mem=NX * n_y * 4)
    j_h = cp.asnumpy(joint)
    return [j_h[b, : int(ne_h[b]) + 1].copy() for b in range(B)]


def joint_from_bits_dev(xsrt: np.ndarray, raw_bits: np.ndarray, edges: list, n_y: int) -> "list[np.ndarray] | None":
    """Device ``_joint_from_bits`` for ``B`` tables: ``xsrt`` is ``(B, n)`` sorted, ``raw_bits`` is ``(B, (n + 63) // 64)`` uint64 packed 0/1 labels in
    sorted order (bit ``p & 63`` of word ``p >> 6`` is position ``p``); table ``b`` is ``(len(edges[b]) + 1, n_y)`` int64."""
    cp = _device()
    if cp is None:
        return None
    real, dt = _real_name(np.asarray(xsrt))
    xs_h = np.ascontiguousarray(xsrt, dtype=dt)
    bits_h = np.ascontiguousarray(raw_bits, dtype=np.uint64)
    B, n = int(xs_h.shape[0]), int(xs_h.shape[1])
    NW = int(bits_h.shape[1])
    ne_h = np.asarray([len(e) for e in edges], dtype=np.int32)
    EK = max(1, int(ne_h.max(initial=0)))
    NX = EK + 1
    if NX * 8 > _SHARED_BUDGET:
        return None
    e_h, _ = _pad(edges, EK, np.float64)  # Intentional float64: edge vectors compared with the values at full precision
    ker = _kernels(cp, real)
    joint = cp.zeros((B, NX, n_y), dtype=cp.int64)
    k = ker["joint_from_bits"]
    t = threads_for(k, NX)
    k((B,), (t,), (cp.asarray(xs_h), cp.asarray(bits_h), cp.asarray(e_h), cp.asarray(ne_h), np.int64(n), np.int32(EK), np.int32(NX),
                   np.int32(n_y), np.int32(NW), joint), shared_mem=NX * 8)
    j_h = cp.asnumpy(joint)
    return [j_h[b, : int(ne_h[b]) + 1].copy() for b in range(B)]


def occupied_rows_dev(joint: np.ndarray, n_x: np.ndarray) -> "np.ndarray | None":
    """Device ``_occupied_rows`` for ``B`` tables: ``joint`` is ``(B, NX, NY)`` int64 and ``n_x[b]`` the rows of table ``b``; returns int64 counts."""
    cp = _device()
    if cp is None:
        return None
    j_h = np.ascontiguousarray(joint, dtype=np.int64)
    B, NX, NY = int(j_h.shape[0]), int(j_h.shape[1]), int(j_h.shape[2])
    nx_h = np.ascontiguousarray(n_x, dtype=np.int32)
    out = cp.zeros(B, dtype=cp.int64)
    ker = _kernels(cp, "double")
    k = ker["occupied_rows"]
    t = threads_for(k, NX)
    k((B,), (t,), (cp.asarray(j_h), cp.asarray(nx_h), np.int32(NX), np.int32(NY), out))
    return cp.asnumpy(out)  # type: ignore[no-any-return]


def codes_at_rows_nan_dev(col: np.ndarray, nan_rows: np.ndarray, rows: np.ndarray, cuts: list, nb_reg: np.ndarray) -> "np.ndarray | None":
    """Device ``_codes_at_rows_nan`` for ``B`` columns sharing the evaluation rows: ``col`` and ``nan_rows`` are ``(B, n)``, ``cuts`` the per-column
    edge vectors, ``nb_reg[b]`` the NaN code of column ``b``; returns ``(B, m)`` int64 codes."""
    cp = _device()
    if cp is None:
        return None
    real, dt = _real_name(np.asarray(col))
    col_h = np.ascontiguousarray(col, dtype=dt)
    nan_h = np.ascontiguousarray(nan_rows, dtype=np.uint8)
    rows_h = np.ascontiguousarray(rows, dtype=np.int64)
    B, n = int(col_h.shape[0]), int(col_h.shape[1])
    m = int(rows_h.shape[0])
    ne_h = np.asarray([len(c) for c in cuts], dtype=np.int32)
    EK = max(1, int(ne_h.max(initial=0)))
    c_h, _ = _pad(cuts, EK, np.float64)  # Intentional float64: cut vectors compared with the values at full precision
    nb_h = np.ascontiguousarray(nb_reg, dtype=np.int64)
    ker = _kernels(cp, real)
    out = cp.zeros((B, m), dtype=cp.int64)
    k = ker["codes_at_rows_nan"]
    t = threads_for(k, m)
    k((B,), (t,), (cp.asarray(col_h), cp.asarray(nan_h), cp.asarray(rows_h), np.int64(m), np.int64(n), cp.asarray(c_h), cp.asarray(ne_h),
                   np.int32(EK), cp.asarray(nb_h), out))
    return cp.asnumpy(out)  # type: ignore[no-any-return]


__all__ = [
    "codes_at_rows_nan_dev",
    "joint_from_bits_dev",
    "joint_from_sorted_dev",
    "occupied_rows_dev",
    "supervised_edges_sorted_dev",
]
