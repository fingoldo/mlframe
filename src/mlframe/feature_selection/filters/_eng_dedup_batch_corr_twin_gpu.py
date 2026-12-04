"""GPU twins of ``_mrmr_fit_impl._eng_dedup_batch_corr.average_ranks_many`` and ``masked_abs_spearman_many``: average ranks of a batch of columns, and the masked absolute Spearman of one column against a batch.

``average_ranks_many_dev`` is the device sort and average-rank pair of ``_gpu_bitonic_rank`` over the batch rows, so ties share the mean rank.

``masked_abs_spearman_many_dev`` runs three kernels in one module. ``masked_compact`` (one block per column) gathers the rows finite in both columns into a padded row, with a serial scan by thread 0 and the padding written in parallel. The compacted rows are then sorted and ranked by ``_gpu_bitonic_rank``. ``masked_spearman_stats`` (one block per column) computes the means, the constant-column test, the rank covariance and the absolute correlation with block reductions in double, the way the host does.

Type-generic source: ``{REAL}`` is the type of the input columns. Statistics and the rank values are double (``acc_t``), because the rank correlation is compared with a threshold. Selection equivalence is the bar.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_bitonic_rank import pad_rows, rank_rows, sort_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
typedef {ACC} acc_t; // Intentional float64: the masked moments and the rank covariance are accumulated in double, as the host does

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

extern "C" __global__ void masked_compact(const {REAL}* __restrict__ a, const int* __restrict__ fin_a, const {REAL}* __restrict__ others,
        const int n, const int N, acc_t* __restrict__ AM, acc_t* __restrict__ BM, acc_t* __restrict__ AMO, acc_t* __restrict__ BMO,
        int* __restrict__ lens)
{
    const int k = blockIdx.x;
    const int tid = threadIdx.x, bd = blockDim.x;
    acc_t* am = AM + (long long)k * N;
    acc_t* bm = BM + (long long)k * N;
    for (int i = tid; i < N; i += bd) {
        am[i] = (acc_t)__longlong_as_double(0x7FF0000000000000LL);
        bm[i] = (acc_t)__longlong_as_double(0x7FF0000000000000LL);
    }
    __syncthreads();
    if (tid == 0) {
        const {REAL}* b = others + (long long)k * n;
        int m = 0;
        for (int i = 0; i < n; ++i) {
            const {REAL} bi = b[i];
            if (fin_a[i] && isfinite((acc_t)bi)) {
                am[m] = (acc_t)a[i];
                bm[m] = (acc_t)bi;
                ++m;
            }
        }
        lens[k] = m;
    }
    __syncthreads();
    for (int i = tid; i < N; i += bd) {
        AMO[(long long)k * N + i] = am[i];
        BMO[(long long)k * N + i] = bm[i];
    }
}

extern "C" __global__ void masked_spearman_stats(const acc_t* __restrict__ AMO, const acc_t* __restrict__ BMO, const acc_t* __restrict__ RA,
        const acc_t* __restrict__ RB, const int* __restrict__ lens, const int N, const acc_t rel_tol, acc_t* __restrict__ out)
{
    extern __shared__ unsigned char smem[];
    acc_t* red = (acc_t*)smem;
    const int k = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    const int m = lens[k];
    const acc_t* am = AMO + (long long)k * N;
    const acc_t* bm = BMO + (long long)k * N;
    const acc_t* ra = RA + (long long)k * N;
    const acc_t* rb = RB + (long long)k * N;
    if (tid == 0) out[k] = -1;
    if (m < 8) return;
    const acc_t md = (acc_t)m;
    acc_t sa = 0, sb = 0;
    for (int i = tid; i < m; i += bd) { sa += am[i]; sb += bm[i]; }
    const acc_t ma = block_sum(sa, red) / md;
    const acc_t mb = block_sum(sb, red) / md;
    acc_t va = 0, vb = 0;
    for (int i = tid; i < m; i += bd) {
        va += (am[i] - ma) * (am[i] - ma);
        vb += (bm[i] - mb) * (bm[i] - mb);
    }
    va = block_sum(va, red);
    vb = block_sum(vb, red);
    acc_t xa = 0, xb = 0;
    for (int i = tid; i < m; i += bd) {
        const acc_t aa = am[i] < 0 ? -am[i] : am[i];
        const acc_t bb = bm[i] < 0 ? -bm[i] : bm[i];
        if (aa > xa) xa = aa;
        if (bb > xb) xb = bb;
    }
    xa = block_max(xa, red);
    xb = block_max(xb, red);
    if (sqrt(va / md) <= rel_tol * xa || sqrt(vb / md) <= rel_tol * xb) return;
    acc_t mra_p = 0, mrb_p = 0;
    for (int i = tid; i < m; i += bd) { mra_p += ra[i]; mrb_p += rb[i]; }
    const acc_t mra = block_sum(mra_p, red) / md;
    const acc_t mrb = block_sum(mrb_p, red) / md;
    acc_t sab = 0, saa = 0, sbb = 0;
    for (int i = tid; i < m; i += bd) {
        const acc_t da = ra[i] - mra, db = rb[i] - mrb;
        sab += da * db;
        saa += da * da;
        sbb += db * db;
    }
    sab = block_sum(sab, red);
    saa = block_sum(saa, red);
    sbb = block_sum(sbb, red);
    if (tid == 0) {
        if (sqrt(saa / md) <= (acc_t)1e-12 || sqrt(sbb / md) <= (acc_t)1e-12) return;
        out[k] = fabs(sab / sqrt(saa * sbb));
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()
_NP_REAL = {"double": np.float64, "float": np.float32}  # Intentional float64: the double entry is the float64 criterion type


def _kernels(cp: Any, real: str) -> dict:
    """The compaction and statistics kernels compiled for ``real``, one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")  # Intentional float64: accumulator type
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES[real] = {n: mod.get_function(n) for n in ("masked_compact", "masked_spearman_stats")}
        return _MODULES[real]  # type: ignore[no-any-return]


def _block(threads: int) -> int:
    """The largest power of two not above ``threads``."""
    b = 1
    while b * 2 <= max(1, threads):
        b *= 2
    return b


def average_ranks_many_dev(cols: Any, real: str = "double", variant: str = "bitonic") -> "np.ndarray | None":
    """Device twin of ``average_ranks_many``: ``out[k]`` = average 1-based ranks of the all-finite column ``cols[k]``, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    if len(cols) == 0:
        return np.zeros((0, 0), dtype=np.float64)  # Intentional float64: statistic output kept in double precision
    n = int(cols[0].shape[0])
    if variant == "argsort":
        # kept, not the default (measured 200 ms against 179 ms for the bitonic network on 8 columns x 1M rows, GTX 1050 Ti): library radix argsort of the (k, n) batch and the tie runs by running max / min of the run boundaries: no padding to a power of two, no compare-exchange network
        # Intentional float64: ranks are compared at the width pandas ranks have
        X = cp.stack([cp.asarray(c, dtype=cp.float64) for c in cols])
        order = cp.argsort(X, axis=1)
        srt = cp.take_along_axis(X, order, axis=1)
        new_run = cp.ones(X.shape, dtype=cp.bool_)
        new_run[:, 1:] = srt[:, 1:] != srt[:, :-1]
        k_rows = int(X.shape[0])
        run_id = cp.cumsum(new_run, axis=1, dtype=cp.int64) - 1  # the tie run of every sorted position
        flat = (run_id + cp.arange(k_rows, dtype=cp.int64)[:, None] * n).ravel()
        run_len = cp.bincount(flat, minlength=k_rows * n).reshape(k_rows, n)
        run_first = cp.cumsum(run_len, axis=1) - run_len  # first sorted position of each run
        first = cp.take_along_axis(run_first, run_id, axis=1)
        last = first + cp.take_along_axis(run_len, run_id, axis=1) - 1
        rank_sorted = 0.5 * (first + last + 2).astype(cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        out = cp.empty(X.shape, dtype=cp.float64)
        out[cp.arange(k_rows)[:, None], order] = rank_sorted
        return out.get()  # type: ignore[no-any-return]
    if hasattr(cols[0], "__cuda_array_interface__"):
        # columns already on the device: the padded matrix is filled there, nothing goes through the host
        N = 2
        while N < n:
            N *= 2
        M = cp.full((len(cols), N), cp.inf, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        for i, c in enumerate(cols):
            M[i, :n] = cp.asarray(c, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        lens = cp.full(len(cols), n, dtype=cp.int32)
    else:
        host = [np.ascontiguousarray(c, dtype=_NP_REAL[real]) for c in cols]
        M, lens, N = pad_rows(cp, host)
    orig = M.copy()
    sort_rows(cp, M, N)
    ranks = rank_rows(cp, M, orig, lens, N)
    return ranks[:, :n].get()  # type: ignore[no-any-return]


def masked_abs_spearman_many_dev(a: np.ndarray, fin_a: np.ndarray, others: Any, rel_tol: float, real: str = "double") -> "np.ndarray | None":
    """Device twin of ``masked_abs_spearman_many``: ``out[k]`` = |Spearman| of ``a`` and ``others[k]`` over the rows finite in both, or ``-1`` for a skipped pair.

    ``None`` without a usable device.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    K_ = _kernels(cp, real)
    a_d = cp.asarray(np.ascontiguousarray(a, dtype=_NP_REAL[real]))
    fin_d = cp.asarray(np.ascontiguousarray(fin_a, dtype=np.int32))
    oth = np.ascontiguousarray(np.asarray(others, dtype=_NP_REAL[real]))
    K, n = oth.shape
    oth_d = cp.asarray(oth)
    N = 2
    while N < n:
        N *= 2
    AM = cp.empty((K, N), dtype=cp.float64)  # Intentional float64: the compacted columns are sorted by the double bitonic helper
    BM = cp.empty((K, N), dtype=cp.float64)  # Intentional float64: as above
    AMO = cp.empty((K, N), dtype=cp.float64)  # Intentional float64: as above
    BMO = cp.empty((K, N), dtype=cp.float64)  # Intentional float64: as above
    lens = cp.zeros(K, dtype=cp.int32)
    t = threads_for(K_["masked_compact"], N)
    K_["masked_compact"]((K,), (t,), (a_d, fin_d, oth_d, cp.int32(n), cp.int32(N), AM, BM, AMO, BMO, lens))
    sort_rows(cp, AM, N)
    sort_rows(cp, BM, N)
    RA = rank_rows(cp, AM, AMO, lens, N)
    RB = rank_rows(cp, BM, BMO, lens, N)
    out = cp.empty(K, dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    bd = _block(threads_for(K_["masked_spearman_stats"], N))
    K_["masked_spearman_stats"]((K,), (bd,), (AMO, BMO, RA, RB, lens, cp.int32(N), cp.float64(rel_tol), out), shared_mem=8 * bd)  # Intentional float64: the twin's statistic is compared with the host at double precision
    return out.get()  # type: ignore[no-any-return]
