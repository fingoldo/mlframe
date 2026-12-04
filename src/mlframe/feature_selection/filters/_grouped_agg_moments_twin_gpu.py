"""GPU twin of the per-(group, numeric column) moments in ``_grouped_agg_fe.generate_grouped_agg_features``: the groupby mean and the sample standard deviation (``ddof=1``).

The host calls ``groupby(...)[num_col].mean()`` and ``.std(ddof=1)`` once per column. The twin takes the integer group codes (``-1`` for a missing key, which pandas drops) and the
numeric matrix, and does the grouping on the device: the rows are ordered by group code with a stable device argsort, the segment starts
of the sorted codes are found with a device comparison, and one block per segment runs the segmented reduction. Each block takes the mean over its non-NaN values of a column, then the
sum of squared deviations from it, so the sample variance is two-pass and does not cancel.

A group with no finite value gives a NaN mean; a group with fewer than two finite values gives a NaN standard deviation, as pandas does. The host maps these to 0 itself.

Type-generic source: ``{REAL}`` is the type of the numeric matrix, one compiled module per type; the moments are double (``{ACC}``), since the residuals of the host are formed in double.
Selection equivalence is the bar.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
typedef {ACC} acc_t; // Intentional float64: the segment means and variances are accumulated in double, as the host residuals are formed in double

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

// one block per segment s of the sorted rows (rows seg[s] .. seg[s+1]-1), one column at a time: out[s*C + c] = mean and sample std (ddof 1) of the non-NaN values
extern "C" __global__ void segment_moments_{REAL}(const {REAL}* __restrict__ Xs, const long long* __restrict__ seg, const long long C,
        acc_t* __restrict__ mean_out, acc_t* __restrict__ std_out)
{
    extern __shared__ acc_t red[];
    const long long s = blockIdx.x;
    const long long st = seg[s], en = seg[s + 1];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const acc_t nan_v = __longlong_as_double(0x7FF8000000000000LL);
    for (long long c = 0; c < C; ++c) {
        acc_t sum = 0, cnt = 0;
        for (long long i = st + tid; i < en; i += bd) {
            const acc_t x = (acc_t)Xs[i * C + c];
            if (x == x) {
                sum += x;
                cnt += 1;
            }
        }
        sum = block_sum(sum, red);
        cnt = block_sum(cnt, red);
        const acc_t mu = cnt > 0 ? sum / cnt : nan_v;
        acc_t ss = 0;
        for (long long i = st + tid; i < en; i += bd) {
            const acc_t x = (acc_t)Xs[i * C + c];
            if (x == x) {
                const acc_t d = x - mu;
                ss += d * d;
            }
        }
        ss = block_sum(ss, red);
        if (tid == 0) {
            mean_out[s * C + c] = cnt > 0 ? mu : nan_v;
            std_out[s * C + c] = cnt > 1 ? sqrt(ss / (cnt - 1)) : nan_v;
        }
    }
}

// tiled variant: a block covers CT adjacent columns of one segment at a time, adjacent threads read adjacent columns of a row, so the loads of the row-major block are coalesced
extern "C" __global__ void segment_moments_tiled_{REAL}(const {REAL}* __restrict__ Xs, const long long* __restrict__ seg, const long long C, const int CT,
        acc_t* __restrict__ mean_out, acc_t* __restrict__ std_out)
{
    extern __shared__ acc_t red[];
    const long long s = blockIdx.x;
    const long long st = seg[s], en = seg[s + 1];
    const int tid = threadIdx.x;
    const int cl = tid % CT, rl = tid / CT, RL = blockDim.x / CT;
    const acc_t nan_v = __longlong_as_double(0x7FF8000000000000LL);
    for (long long c0 = 0; c0 < C; c0 += CT) {
        const long long c = c0 + cl;
        const bool ok = c < C;
        acc_t sum = 0, cnt = 0;
        if (ok) {
            for (long long i = st + rl; i < en; i += RL) {
                const acc_t x = (acc_t)Xs[i * C + c];
                if (x == x) { sum += x; cnt += 1; }
            }
        }
        red[tid] = sum;
        __syncthreads();
        for (int r = RL / 2; r > 0; r >>= 1) {
            if (rl < r) red[tid] += red[tid + r * CT];
            __syncthreads();
        }
        const acc_t sum_t = red[cl];
        __syncthreads();
        red[tid] = cnt;
        __syncthreads();
        for (int r = RL / 2; r > 0; r >>= 1) {
            if (rl < r) red[tid] += red[tid + r * CT];
            __syncthreads();
        }
        const acc_t cnt_t = red[cl];
        __syncthreads();
        const acc_t mu = cnt_t > 0 ? sum_t / cnt_t : nan_v;
        acc_t ss = 0;
        if (ok) {
            for (long long i = st + rl; i < en; i += RL) {
                const acc_t x = (acc_t)Xs[i * C + c];
                if (x == x) { const acc_t d = x - mu; ss += d * d; }
            }
        }
        red[tid] = ss;
        __syncthreads();
        for (int r = RL / 2; r > 0; r >>= 1) {
            if (rl < r) red[tid] += red[tid + r * CT];
            __syncthreads();
        }
        if (rl == 0 && ok) {
            mean_out[s * C + c] = cnt_t > 0 ? mu : nan_v;
            std_out[s * C + c] = cnt_t > 1 ? sqrt(red[cl] / (cnt_t - 1)) : nan_v;
        }
        __syncthreads();
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str, tiled: bool = False) -> Any:
    """The segmented-moments kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type; ``tiled`` picks the coalesced variant."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")  # Intentional float64: accumulator type
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES[real] = (mod.get_function(f"segment_moments_{real}"), mod.get_function(f"segment_moments_tiled_{real}"))
        return _MODULES[real][1 if tiled else 0]


def _block(kern: Any, work: int) -> int:
    """Threads per block from the device, rounded down to a power of two (the block reduction needs one)."""
    t = max(32, int(threads_for(kern, max(1, int(work)))))
    return 1 << (t.bit_length() - 1)


def group_moments_dev(codes: np.ndarray, X: np.ndarray, real: str = "double", variant: str = "tiled") -> "tuple[np.ndarray, np.ndarray] | None":
    """Device twin of ``groupby(codes)[col].mean()`` and ``.std(ddof=1)`` for every column of ``X``.

    ``codes`` is ``(n,)`` integer group codes ``0 .. G-1``, with ``-1`` for a missing key (dropped, as pandas drops it); ``X`` is ``(n, C)``.
    Returns ``(mean, std)``, each ``(G, C)`` double with NaN for a group with no finite value (mean) or fewer than two (std), or ``None`` without a usable device.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    codes = np.asarray(codes.get() if hasattr(codes, "get") else codes, dtype=np.int64).ravel()
    X = X.get() if hasattr(X, "get") else np.asarray(X)
    C = int(X.shape[1])
    valid = np.flatnonzero(codes >= 0)
    G = int(codes[valid].max()) + 1 if valid.size else 0
    nan_out = np.full((G, C), np.nan, dtype=np.float64)  # Intentional float64: statistic output kept in double precision
    nv = int(valid.size)
    if nv == 0 or C == 0:
        return nan_out, nan_out.copy()
    dtype = cp.float64 if real == "double" else cp.float32  # Intentional float64: the twin's statistic is compared with the host at double precision
    codes_d = cp.asarray(codes[valid])
    rows_d = cp.asarray(valid.astype(np.int64))
    order = cp.argsort(codes_d, kind="stable")  # a stable radix order keeps the rows of a group in row order, as the (code, row) key sort did
    gcodes = codes_d[order]
    rws = rows_d[order]
    flags = cp.ones(nv, dtype=cp.bool_)
    flags[1:] = gcodes[1:] != gcodes[:-1]
    starts = cp.flatnonzero(flags).astype(cp.int64)
    S = int(starts.size)
    seg = cp.concatenate([starts, cp.asarray([nv], dtype=cp.int64)])
    gid = gcodes[starts]
    Xs = cp.ascontiguousarray(cp.asarray(X, dtype=dtype)[rws])
    mean_s = cp.empty((S, C), dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    std_s = cp.empty((S, C), dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    kern = _kernel(cp, real, variant == "tiled")
    t = _block(kern, nv)
    if variant == "tiled":
        ct = min(32, 1 << max(0, (C - 1).bit_length()), t)
        kern((S,), (t,), (Xs, seg, cp.int64(C), np.int32(ct), mean_s, std_s), shared_mem=t * 8)  # Intentional float64: shared accumulators are 8 bytes
    else:
        kern((S,), (t,), (Xs, seg, cp.int64(C), mean_s, std_s), shared_mem=t * 8)  # Intentional float64: shared accumulators are 8 bytes
    mean_g = cp.full((G, C), cp.nan, dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    std_g = cp.full((G, C), cp.nan, dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    mean_g[gid] = mean_s
    std_g[gid] = std_s
    return mean_g.get(), std_g.get()


__all__ = ["group_moments_dev"]
