"""GPU twin of the per-(group, numeric column) moments in ``_grouped_agg_fe.generate_grouped_agg_features``: the groupby mean and the sample standard deviation (``ddof=1``).

The host calls ``groupby(...)[num_col].mean()`` and ``.std(ddof=1)`` once per column. The twin takes the integer group codes (``-1`` for a missing key, which pandas drops) and the
numeric matrix, and does the grouping on the device: the rows are packed as ``(code << 32) | row`` uint64 keys and sorted with ``_gpu_bitonic_rank.sort_u64_rows``, the segment starts
of the sorted codes are found with a device comparison, and one block per segment runs the segmented reduction. Each block takes the mean over its non-NaN values of a column, then the
sum of squared deviations from it, so the sample variance is two-pass and does not cancel.

A group with no finite value gives a NaN mean; a group with fewer than two finite values gives a NaN standard deviation, as pandas does. The host maps these to 0 itself.

Type-generic source: ``{REAL}`` is the type of the numeric matrix, one compiled module per type; the moments are float64 (``{ACC}``), since the residuals of the host are formed in double.
Selection equivalence is the bar.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_bitonic_rank import sort_u64_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for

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
"""

_MODULES: dict = {}


def _kernel(cp: Any, real: str) -> Any:
    """The segmented-moments kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    if real not in _MODULES:
        src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")  # Intentional float64: accumulator type
        mod = cp.RawModule(code=src, options=("--std=c++14",))
        _MODULES[real] = mod.get_function(f"segment_moments_{real}")
    return _MODULES[real]


def _block(kern: Any, work: int) -> int:
    """Threads per block from the device, rounded down to a power of two (the block reduction needs one)."""
    t = max(32, int(threads_for(kern, max(1, int(work)))))
    return 1 << (t.bit_length() - 1)


def group_moments_dev(codes: np.ndarray, X: np.ndarray, real: str = "double") -> "tuple[np.ndarray, np.ndarray] | None":
    """Device twin of ``groupby(codes)[col].mean()`` and ``.std(ddof=1)`` for every column of ``X``.

    ``codes`` is ``(n,)`` integer group codes ``0 .. G-1``, with ``-1`` for a missing key (dropped, as pandas drops it); ``X`` is ``(n, C)``.
    Returns ``(mean, std)``, each ``(G, C)`` float64 with NaN for a group with no finite value (mean) or fewer than two (std), or ``None`` without a usable device.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    codes = np.asarray(codes, dtype=np.int64).ravel()
    X = np.asarray(X)
    C = int(X.shape[1])
    valid = np.flatnonzero(codes >= 0)
    G = int(codes[valid].max()) + 1 if valid.size else 0
    nan_out = np.full((G, C), np.nan, dtype=np.float64)  # Intentional float64: statistic output kept in double precision
    nv = int(valid.size)
    if nv == 0 or C == 0:
        return nan_out, nan_out.copy()
    dtype = cp.float64 if real == "double" else cp.float32
    codes_d = cp.asarray(codes[valid])
    rows_d = cp.asarray(valid.astype(np.int64))
    keys = (codes_d.astype(cp.uint64) << cp.uint64(32)) | rows_d.astype(cp.uint64)
    N = 2
    while N < nv:
        N *= 2
    M = cp.full((1, N), np.iinfo(np.uint64).max, dtype=cp.uint64)
    M[0, :nv] = keys
    sort_u64_rows(cp, M, N)
    sk = M[0, :nv]
    gcodes = (sk >> cp.uint64(32)).astype(cp.int64)
    rws = (sk & cp.uint64(0xFFFFFFFF)).astype(cp.int64)
    flags = cp.ones(nv, dtype=cp.bool_)
    flags[1:] = gcodes[1:] != gcodes[:-1]
    starts = cp.flatnonzero(flags).astype(cp.int64)
    S = int(starts.size)
    seg = cp.concatenate([starts, cp.asarray([nv], dtype=cp.int64)])
    gid = gcodes[starts]
    Xs = cp.ascontiguousarray(cp.asarray(X, dtype=dtype)[rws])
    mean_s = cp.empty((S, C), dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    std_s = cp.empty((S, C), dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    kern = _kernel(cp, real)
    t = _block(kern, nv)
    kern((S,), (t,), (Xs, seg, cp.int64(C), mean_s, std_s), shared_mem=t * 8)  # Intentional float64: shared accumulators are 8 bytes
    mean_g = cp.full((G, C), cp.nan, dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    std_g = cp.full((G, C), cp.nan, dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    mean_g[gid] = mean_s
    std_g[gid] = std_s
    return mean_g.get(), std_g.get()


__all__ = ["group_moments_dev"]
