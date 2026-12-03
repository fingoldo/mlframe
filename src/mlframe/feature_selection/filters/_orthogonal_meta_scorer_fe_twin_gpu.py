"""GPU twins of ``_orthogonal_meta_scorer_fe._pearson_columns`` and ``_dcor_proxy_columns``: the Pearson r of every column with a target, and the per-column maximum of the absolute Spearman and the absolute Pearson of ``|x - mean(x)|``.

``pearson_rows`` is one block per column: the two means, then the centred cross and self sums, by block reductions, and NaN where the product of the variances is not positive, as the host returns.

``dcor_proxy_columns_dev`` chains the device pieces. The columns are ranked by ``_gpu_bitonic_rank`` (sort and average rank), the Spearman is ``pearson_rows`` of the ranks against the ranked target, ``abs_centered`` (one block per column) gives ``|x - mean|``, and ``combine_best`` takes the NaN-aware maximum of the two absolute correlations. The host keeps the finite entries, the same filter as the host function.

Type-generic source: ``{REAL}`` is the type of the input matrix; the centred moments, the ranks and the correlations are float64 (``acc_t``), since the correlations are compared between proxies. Selection equivalence is the bar.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_bitonic_rank import pad_rows, rank_rows, sort_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for

_SRC = r"""
typedef {ACC} acc_t; // Intentional float64: the means, the centred moments and the correlations are accumulated in double, as the host does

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

extern "C" __global__ void pearson_rows(const acc_t* __restrict__ X, const int ldx, const acc_t* __restrict__ y, const int m, const int k,
        acc_t* __restrict__ out)
{
    extern __shared__ unsigned char smem[];
    acc_t* red = (acc_t*)smem;
    const int c = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    if (c >= k) return;
    const acc_t* xc = X + (long long)c * ldx;
    acc_t sx = 0, sy = 0;
    for (int r = tid; r < m; r += bd) {
        sx += xc[r];
        sy += y[r];
    }
    const acc_t md = (acc_t)m;
    const acc_t mx = block_sum(sx, red) / md;
    const acc_t my = block_sum(sy, red) / md;
    acc_t sxy = 0, sxx = 0, syy = 0;
    for (int r = tid; r < m; r += bd) {
        const acc_t dx = xc[r] - mx, dy = y[r] - my;
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    sxy = block_sum(sxy, red);
    sxx = block_sum(sxx, red);
    syy = block_sum(syy, red);
    if (tid == 0) {
        const acc_t den = sqrt(sxx * syy);
        out[c] = den > (acc_t)0 ? sxy / den : __longlong_as_double(0x7FF8000000000000LL);
    }
}

extern "C" __global__ void abs_centered(const {REAL}* __restrict__ A, const int m, const int k, acc_t* __restrict__ S)
{
    extern __shared__ unsigned char smem[];
    acc_t* red = (acc_t*)smem;
    const int c = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    if (c >= k) return;
    const {REAL}* ac = A + (long long)c * m;
    acc_t s = 0;
    for (int r = tid; r < m; r += bd) s += (acc_t)ac[r];
    const acc_t mu = block_sum(s, red) / (acc_t)m;
    for (int r = tid; r < m; r += bd) {
        const acc_t d = (acc_t)ac[r] - mu;
        S[(long long)c * m + r] = d < 0 ? -d : d;
    }
}

extern "C" __global__ void combine_best(const acc_t* __restrict__ a, const acc_t* __restrict__ b, const int k, acc_t* __restrict__ out)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= k) return;
    const acc_t nan_v = __longlong_as_double(0x7FF8000000000000LL);
    const acc_t fa = (a[c] == a[c]) ? (a[c] < 0 ? -a[c] : a[c]) : nan_v;
    const acc_t fb = (b[c] == b[c]) ? (b[c] < 0 ? -b[c] : b[c]) : nan_v;
    out[c] = fmax(fa, fb);
}
"""

_MODULES: dict = {}
_NP_REAL = {"double": np.float64, "float": np.float32}  # Intentional float64: the double entry is the float64 criterion type


def _kernels(cp: Any, real: str) -> dict:
    """The Pearson, centring and combine kernels compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    if real not in _MODULES:
        src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")  # Intentional float64: accumulator type
        mod = cp.RawModule(code=src, options=("--std=c++14",))
        _MODULES[real] = {n: mod.get_function(n) for n in ("pearson_rows", "abs_centered", "combine_best")}
    return _MODULES[real]


def _block(threads: int) -> int:
    """The largest power of two not above ``threads``."""
    b = 1
    while b * 2 <= max(1, threads):
        b *= 2
    return b


def _pearson(cp: Any, K: dict, X: Any, ldx: int, y: Any, m: int, k: int) -> Any:
    """Pearson r of the ``k`` rows of ``X`` (leading dimension ``ldx``) with ``y``, one block per row; a device array."""
    out = cp.empty(k, dtype=cp.float64)  # Intentional float64: correlations kept in double precision
    bd = _block(threads_for(K["pearson_rows"], m))
    K["pearson_rows"]((k,), (bd,), (X, cp.int32(ldx), y, cp.int32(m), cp.int32(k), out), shared_mem=8 * bd)
    return out


def pearson_columns_dev(A: np.ndarray, b: np.ndarray, real: str = "double") -> "np.ndarray | None":
    """Device twin of ``_pearson_columns``: the Pearson r of every column of ``A`` (m, k) with ``b`` (m,); NaN where either side has no variance. ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    K = _kernels(cp, real)
    m, k = np.asarray(A).shape
    X = cp.asarray(np.ascontiguousarray(np.asarray(A).T, dtype=_NP_REAL[real])).astype(cp.float64)  # Intentional float64: moments in double
    yb = cp.asarray(np.ascontiguousarray(b, dtype=np.float64))  # Intentional float64: moments in double
    return _pearson(cp, K, X, m, yb, m, k).get()


def dcor_proxy_columns_dev(A: np.ndarray, y_sub: np.ndarray, real: str = "double") -> "np.ndarray | None":
    """Device twin of ``_dcor_proxy_columns``: per column of the all-finite ``A`` (m, k), ``max(|Spearman|, |Pearson(|x - mean|, y)|)``, finite entries only.

    ``None`` without a usable device.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    K = _kernels(cp, real)
    A = np.asarray(A)
    m, k = A.shape
    if k == 0:
        return np.zeros(0, dtype=np.float64)  # Intentional float64: statistic output kept in double precision
    cols = [np.ascontiguousarray(A[:, c], dtype=np.float64) for c in range(k)]  # Intentional float64: ranks in double precision
    M, lens, N = pad_rows(cp, cols)
    orig = M.copy()
    sort_rows(cp, M, N)
    RkA = rank_rows(cp, M, orig, lens, N)
    My, ly, Ny = pad_rows(cp, [np.asarray(y_sub, dtype=np.float64)])  # Intentional float64: ranks in double precision
    oy = My.copy()
    sort_rows(cp, My, Ny)
    Ry = rank_rows(cp, My, oy, ly, Ny)
    r_sp = _pearson(cp, K, RkA, N, Ry[0], m, k)
    Ad = cp.asarray(np.ascontiguousarray(A.T, dtype=_NP_REAL[real]))
    S = cp.empty((k, m), dtype=cp.float64)  # Intentional float64: centred absolute values in double precision
    bd = _block(threads_for(K["abs_centered"], m))
    K["abs_centered"]((k,), (bd,), (Ad, cp.int32(m), cp.int32(k), S), shared_mem=8 * bd)
    yd = cp.asarray(np.ascontiguousarray(y_sub, dtype=np.float64))  # Intentional float64: moments in double
    r_sym = _pearson(cp, K, S, m, yd, m, k)
    best = cp.empty(k, dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    t = threads_for(K["combine_best"], k)
    K["combine_best"](((k + t - 1) // t,), (t,), (r_sp, r_sym, cp.int32(k), best))
    host = best.get()
    return host[np.isfinite(host)]
