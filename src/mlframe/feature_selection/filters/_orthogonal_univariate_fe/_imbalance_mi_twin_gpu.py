"""GPU twin of ``_imbalance_mi._class_balanced_mi_batch_njit``: inverse-prior class-balanced plug-in MI of every column of a finite matrix, on the device.

Each column is sorted with the bitonic network of ``_gpu_bitonic_rank`` (one row per column). A kernel then gives every sample the equi-frequency bin of its tie group: the bin of the first sorted position of its value, read by a lower-bound search in the sorted row, with the host's bin sizes (the first ``n % n_bins`` bins one row larger). A second kernel, one block per column, accumulates the class-weighted joint histogram in shared memory and reduces the balanced MI from it, with the host's arithmetic. Columns are processed in blocks that keep the padded sort matrix inside a fixed byte budget.

Type-generic source: ``{REAL}`` is the type of the values, the class weights, the histograms and the MI. The sort runs in double precision (the helper's type). The histogram accumulates through shared-memory atomics, so its summation order differs from the host's by rounding only; the selection bar is equivalence, not bit identity.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .._gpu_bitonic_rank import sort_rows
from .._twin_launch import threads_for
import threading

_SRC = r"""
// thread (j, i): the equi-frequency bin of sample i in column j. lower = count of the column's sorted values below x (the first sorted position of its tie group)
extern "C" __global__ void balanced_bins_{REAL}(const {REAL}* __restrict__ sorted_m, const long long N, const {REAL}* __restrict__ X,
        const long long n, const long long k, const int n_bins, int* __restrict__ bins)
{
    const long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= k * n) return;
    const long long j = t / n;
    const long long i = t - j * n;
    const {REAL}* col = sorted_m + j * N;
    const {REAL} x = X[i * k + j];
    long long lo = 0, hi = n;
    while (lo < hi) {
        const long long mid = (lo + hi) / 2;
        if (col[mid] < x) lo = mid + 1; else hi = mid;
    }
    const long long p = lo;
    const long long base = n / n_bins;
    const long long rem = n % n_bins;
    const long long B = rem * (base + 1);
    long long b;
    if (p < B) {
        b = p / (base + 1);
    } else {
        b = rem + (p - B) / (base > 0 ? base : 1);
    }
    bins[j * n + i] = (int)b;
}

// block j: class-weighted joint histogram of (bin, class) in shared memory, then the plug-in MI with the host's arithmetic
extern "C" __global__ void balanced_mi_{REAL}(const int* __restrict__ bins, const long long n, const long long k, const int* __restrict__ y,
        const {REAL}* __restrict__ class_w, const int n_bins, const int n_classes, {REAL}* __restrict__ out)
{
    extern __shared__ unsigned char smem_raw[];
    {REAL}* hist = (({REAL}*)smem_raw);
    const long long j = blockIdx.x;
    if (j >= k) return;
    const int cells = n_bins * n_classes;
    for (int c = threadIdx.x; c < cells + 1; c += blockDim.x) hist[c] = ({REAL})0.0;
    __syncthreads();
    // the last cell holds the total reweighted mass W = sum_i class_w[y_i]
    for (long long i = threadIdx.x; i < n; i += blockDim.x) {
        const int c = y[i];
        const {REAL} wc = class_w[c];
        atomicAdd(&hist[bins[j * n + i] * n_classes + c], wc);
        atomicAdd(&hist[cells], wc);
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    const {REAL} W = hist[cells];
    {REAL} mi = ({REAL})0.0;
    if (W > ({REAL})0.0) {
        const {REAL} inv_W = ({REAL})1.0 / W;
        {REAL} hist_x[64];
        {REAL} hist_y[64];
        for (int c = 0; c < n_classes; ++c) hist_y[c] = ({REAL})0.0;
        for (int b = 0; b < n_bins; ++b) {
            hist_x[b] = ({REAL})0.0;
            for (int c = 0; c < n_classes; ++c) {
                hist_x[b] += hist[b * n_classes + c];
                hist_y[c] += hist[b * n_classes + c];
            }
        }
        for (int b = 0; b < n_bins; ++b) {
            const {REAL} wx = hist_x[b];
            if (wx <= ({REAL})0.0) continue;
            const {REAL} log_px = log(wx * inv_W);
            for (int c = 0; c < n_classes; ++c) {
                const {REAL} wxy = hist[b * n_classes + c];
                const {REAL} wy = hist_y[c];
                if (wxy <= ({REAL})0.0 || wy <= ({REAL})0.0) continue;
                const {REAL} p_xy = wxy * inv_W;
                mi += p_xy * (log(p_xy) - log_px - log(wy * inv_W));
            }
        }
        if (mi < ({REAL})0.0) mi = ({REAL})0.0;
    }
    out[j] = mi;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()
# Sort matrix budget per block of columns: the padded double matrix of one block stays within this many bytes.
_SORT_BLOCK_BYTES = 1 << 28
# The per-block histogram lives in shared memory; the host kernel is used above these bounds (the caller sees None).
_MAX_BINS = 64
_MAX_CLASSES = 64


def _cuda_ok() -> bool:
    """Return True when CuPy imports and reports at least one CUDA device; any import or runtime error counts as unavailable."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() >= 1  # type: ignore[no-any-return]
    except Exception:
        return False


def _kernels(cp: Any, real: str) -> tuple:
    """The bin and MI kernels compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            mod = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",))
            _MODULES_BY_REAL[real] = (mod.get_function(f"balanced_bins_{real}"), mod.get_function(f"balanced_mi_{real}"))
        return _MODULES_BY_REAL[real]  # type: ignore[no-any-return]


def class_balanced_mi_batch_dev(
    X_cols: np.ndarray,
    y: np.ndarray,
    class_w: np.ndarray,
    n_bins: int = 20,
    real: str = "double",
) -> Optional[Any]:
    """Device twin of ``_class_balanced_mi_batch_njit``: ``(k,)`` device array of balanced MI values, or ``None`` without CUDA.

    ``X_cols`` is a finite ``(n, k)`` array, ``y`` the integer class codes in ``[0, n_classes)``, ``class_w`` the per-class weights.
    """
    if not _cuda_ok():
        return None
    import cupy as cp

    n, k = int(X_cols.shape[0]), int(X_cols.shape[1])
    n_classes = int(class_w.shape[0])
    if n_bins > _MAX_BINS or n_classes > _MAX_CLASSES:
        return None
    dtype = cp.float64 if real == "double" else cp.float32  # Intentional float64: the twin's statistic is compared with the host at double precision
    # the values enter the device at double precision, the sort helper's type
    X_d = cp.ascontiguousarray(cp.asarray(X_cols, dtype=cp.float64).astype(dtype))  # Intentional float64: the sort helper's type
    y_d = cp.asarray(y, dtype=cp.int32).ravel()
    w_d = cp.asarray(class_w, dtype=dtype).ravel()
    out = cp.zeros(k, dtype=dtype)
    if n == 0 or k == 0:
        return out
    N = 2
    while N < n:
        N *= 2
    bin_k, mi_k = _kernels(cp, real)
    block_cols = max(1, min(k, _SORT_BLOCK_BYTES // (8 * N)))
    for c0 in range(0, k, block_cols):
        c1 = min(k, c0 + block_cols)
        kb = c1 - c0
        # Columns become sort rows: the padded (kb, N) double matrix with +inf padding, sorted by the device bitonic network
        M = cp.full((kb, N), cp.inf, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        M[:, :n] = X_d[:, c0:c1].T.astype(cp.float64)
        sort_rows(cp, M, N)
        S = cp.ascontiguousarray(M.astype(dtype))
        Xb = cp.ascontiguousarray(X_d[:, c0:c1])
        bins = cp.empty((kb, n), dtype=cp.int32)
        total = kb * n
        t = threads_for(bin_k, total)
        bin_k(((total + t - 1) // t,), (t,), (S, cp.int64(N), Xb, cp.int64(n), cp.int64(kb), cp.int32(n_bins), bins))
        out_blk = cp.empty(kb, dtype=dtype)
        t = threads_for(mi_k, n)
        shared = (n_bins * n_classes + 1) * (8 if real == "double" else 4)
        mi_k((kb,), (t,), (bins, cp.int64(n), cp.int64(kb), y_d, w_d, cp.int32(n_bins), cp.int32(n_classes), out_blk), shared_mem=shared)
        out[c0:c1] = out_blk
    return out


__all__ = ["class_balanced_mi_batch_dev"]
