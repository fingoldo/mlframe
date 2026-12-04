"""GPU twin of ``_mrmr_artifact_entropy.column_histograms``: the per-column bin counts of the binned matrix, one fused kernel, no gathered copy.

Kernel ``column_hist_int``: one thread per (row, selected column) pair; the thread reads its code straight from the binned matrix at
``data[row * P + cols[j]]`` (the column index is resolved inside the kernel, so no ``n x k`` copy is made) and adds one to the count cell
``j * width + code`` with a 64-bit integer atomic. Counts are integers, so the result equals ``np.bincount`` exactly. A code outside ``[0, width)``
sets an error flag and the call raises, as the host does. ``variant="shared"`` (per-block shared counts) is kept but not the default: measured 27.6 ms against 14.5 ms for the
global-atomic form on 4M rows x 16 columns of width 32 (GTX 1050 Ti), its row loop reads the matrix at the stride of its width. Block size comes from ``threads_for``. Returns ``None`` when no CUDA device is usable.
"""

from __future__ import annotations

from typing import Any, Sequence, cast

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

# literal-set-ok: numbers quoted in this kernel's source: its own measurement note, or a hash constant that must equal the host's
_SRC = r"""
extern "C" __global__ void column_hist_int(const int* __restrict__ data, const long long n, const int P, const int* __restrict__ cols,
        const int k, const int width, unsigned long long* __restrict__ out, int* __restrict__ err)
{
    const long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= n * (long long)k) return;
    const long long row = t / k;
    const int j = (int)(t - row * k);
    const int code = data[row * P + cols[j]];
    if (code < 0 || code >= width) {
        atomicExch(err, 1);
        return;
    }
    atomicAdd(&out[(long long)j * width + code], 1ULL);
}

// grid (row chunks, selected columns): the block counts its chunk of one column in shared integer atomics and merges the cells once
// coalescing-ok: one block per column reading the row-major matrix; timed against a transposed copy (n = 1000000, K = 8: 1.46 ms strided against 4.84 ms with the copy; K = 64: 27.2 against 38.9 ms)
extern "C" __global__ void column_hist_shared(const int* __restrict__ data, const long long n, const int P, const int* __restrict__ cols,
        const int width, unsigned long long* __restrict__ out, int* __restrict__ err)
{
    extern __shared__ int cnt[];
    const int j = blockIdx.y;
    const int col = cols[j];
    for (int i = threadIdx.x; i < width; i += blockDim.x) cnt[i] = 0;
    __syncthreads();
    for (long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x; row < n; row += (long long)gridDim.x * blockDim.x) {
        const int code = data[row * P + col];
        if (code < 0 || code >= width) { atomicExch(err, 1); continue; }
        atomicAdd(&cnt[code], 1);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x) if (cnt[i]) atomicAdd(&out[(long long)j * width + i], (unsigned long long)cnt[i]);
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The histogram kernel, compiled once."""
    with _CACHE_LOCK:
        if "hist" not in _MODULES:
            mod = cp.RawModule(code=_SRC, options=("--std=c++14",))
            _MODULES["hist"] = mod.get_function("column_hist_int")
            _MODULES["shared"] = mod.get_function("column_hist_shared")
        return _MODULES["hist"]


def column_histograms_dev(data: Any, col_indices: Sequence[int], width: int, variant: str = "global") -> "np.ndarray | None":
    """Device twin of ``column_histograms``: ``(n_cols, width)`` int64 counts, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    cols = cp.ascontiguousarray(cp.asarray(col_indices, dtype=cp.int32))
    width = int(width)
    if cols.size == 0:
        return np.zeros((0, width), dtype=np.int64)
    d_data = cp.ascontiguousarray(cp.asarray(data, dtype=cp.int32))
    n, P = (int(v) for v in d_data.shape)
    k = int(cols.size)
    kern = _kernel(cp)
    d_cols = cols
    counts = cp.zeros(k * width, dtype=cp.uint64)
    err = cp.zeros(1, dtype=cp.int32)
    total = n * k
    if variant == "shared" and 4 * width <= 48 * 1024:
        # per-block shared counts replace one global atomic per cell visit (a few cells took every row)
        T = 256
        _MODULES["shared"]((max(1, min(32, (n + T - 1) // T)), k), (T,), (d_data, cp.int64(n), cp.int32(P), d_cols, cp.int32(width), counts, err), shared_mem=4 * width)  # launch-ok: block size T is the shared-histogram design width of the kernel
        if int(err.get()[0]):
            raise IndexError("column_histograms_dev: a code lies outside [0, width)")
        return cast(np.ndarray, counts.get().astype(np.int64).reshape(k, width))
    t = threads_for(kern, total)
    kern(((total + t - 1) // t,), (t,), (d_data, cp.int64(n), cp.int32(P), d_cols, cp.int32(k), cp.int32(width), counts, err))
    if int(err.get()[0]):
        raise IndexError("column_histograms_dev: a code lies outside [0, width)")
    return cast(np.ndarray, counts.get().astype(np.int64).reshape(k, width))
