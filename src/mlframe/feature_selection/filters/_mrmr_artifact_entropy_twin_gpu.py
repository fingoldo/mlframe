"""GPU twin of ``_mrmr_artifact_entropy.column_histograms``: the per-column bin counts of the binned matrix, one fused kernel, no gathered copy.

Kernel ``column_hist_int``: one thread per (row, selected column) pair; the thread reads its code straight from the binned matrix at
``data[row * P + cols[j]]`` (the column index is resolved inside the kernel, so no ``n x k`` copy is made) and adds one to the count cell
``j * width + code`` with a 64-bit integer atomic. Counts are integers, so the result equals ``np.bincount`` exactly. A code outside ``[0, width)``
sets an error flag and the call raises, as the host does. Block size comes from ``threads_for``. Returns ``None`` when no CUDA device is usable.
"""

from __future__ import annotations

from typing import Any, Sequence, cast

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for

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
"""

_MODULES: dict = {}


def _kernel(cp: Any) -> Any:
    """The histogram kernel, compiled once."""
    if "hist" not in _MODULES:
        _MODULES["hist"] = cp.RawModule(code=_SRC, options=("--std=c++14",)).get_function("column_hist_int")
    return _MODULES["hist"]


def column_histograms_dev(data: np.ndarray, col_indices: Sequence[int], width: int) -> "np.ndarray | None":
    """Device twin of ``column_histograms``: ``(n_cols, width)`` int64 counts, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    cols = np.ascontiguousarray(np.asarray(col_indices, dtype=np.int32))
    width = int(width)
    if cols.size == 0:
        return np.zeros((0, width), dtype=np.int64)
    host = np.ascontiguousarray(data, dtype=np.int32)
    n, P = host.shape
    k = int(cols.size)
    kern = _kernel(cp)
    d_data = cp.asarray(host)
    d_cols = cp.asarray(cols)
    counts = cp.zeros(k * width, dtype=cp.uint64)
    err = cp.zeros(1, dtype=cp.int32)
    total = n * k
    t = threads_for(kern, total)
    kern(((total + t - 1) // t,), (t,), (d_data, cp.int64(n), cp.int32(P), d_cols, cp.int32(k), cp.int32(width), counts, err))
    if int(err.get()[0]):
        raise IndexError("column_histograms_dev: a code lies outside [0, width)")
    return cast(np.ndarray, counts.get().astype(np.int64).reshape(k, width))
