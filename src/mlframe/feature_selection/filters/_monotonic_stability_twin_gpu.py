"""GPU twin of ``_monotonic_stability._spearman_corr_batch``: the Spearman correlation of every column of ``x`` against one shared ``y``, ranked on the device.

Spearman is the Pearson correlation of the average-tie ranks. The rows (the finite, non-constant columns and the target) are padded into one device
matrix, sorted by the bitonic network of ``_gpu_bitonic_rank`` and ranked by binary search, all on the device. Kernel ``pearson_ranks_{ACC}`` then runs
one thread per column, computing the means and the centred cross-product and variances in double precision from the device ranks. Degenerate columns
(non-finite, constant) and a degenerate target give 0.0, as on the host. Block size from ``threads_for``. Returns ``None`` without a usable CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_bitonic_rank import pad_rows, rank_rows, sort_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for

_SRC = r"""
extern "C" __global__ void pearson_ranks(const {ACC}* __restrict__ R, const long long N, const long long n, const int p,
        {ACC}* __restrict__ out)
{
    const int j = blockDim.x * blockIdx.x + threadIdx.x;
    if (j >= p) return;
    const {ACC}* rx = R + (long long)j * N;
    const {ACC}* ry = R + (long long)p * N;
    {ACC} mean_x = 0, mean_y = 0;
    for (long long i = 0; i < n; ++i) {
        mean_x += rx[i];
        mean_y += ry[i];
    }
    mean_x /= ({ACC})n;
    mean_y /= ({ACC})n;
    {ACC} sxy = 0, ssx = 0, ssy = 0;
    for (long long i = 0; i < n; ++i) {
        const {ACC} dx = rx[i] - mean_x;
        const {ACC} dy = ry[i] - mean_y;
        sxy += dx * dy;
        ssx += dx * dx;
        ssy += dy * dy;
    }
    out[j] = (ssx > 0 && ssy > 0) ? sxy / sqrt(ssx * ssy) : ({ACC})0;
}
"""

_MODULES: dict = {}


def _kernel(cp: Any) -> Any:
    """The Pearson-on-ranks kernel, compiled once for double precision."""
    if "pear" not in _MODULES:
        # Intentional float64: the correlation sums run in double precision, as the host Pearson pass does
        _MODULES["pear"] = cp.RawModule(code=_SRC.replace("{ACC}", "double"), options=("--std=c++14",)).get_function("pearson_ranks")
    return _MODULES["pear"]


def spearman_corr_batch_dev(x: np.ndarray, y: np.ndarray) -> "np.ndarray | None":
    """Device twin of ``_spearman_corr_batch``: the ``(p,)`` signed correlations, ranked and correlated on the device, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    # Intentional float64: values enter the device at double precision
    X = np.asarray(x, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    yv = np.asarray(y, dtype=np.float64).ravel()
    n, p_all = X.shape
    out = np.zeros(p_all, dtype=np.float64)
    if n < 2 or not np.isfinite(yv).all() or np.std(yv) == 0:
        return out
    good = np.isfinite(X).all(axis=0) & (X.std(axis=0) > 0)
    if not good.any():
        return out
    cols = [np.ascontiguousarray(X[:, j]) for j in np.flatnonzero(good)]
    p = len(cols)
    M, lens, N = pad_rows(cp, [*cols, yv])
    orig_ranks = rank_rows(cp, sort_rows(cp, M.copy(), N), M, lens, N)
    kern = _kernel(cp)
    d_out = cp.empty(p, dtype=cp.float64)
    t = threads_for(kern, p)
    kern(((p + t - 1) // t,), (t,), (orig_ranks, cp.int64(N), cp.int64(n), cp.int32(p), d_out))
    out[np.flatnonzero(good)] = d_out.get()
    return out
