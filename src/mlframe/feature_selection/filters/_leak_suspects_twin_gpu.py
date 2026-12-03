"""GPU twin of ``_leak_suspects.leak_score``: how close one column alone is to determining the target, ranked and reduced on the device.

The finite-row mask and the degenerate rules stay on the host (scalar checks). The column is padded to a device row and sorted and ranked on the
device by ``_gpu_bitonic_rank``; a continuous target is ranked the same way, a binary target is used as its 0/1 indicator. Kernel ``rank_moments_{ACC}``
makes one pass over the rows, one thread per row, accumulating in double precision the sums of the column ranks, of the target, of their products and
squares, which give the AUC (two classes) or the absolute Pearson correlation (more classes). Block size from ``threads_for``. Returns ``None`` without
a usable CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_bitonic_rank import pad_rows, rank_rows, sort_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for

_SRC = r"""
extern "C" __global__ void rank_moments(const {ACC}* __restrict__ rc, const {ACC}* __restrict__ t, const long long n, {ACC}* __restrict__ sums)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const {ACC} ri = rc[i], ti = t[i];
    atomicAdd(&sums[0], ri);
    atomicAdd(&sums[1], ti);
    atomicAdd(&sums[2], ri * ti);
    atomicAdd(&sums[3], ri * ri);
    atomicAdd(&sums[4], ti * ti);
}
"""

_MODULES: dict = {}
_MIN_ROWS = 50


def _kernel(cp: Any) -> Any:
    """The rank-moments kernel, compiled once for double precision."""
    if "mom" not in _MODULES:
        # Intentional float64: rank sums of up to n^2 / 2 need double precision
        _MODULES["mom"] = cp.RawModule(code=_SRC.replace("{ACC}", "double"), options=("--std=c++14",)).get_function("rank_moments")
    return _MODULES["mom"]


def leak_score_dev(column: np.ndarray, y: np.ndarray) -> "float | None":
    """Device twin of ``leak_score``: ``max(AUC, 1 - AUC)`` or ``|Spearman|`` from the device rank moments, ``0.0`` when it cannot be judged, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    column = np.asarray(column, dtype=np.float64)
    mask = np.isfinite(column)
    if y.dtype.kind == "f":
        mask &= np.isfinite(y)
    column, y = column[mask], y[mask]
    if len(column) < _MIN_ROWS or np.ptp(column) == 0:
        return 0.0
    classes = np.unique(y)
    if len(classes) == 2:
        pos = (y == classes[1]).astype(np.float64)
        n_pos = int(pos.sum())
        n_neg = len(pos) - n_pos
        if n_pos == 0 or n_neg == 0:
            return 0.0
        target_rows = [column]
    elif len(classes) <= 10:
        return 0.0
    else:
        target_rows = [column, y.astype(np.float64)]
    n = len(column)
    M, lens, N = pad_rows(cp, target_rows)
    ranks = rank_rows(cp, sort_rows(cp, M.copy(), N), M, lens, N)
    rc = ranks[0]
    if len(classes) == 2:
        t = cp.zeros(N, dtype=cp.float64)
        t[:n] = cp.asarray(pos)
    else:
        t = ranks[1]
    kern = _kernel(cp)
    sums = cp.zeros(5, dtype=cp.float64)
    th = threads_for(kern, n)
    kern(((n + th - 1) // th,), (th,), (rc, t, cp.int64(n), sums))
    s_r, s_t, s_rt, s_rr, s_tt = (float(v) for v in sums.get())
    if len(classes) == 2:
        auc = (s_rt - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
        return float(max(auc, 1.0 - auc))
    cov = s_rt / n - (s_r / n) * (s_t / n)
    var_r = s_rr / n - (s_r / n) ** 2
    var_t = s_tt / n - (s_t / n) ** 2
    if var_r <= 0 or var_t <= 0:
        return 0.0
    return float(abs(cov / np.sqrt(var_r * var_t)))
