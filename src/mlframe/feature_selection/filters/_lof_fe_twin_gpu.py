"""GPU twin of ``_lof_fe.lof_scores``: the Local Outlier Factor as three fused kernels, with no ``n x n`` distance matrix on the device.

Kernels: ``lof_knn_{ACC}`` (one thread per row: the distances to every other row by direct squared differences, kept in a sorted top-k list in
registers, which also writes the k-distance), ``lof_lrd_{ACC}`` (one thread per row: the local reachability density from the neighbour table) and
``lof_score_{REAL}`` (one thread per row: the LOF ratio). The neighbour table is ``n x k``. ``k`` is capped at 64 (the register list); a larger k
returns ``None`` and the host keeps the call. Block sizes come from ``threads_for``.

Device memory: the neighbour table and the reference matrix are ``n x k`` and ``n x p``; the ``n^2`` distance work of the k-nearest-neighbour kernel is launched in row blocks of query rows (``_PAIR_BUDGET`` row pairs per launch), so one launch never runs longer than the display watchdog allows and the table is filled block by block. Degenerate input gives all-NaN as on the host.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from mlframe._finite import all_finite

from ._fe_usability_signal import _crit_np_dtype
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_MAX_K = 64
_PAIR_BUDGET = 1 << 31  # row pairs (query row x reference row) per launch of the k-nearest-neighbour kernel

_SRC = r"""
extern "C" __global__ void lof_knn_{ACC}(const {ACC}* __restrict__ X, const long long n, const int p, const int k,
        int* __restrict__ nn_idx, {ACC}* __restrict__ nn_dist, {ACC}* __restrict__ kdist, const long long i0, const long long i1)
{
    const long long i = i0 + (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= i1) return;
    {ACC} bd[64];
    int bi[64];
    int cnt = 0;
    {ACC} worst = ({ACC})1e300;  // the k-th best distance once the list is full, kept in a register: the common case of a candidate that does not enter reads no local memory
    for (long long j = 0; j < n; ++j) {
        if (j == i) continue;
        {ACC} d2 = 0;
        for (int c = 0; c < p; ++c) {
            const {ACC} diff = ({ACC})X[i * p + c] - ({ACC})X[j * p + c];
            d2 += diff * diff;
        }
        if (d2 >= worst) continue;
        int pos = (cnt < k) ? cnt : k - 1;
        while (pos > 0 && bd[pos - 1] > d2) {
            bd[pos] = bd[pos - 1];
            bi[pos] = bi[pos - 1];
            --pos;
        }
        bd[pos] = d2;
        bi[pos] = (int)j;
        if (cnt < k) ++cnt;
        if (cnt == k) worst = bd[k - 1];
    }
    for (int t = 0; t < k; ++t) {
        nn_idx[i * k + t] = bi[t];
        nn_dist[i * k + t] = sqrt(({ACC})bd[t]);
    }
    kdist[i] = nn_dist[i * k + k - 1];
}

extern "C" __global__ void lof_lrd_{ACC}(const int* __restrict__ nn_idx, const {ACC}* __restrict__ nn_dist, const {ACC}* __restrict__ kdist,
        const long long n, const int k, {ACC}* __restrict__ lrd)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    {ACC} acc = 0;
    for (int t = 0; t < k; ++t) {
        const {ACC} kd = kdist[nn_idx[i * k + t]];
        const {ACC} dd = nn_dist[i * k + t];
        acc += (kd > dd ? kd : dd);
    }
    const {ACC} mean = acc / ({ACC})k;
    lrd[i] = ({ACC})1 / (mean > ({ACC})1e-12 ? mean : ({ACC})1e-12);
}

extern "C" __global__ void lof_score_{REAL}(const int* __restrict__ nn_idx, const {ACC}* __restrict__ lrd, const long long n, const int k,
        {REAL}* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    {ACC} acc = 0;
    for (int t = 0; t < k; ++t) acc += lrd[nn_idx[i * k + t]];
    const {ACC} own = lrd[i] > ({ACC})1e-12 ? lrd[i] : ({ACC})1e-12;
    out[i] = ({REAL})((acc / ({ACC})k) / own);
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernels(cp: Any, real: str, acc: str) -> dict:
    """The three kernels compiled for the output type ``real`` and accumulator ``acc``, one module per pair."""
    with _CACHE_LOCK:
        key = (real, acc)
        if key not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", acc)
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES[key] = {name: mod.get_function(f"{name}_{real if name == 'lof_score' else acc}") for name in ("lof_knn", "lof_lrd", "lof_score")}
        return _MODULES[key]  # type: ignore[no-any-return]


def _knn_lrd(cp: Any, K: dict, d_X: Any, n: int, p: int, k_eff: int) -> tuple:
    """``(nn_idx, k_distance, lrd)`` on the device for the ``(n, p)`` double matrix ``d_X``: the k nearest rows of every row, the distance to the k-th, and the local reachability density."""
    nn_idx = cp.empty((n, k_eff), dtype=cp.int32)
    nn_dist = cp.empty((n, k_eff), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kdist = cp.empty(n, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    lrd = cp.empty(n, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    rows = int(max(1, min(n, _PAIR_BUDGET // max(1, n))))
    for i0 in range(0, n, rows):
        i1 = min(n, i0 + rows)
        t = threads_for(K["lof_knn"], i1 - i0)
        K["lof_knn"](((i1 - i0 + t - 1) // t,), (t,), (d_X, cp.int64(n), cp.int32(p), cp.int32(k_eff), nn_idx, nn_dist, kdist, cp.int64(i0), cp.int64(i1)))
    t = threads_for(K["lof_lrd"], n)
    K["lof_lrd"](((n + t - 1) // t,), (t,), (nn_idx, nn_dist, kdist, cp.int64(n), cp.int32(k_eff), lrd))
    return nn_idx, kdist, lrd


def lof_fit_reference_dev(X_ref: np.ndarray, k: int) -> "tuple[np.ndarray, np.ndarray, int] | None":
    """Device twin of ``_lof_fe._lof_fit_reference``: ``(lrd_ref, k_distance_ref, k_eff)`` of the reference rows, or ``None`` without a usable device or for ``k`` above 64."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    out_dtype = _crit_np_dtype()
    Xh = np.asarray(X_ref, dtype=out_dtype)
    n, p = Xh.shape
    k_eff = min(k, n - 1)
    if k_eff < 1 or k_eff > _MAX_K:
        return None
    real = "double" if np.dtype(out_dtype) == np.float64 else "float"  # Intentional float64: the twin's statistic is compared with the host at double precision
    K = _kernels(cp, real, "double")
    d_X = cp.asarray(np.ascontiguousarray(Xh, dtype=np.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
    _, kdist, lrd = _knn_lrd(cp, K, d_X, n, p, k_eff)
    return lrd.get().astype(out_dtype, copy=False), kdist.get().astype(out_dtype, copy=False), int(k_eff)


def lof_scores_dev(X: np.ndarray, *, k: int = 20) -> "np.ndarray | None":
    """Device twin of ``lof_scores(X, k=k)``: the ``(n,)`` LOF scores at the policy dtype, or ``None`` without a usable device or for ``k`` above 64."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    out_dtype = _crit_np_dtype()
    Xh = np.asarray(X, dtype=out_dtype)
    if Xh.ndim == 1:
        Xh = Xh[:, None]
    n, p = Xh.shape
    if n < 3 or not all_finite(Xh):
        return np.full(n, np.nan, dtype=out_dtype)
    k_eff = min(k, n - 1)
    if k_eff < 1:
        return np.full(n, np.nan, dtype=out_dtype)
    if k_eff > _MAX_K:
        return None
    # Intentional float64: the distances and densities are double precision, as the host centred expansion is
    acc = "double"
    real = "double" if np.dtype(out_dtype) == np.float64 else "float"  # Intentional float64: the twin's statistic is compared with the host at double precision
    K = _kernels(cp, real, acc)
    d_X = cp.asarray(np.ascontiguousarray(Xh, dtype=np.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
    nn_idx, _kdist, lrd = _knn_lrd(cp, K, d_X, n, p, k_eff)
    out = cp.empty(n, dtype=cp.float64 if real == "double" else cp.float32)  # Intentional float64: the double module writes double scores, as the host at the double criterion
    t = threads_for(K["lof_score"], n)
    K["lof_score"](((n + t - 1) // t,), (t,), (nn_idx, lrd, cp.int64(n), cp.int32(k_eff), out))
    return out.get().astype(out_dtype, copy=False)  # type: ignore[no-any-return]
