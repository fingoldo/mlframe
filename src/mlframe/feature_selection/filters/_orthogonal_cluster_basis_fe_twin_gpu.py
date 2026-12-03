"""GPU twin of the replay branch of ``_orthogonal_cluster_basis_fe.compute_cluster_aggregate`` for the linear aggregators.

The stored fit-time per-member mean, std and sign turn each member into ``((x - mean) / std_safe) * sign``, the fill of a non-finite
member is its stored mean, and the aggregate is the dot product with the stored combiner weights, followed by ``nan_to_num``. One thread
per row ``i`` reads its ``m`` member values, standardises them and writes ``out[i]``. The non-linear ``median_z`` and ``pc1`` reducers
keep the host path (they have no stored weights).

Type-generic source: ``{REAL}`` is the value type, one compiled module per type.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ._twin_launch import threads_for

_SRC = r"""
extern "C" __global__ void cluster_linear_aggregate_{REAL}(
        const {REAL}* __restrict__ M, const long long n, const int m,
        const {REAL}* __restrict__ mean, const {REAL}* __restrict__ std_safe, const {REAL}* __restrict__ signs,
        const {REAL}* __restrict__ w, {REAL}* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    {REAL} acc = {REAL}(0.0);
    for (int j = 0; j < m; ++j) {
        const {REAL} raw = M[i * m + j];
        const {REAL} a = isfinite(raw) ? raw : mean[j];
        acc += ((a - mean[j]) / std_safe[j]) * signs[j] * w[j];
    }
    out[i] = isfinite(acc) ? acc : {REAL}(0.0);
}
"""

_MODULES_BY_REAL: dict = {}


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    if real not in _MODULES_BY_REAL:
        src = _SRC.replace("{REAL}", real)
        _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"cluster_linear_aggregate_{real}")
    return _MODULES_BY_REAL[real]


def cluster_linear_aggregate_dev(
    cols: Sequence[Any], member_mean: Any, member_std: Any, signs: Any, weights: Any, real: str = "double",
) -> Any:
    """Device array ``(n,)``: the replay aggregate of ``compute_cluster_aggregate(X, members, stats=...)`` for a linear combiner.

    ``cols`` are the member columns (raw, possibly non-finite) in member order, ``member_mean`` / ``member_std`` / ``signs`` / ``weights``
    the stored fit statistics (``stats`` keys of the same names). Equal to the host replay output for ``weights is not None``.
    """
    import cupy as cp

    if weights is None:
        raise ValueError("a non-linear aggregate (median_z, pc1) is evaluated on the host")
    # Intentional float64: value construction of the cluster aggregate (the engineered column), always float64 so fit and replay match
    dtype = cp.float64 if real == "double" else cp.float32
    M = cp.stack([cp.asarray(c, dtype=dtype).ravel() for c in cols], axis=1)
    M = cp.ascontiguousarray(M)
    n, m = int(M.shape[0]), int(M.shape[1])
    # Intentional float64: value construction of the cluster aggregate (the engineered column), always float64 so fit and replay match
    mean_h = np.asarray(member_mean, dtype=np.float64).ravel()[:m]
    # Intentional float64: value construction of the cluster aggregate (the engineered column), always float64 so fit and replay match
    std_h = np.asarray(member_std, dtype=np.float64).ravel()[:m]
    # Intentional float64: value construction of the cluster aggregate (the engineered column), always float64 so fit and replay match
    sign_h = np.asarray(signs, dtype=np.float64).ravel()[:m]
    # Intentional float64: value construction of the cluster aggregate (the engineered column), always float64 so fit and replay match
    w_h = np.asarray(weights, dtype=np.float64).ravel()[:m]
    std_safe = np.where(std_h > 0.0, std_h, 1.0)
    out = cp.empty(n, dtype=dtype)
    if n == 0:
        return out
    threads = threads_for(_kernel(cp, real), n)
    grid = ((n + threads - 1) // threads,)
    args = (
        M, cp.int64(n), np.int32(m),
        cp.asarray(mean_h.astype(dtype)), cp.asarray(std_safe.astype(dtype)), cp.asarray(sign_h.astype(dtype)), cp.asarray(w_h.astype(dtype)),
        out,
    )
    _kernel(cp, real)(grid, (threads,), args)
    return out
