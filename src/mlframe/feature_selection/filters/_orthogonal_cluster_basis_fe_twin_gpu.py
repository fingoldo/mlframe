"""GPU twin of the replay branch of ``_orthogonal_cluster_basis_fe.compute_cluster_aggregate`` for the linear aggregators.

The stored fit-time per-member mean, std and sign turn each member into ``((x - mean) / std_safe) * sign``, the fill of a non-finite
member is its stored mean, and the aggregate is the dot product with the stored combiner weights, followed by ``nan_to_num``. One thread
per row ``i`` reads its ``m`` member values, standardises them and writes ``out[i]``. The non-linear ``median_z`` and ``pc1`` reducers
keep the host path (they have no stored weights). The member columns are stacked in row blocks of at most ``_BLOCK_BYTES`` (the rows are independent).

Type-generic source: ``{REAL}`` is the value type, one compiled module per type.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ._device_blocks import item_blocks
from ._twin_launch import threads_for
import threading

_BLOCK_BYTES = 256 << 20  # device bytes of one row block of the stacked member columns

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
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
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
    cols = [c if hasattr(c, "shape") else np.asarray(c) for c in cols]
    n = int(cols[0].shape[0]) if cols else 0
    m = len(cols)
    mean_d = cp.asarray(member_mean, dtype=dtype).ravel()[:m]
    std_d = cp.asarray(member_std, dtype=dtype).ravel()[:m]
    sign_d = cp.asarray(signs, dtype=dtype).ravel()[:m]
    w_d = cp.asarray(weights, dtype=dtype).ravel()[:m]
    std_safe = cp.where(std_d > 0.0, std_d, 1.0).astype(dtype)
    out = cp.empty(n, dtype=dtype)
    if n == 0:
        return out
    kernel = _kernel(cp, real)
    # row blocks: the rows are independent, so the device stacks at most _BLOCK_BYTES of the member columns at once whatever n is
    for r0, r1 in item_blocks(cp, n, (m + 1) * np.dtype(dtype).itemsize, _BLOCK_BYTES):
        rows = r1 - r0
        M = cp.ascontiguousarray(cp.stack([cp.asarray(c[r0:r1], dtype=dtype).ravel() for c in cols], axis=1))
        threads = threads_for(kernel, rows)
        kernel(((rows + threads - 1) // threads,), (threads,), (M, cp.int64(rows), np.int32(m), mean_d, std_safe, sign_d, w_d, out[r0:r1]))
    return out
