"""GPU twin of ``_quantile_radix._quantile_edges_2d_radix_njit``: the per-column quantile edges of a NaN-free ``arr2d``, in one fused edge kernel.

The host reads each column's order statistics from a radix sort and interpolates them. The twin sorts every column on the device with the bitonic network of ``_gpu_bitonic_rank`` (one row per column, +inf padding to a power of two), then one kernel thread per ``(quantile, column)`` pair reads the two order statistics that bracket the quantile position and applies the host's lerp: the ``lo + 1`` pair with the ``t >= 0.5`` branch, and the ``n - 1`` clamp. Columns are processed in blocks that keep the padded sort matrix inside a fixed byte budget.

Type-generic source: ``{REAL}`` is the type of the sorted values and of the edges. The sort itself runs in double precision (the helper's type), so float32 inputs sort exactly; the ``real="float"`` path casts the sorted matrix to float32 before the edge arithmetic.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from .._gpu_bitonic_rank import sort_rows
from .._twin_launch import threads_for
import threading

logger = logging.getLogger(__name__)

_SRC = r"""
// thread (qi, j): the edge of quantile qi of column j, read from the sorted row of that column (N is the padded row width)
extern "C" __global__ void quantile_edges_{REAL}(const {REAL}* __restrict__ sorted_m, const long long N, const long long n_rows, const long long n_cols,
        const {REAL}* __restrict__ quantiles, const long long n_q, {REAL}* __restrict__ edges)
{
    const long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= n_q * n_cols) return;
    const long long qi = t / n_cols;
    const long long j = t - qi * n_cols;
    const {REAL}* col = sorted_m + j * N;
    const {REAL} v = (quantiles[qi] / ({REAL})100.0) * (({REAL})(n_rows - 1));
    const long long lo = (long long)floor(v);
    {REAL} out;
    if (lo >= n_rows - 1) {
        out = col[n_rows - 1];
    } else {
        const {REAL} a = col[lo];
        const {REAL} b = col[lo + 1];
        const {REAL} frac = v - ({REAL})lo;
        const {REAL} diff_b_a = b - a;
        if (frac >= ({REAL})0.5) {
            out = b - diff_b_a * (({REAL})1.0 - frac);
        } else {
            out = a + diff_b_a * frac;
        }
    }
    edges[qi * n_cols + j] = out;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()
# Sort matrix budget per block of columns: the padded double matrix of one block stays within this many bytes.
_SORT_BLOCK_BYTES = 1 << 28


def _kernel(cp: Any, real: str) -> Any:
    """The edge kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            mod = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",))
            _MODULES_BY_REAL[real] = mod.get_function(f"quantile_edges_{real}")
        return _MODULES_BY_REAL[real]


def _cuda_ok() -> bool:
    """Return True when cupy reports at least one CUDA device; False on any import or runtime error."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() >= 1  # type: ignore[no-any-return]
    except Exception:
        return False


def quantile_edges_2d_radix_dev(arr2d: np.ndarray, quantiles: np.ndarray, real: str = "double") -> Optional[Any]:
    """Device twin of ``_quantile_edges_2d_radix_njit``: ``(n_q, n_cols)`` device array of edges, or ``None`` without CUDA.

    ``arr2d`` is a NaN-free ``(n_rows, n_cols)`` array; ``quantiles`` are percentages in ``[0, 100]``.
    """
    if not _cuda_ok():
        return None
    import cupy as cp

    # Intentional float64: the values enter the device at double precision, the sort helper's type
    src = cp.asarray(arr2d, dtype=cp.float64)  # Intentional float64: the values enter the device at double precision, the sort helper's type
    n_rows, n_cols = int(src.shape[0]), int(src.shape[1])
    dtype = cp.float64 if real == "double" else cp.float32  # Intentional float64: the twin's statistic is compared with the host at double precision
    q_d = cp.asarray(quantiles, dtype=dtype).ravel()
    n_q = int(q_d.shape[0])
    edges = cp.empty((n_q, n_cols), dtype=dtype)
    if n_rows == 0 or n_cols == 0 or n_q == 0:
        return edges
    N = 2
    while N < n_rows:
        N *= 2
    kern = _kernel(cp, real)
    from .._device_budget import fit_bytes
    from .._device_sort_safe import device_room

    block_cols = max(1, min(n_cols, min(_SORT_BLOCK_BYTES, fit_bytes(device_room(cp)) // 2) // (8 * N)))  # the padded double sort matrix plus its sorted copy (two live copies) fit the room under the pool with their margin
    for c0 in range(0, n_cols, block_cols):
        c1 = min(n_cols, c0 + block_cols)
        kb = c1 - c0
        # Columns become sort rows: the padded (kb, N) double matrix with +inf padding, sorted by the device bitonic network
        M = cp.full((kb, N), cp.inf, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        M[:, :n_rows] = src[:, c0:c1].T
        sort_rows(cp, M, N)
        if real == "float":
            M = M.astype(cp.float32)
        else:
            M = cp.ascontiguousarray(M)
        out_blk = cp.empty((n_q, kb), dtype=dtype)
        total = n_q * kb
        threads = threads_for(kern, total)
        kern(((total + threads - 1) // threads,), (threads,), (M, cp.int64(N), cp.int64(n_rows), cp.int64(kb), q_d, cp.int64(n_q), out_blk))
        edges[:, c0:c1] = out_blk
    return edges


__all__ = ["quantile_edges_2d_radix_dev"]
