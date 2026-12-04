"""GPU twin of ``supervised_binning.apply_bin_edges``: discretise an array against pre-fit bin edges in one fused launch.

The host computes ``searchsorted(edges[1:-1], x, side="right")`` and routes NaN rows to a sentinel code ``n_codes``. The twin runs one thread per
row: a binary search over the interior edges (the count of edges ``<=`` x, as ``side="right"`` gives) and the NaN sentinel. The integer codes are
exact, so the result equals the host codes for every row whose comparison is decided the same way in the chosen real type.

Type-generic source: ``{REAL}`` is the value and edge type, one compiled module per type. Selection equivalence is the bar.
"""

from __future__ import annotations

from typing import Any

from pyutilz.performance.gpu_hw_launch import block_size_for

import numpy as np
import threading

_SRC = r"""
extern "C" __global__ void apply_bin_edges_{REAL}(
        const {REAL}* __restrict__ x, const long long n, const {REAL}* __restrict__ inner, const long long m,
        const long long nan_code, int* __restrict__ codes)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const {REAL} v = x[i];
    if (isnan(v)) {
        codes[i] = (int)nan_code;
        return;
    }
    /* number of interior edges <= v (searchsorted side="right") */
    long long lo = 0, hi = m;
    while (lo < hi) {
        const long long mid = (lo + hi) >> 1;
        if (inner[mid] <= v) lo = mid + 1; else hi = mid;
    }
    codes[i] = (int)lo;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real)
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"apply_bin_edges_{real}")
        return _MODULES_BY_REAL[real]


def apply_bin_edges_dev(x: Any, edges: Any, dtype: type | None = None, real: str = "double") -> Any:
    """Device twin of ``apply_bin_edges(x, edges, dtype)``: a cupy integer array of codes.

    The dtype is picked as the host does (smallest integer type holding ``n_codes``, unless forced). NaN rows get the sentinel ``n_codes``.
    """
    import cupy as cp

    edges_h = np.asarray(edges, dtype=np.float64)  # Intentional float64: edges are the fit-time bin-edge contract, kept f64 as on the host
    n_codes = max(1, int(edges_h.size) - 1)
    if dtype is None:
        if n_codes < 127:
            dtype = np.int8
        elif n_codes < 32767:
            dtype = np.int16
        else:
            dtype = np.int32
    else:
        info_max = int(np.iinfo(np.dtype(dtype)).max)  # type: ignore[type-var,unused-ignore]
        if n_codes > info_max:
            raise ValueError(f"apply_bin_edges_dev: n_codes={n_codes} exceeds dtype {dtype} range (max {info_max})")
    # Intentional float64: the value cast follows the host, which compares in double; ``real`` selects the device compare type
    x_d = cp.ascontiguousarray(cp.asarray(x, dtype=cp.float64 if real == "double" else cp.float32).ravel())
    # Intentional float64: the inner edges are passed in the compare type of the chosen module (double by default)
    inner_d = cp.asarray(np.ascontiguousarray(edges_h[1:-1]), dtype=cp.float64 if real == "double" else cp.float32)
    n = int(x_d.shape[0])
    codes = cp.empty(n, dtype=cp.int32)
    kern = _kernel(cp, real)
    threads = block_size_for(kern, work_items=n)
    kern(
        ((n + threads - 1) // threads,),
        (threads,),
        (x_d, cp.int64(n), inner_d, cp.int64(int(inner_d.shape[0])), cp.int64(n_codes), codes),
    )
    return codes.astype(dtype)


__all__ = ["apply_bin_edges_dev"]
