"""GPU twin of ``_fast_host_ops.searchsorted_right``: ``np.searchsorted(edges, x, side="right")`` for ascending 1-D ``edges`` and a 1-D column.

One thread per element runs a binary search over the edges, in the common type of ``edges`` and ``x``. A NaN takes the last slot, as numpy
places it after every edge. Returns the int64 slots as a device array, or ``None`` without CUDA.

Type-generic source: ``{REAL}`` is the common value type of the edges and the column, one compiled module per type.
"""

from __future__ import annotations

from typing import Any, Optional

from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void searchsorted_right_{REAL}(const {REAL}* __restrict__ edges, const long long ne, const {REAL}* __restrict__ x,
        const long long n, long long* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const {REAL} v = x[i];
    if (v != v) { out[i] = ne; return; }
    long long lo = 0, hi = ne;
    while (lo < hi) {
        const long long mid = (lo + hi) >> 1;
        if (edges[mid] <= v) lo = mid + 1;
        else hi = mid;
    }
    out[i] = lo;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The binary-search kernel compiled for ``real`` (``"double"`` or ``"float"``)."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            mod = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",))
            _MODULES_BY_REAL[real] = mod.get_function(f"searchsorted_right_{real}")
        return _MODULES_BY_REAL[real]


def _cuda_available() -> bool:
    """True when cupy imports and the process sees at least one CUDA device."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def searchsorted_right_dev(edges: Any, x: Any, real: str = "double") -> "Optional[Any]":
    """Device twin of ``searchsorted_right(edges, x)``: int64 device vector of ``np.searchsorted(edges, x, side="right")``, or ``None`` without CUDA."""
    if not _cuda_available():
        return None
    import cupy as cp

    dt = cp.float64 if real == "double" else cp.float32  # Intentional float64: the twin's statistic is compared with the host at double precision
    e = cp.ascontiguousarray(cp.asarray(edges, dtype=dt).ravel())
    xs = cp.ascontiguousarray(cp.asarray(x, dtype=dt).ravel())
    n = int(xs.shape[0])
    out = cp.empty(n, dtype=cp.int64)
    if n == 0:
        return out
    kern = _kernel(cp, real)
    bd = threads_for(kern, n)
    kern(((n + bd - 1) // bd,), (bd,), (e, cp.int64(int(e.shape[0])), xs, cp.int64(n), out))
    return out


__all__ = ["searchsorted_right_dev"]
