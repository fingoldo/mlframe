"""GPU twin of ``_ksg._count_within_eps``: for each point, the number of other points whose value lies in the open band ``(x - eps, x + eps)``.

The values are sorted on the device with the bitonic network of ``_gpu_bitonic_rank``; one thread per point then runs two binary searches over the
sorted row (lower bound of ``x - eps + 1e-12``, upper bound of ``x + eps - 1e-12``) and subtracts its own entry. The search is bounded by the real
length, so the +inf padding of the power-of-two row never enters a band. Block size comes from ``threads_for``. Returns ``None`` without a CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_bitonic_rank import pad_rows, sort_rows
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
// Lower bound of x in the ascending row s[0..m): first index with s[idx] >= x.
__device__ long long lower_bound_{REAL}(const {REAL}* __restrict__ s, const long long m, const {REAL} x)
{
    long long lo = 0, hi = m;
    while (lo < hi) {
        const long long mid = (lo + hi) / 2;
        if (s[mid] < x) lo = mid + 1; else hi = mid;
    }
    return lo;
}

// Upper bound of x in the ascending row s[0..m): first index with s[idx] > x.
__device__ long long upper_bound_{REAL}(const {REAL}* __restrict__ s, const long long m, const {REAL} x)
{
    long long lo = 0, hi = m;
    while (lo < hi) {
        const long long mid = (lo + hi) / 2;
        if (s[mid] <= x) lo = mid + 1; else hi = mid;
    }
    return lo;
}

extern "C" __global__ void count_within_eps(const {REAL}* __restrict__ arr, const {REAL}* __restrict__ sorted_arr, const {REAL}* __restrict__ eps,
        const long long m, long long* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= m) return;
    const {REAL} x = arr[i];
    const {REAL} e = eps[i];
    // The band bounds are formed in the same order as the host form: (x - eps) + 1e-12 and (x + eps) - 1e-12, both in double.
    const {REAL} lo = (x - e) + ({REAL})1e-12;
    const {REAL} hi = (x + e) - ({REAL})1e-12;
    const long long lo_idx = lower_bound_{REAL}(sorted_arr, m, lo);
    const long long hi_idx = upper_bound_{REAL}(sorted_arr, m, hi);
    // The point itself is always inside its band, so one is removed; a band that is empty after the bounds gives zero.
    const long long c = (hi_idx - lo_idx) - 1;
    out[i] = c > 0 ? c : 0;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The band-count kernel compiled once. Intentional float64: the KSG distances and the band bounds are compared at double precision with the host form."""
    with _CACHE_LOCK:
        if "count" not in _MODULES:
            code = _SRC.replace("{REAL}", "double")  # Intentional float64: band bounds compared exactly with the host searchsorted form
            _MODULES["count"] = cp.RawModule(code=code, options=("--std=c++14",)).get_function("count_within_eps")
        return _MODULES["count"]


def _cuda(cp: Any) -> bool:
    """Return True when the given cupy module reports at least one CUDA device; False on any error."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:
        logger.debug("_cuda: %s: %s; the host path serves", type(exc).__name__, exc)
        return False


def count_within_eps_dev(arr_1d: np.ndarray, eps: np.ndarray, variant: str = "sort") -> "np.ndarray | None":
    """Device form of ``_ksg._count_within_eps``: int64 counts per point, or ``None`` when no CUDA device is usable."""
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    arr = cp.ascontiguousarray(cp.asarray(arr_1d, dtype=cp.float64).ravel())  # Intentional float64: KSG distances need f64 accuracy
    e = cp.ascontiguousarray(cp.asarray(eps, dtype=cp.float64).ravel())  # Intentional float64: KSG distances need f64 accuracy
    m = int(arr.shape[0])
    if m == 0:
        return np.zeros(0, dtype=np.int64)
    if variant == "bitonic":
        padded, _lens, N = pad_rows(cp, [arr.get()])
        sorted_row = sort_rows(cp, padded, N)[0]
    else:
        # the library radix sort of the column itself: the bitonic network padded it to a power of two and ran O(n log^2 n) compare-exchanges
        sorted_row = cp.sort(arr)
    kernel = _kernel(cp)
    out = cp.empty(m, dtype=cp.int64)
    threads = threads_for(kernel, m)
    kernel(((m + threads - 1) // threads,), (threads,), (arr, sorted_row, e, cp.int64(m), out))
    return np.asarray(out.get(), dtype=np.int64)


__all__ = ["count_within_eps_dev"]
