"""GPU twin of ``_column_scan._scan_matrix_njit``: for every column of an ``(n, k)`` matrix, whether all values are finite and the minimum and
maximum of the finite values, in one fused launch.

One block per column walks the rows with a block-stride loop and reduces three values (an all-finite flag, the minimum and the maximum of the
finite entries) through dynamic shared memory. A column with no finite value gives ``lo = +inf`` and ``hi = -inf``, as the host does.

Type-generic source: ``{REAL}`` is the dtype of the matrix (float32 or double); the comparisons run on ``{ACC}``, the double value of each entry,
which is exact for both input types. Block size comes from ``threads_for``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void scan_cols_{REAL}(const {REAL}* __restrict__ m, const long long n, const int k,
                                           unsigned char* ok_out, {ACC}* lo_out, {ACC}* hi_out)
{
    extern __shared__ {ACC} sh[];
    const int bd = blockDim.x;
    {ACC}* s_lo = sh;
    {ACC}* s_hi = sh + bd;
    unsigned char* s_ok = (unsigned char*)(sh + 2 * bd);
    const int tid = threadIdx.x;
    const int j = blockIdx.x;
    {ACC} lo = 1.0 / 0.0, hi = -1.0 / 0.0;
    unsigned char good = 1;
    for (long long i = tid; i < n; i += bd) {
        const {ACC} x = ({ACC})m[i * (long long)k + j];
        if (!isfinite(x)) {
            good = 0;
        } else {
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }
    }
    s_lo[tid] = lo;
    s_hi[tid] = hi;
    s_ok[tid] = good;
    __syncthreads();
    int p = 1;
    while (p * 2 <= bd) p *= 2;
    if (tid + p < bd) {
        if (s_lo[tid + p] < s_lo[tid]) s_lo[tid] = s_lo[tid + p];
        if (s_hi[tid + p] > s_hi[tid]) s_hi[tid] = s_hi[tid + p];
        s_ok[tid] = s_ok[tid] & s_ok[tid + p];
    }
    __syncthreads();
    for (int st = p / 2; st > 0; st >>= 1) {
        if (tid < st) {
            if (s_lo[tid + st] < s_lo[tid]) s_lo[tid] = s_lo[tid + st];
            if (s_hi[tid + st] > s_hi[tid]) s_hi[tid] = s_hi[tid + st];
            s_ok[tid] = s_ok[tid] & s_ok[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        ok_out[j] = s_ok[0];
        lo_out[j] = s_lo[0];
        hi_out[j] = s_hi[0];
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel for ``real`` (``"float"`` or ``"double"``), compiled once per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            _MODULES[real] = cp.RawModule(code=_SRC.replace("{REAL}", real).replace("{ACC}", "double"), options=("--std=c++14",)).get_function(f"scan_cols_{real}")
        return _MODULES[real]


def scan_matrix_dev(m: np.ndarray) -> "tuple[np.ndarray, np.ndarray, np.ndarray] | None":
    """Per column of ``m``: ``(all finite, min of the finite values, max of the finite values)`` on the device, equal to ``_scan_matrix_njit``.

    Returns ``None`` when no CUDA device is usable, or the dtype is not float32 or double, so the host path stays in charge.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    try:
        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            return None
    except Exception as exc:  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        logger.debug("scan_matrix_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    m = np.asarray(m)
    if m.dtype not in (np.float32, np.float64) or m.ndim != 2:  # Intentional float64: the twin's statistic is compared with the host at double precision
        return None
    n, k = int(m.shape[0]), int(m.shape[1])
    dm = cp.ascontiguousarray(cp.asarray(m))
    real = "float" if dm.dtype == cp.float32 else "double"
    ok = cp.zeros(k, dtype=cp.uint8)
    # Intentional float64: column extrema are returned in double precision, as the host returns them
    lo = cp.empty(k, dtype=cp.float64)
    # Intentional float64: column extrema are returned in double precision, as the host returns them
    hi = cp.empty(k, dtype=cp.float64)
    if k == 0:
        return np.ones(0, dtype=bool), np.empty(0), np.empty(0)
    kernel = _kernel(cp, real)
    threads = threads_for(kernel, max(n, 1))
    kernel((k,), (threads,), (dm, cp.int64(n), cp.int32(k), ok, lo, hi), shared_mem=threads * 16 + threads)
    return ok.get().astype(bool), lo.get(), hi.get()


__all__ = ["scan_matrix_dev"]
