"""GPU twin of ``_orthogonal_shared.mean_fill_nonfinite``: the non-finite entries of an array are replaced by the mean of its finite entries (0 when
there are none), in one fused launch.

A single block does the whole job: its threads sum and count the finite values in a strided loop, reduce them in shared memory, and then write the
filled array with the same strided loop. The launch is one block because the fill needs the reduced mean, which a second block could not see
without a grid barrier. The block size is taken from ``threads_for`` and rounded down to a power of two for the tree reduction. Returns None when no
CUDA device is available, so the host path stays.

Type-generic source: ``{REAL}`` is the criterion dtype of the values and of the output; ``{ACC}`` is the type of the sum and of the count, kept in
double so the mean matches the host ``nanmean``.

Device memory: one array per call (a column block of width one), its mean-fill copy and one reduction slot; the caller's row block bounds n.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._fe_usability_signal import _crit_np_dtype
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void fill_nonfinite_{REAL}(const {REAL}* __restrict__ x, {REAL}* __restrict__ out, const long long n)
{
    extern __shared__ {ACC} shm[];
    {ACC}* s = shm;
    {ACC}* c = shm + blockDim.x;
    const int tid = threadIdx.x;
    {ACC} sum = 0;
    {ACC} cnt = 0;
    for (long long i = tid; i < n; i += blockDim.x) {
        const {REAL} v = x[i];
        if (isfinite(v)) {
            sum += ({ACC})v;
            cnt += ({ACC})1;
        }
    }
    s[tid] = sum;
    c[tid] = cnt;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) {
            s[tid] += s[tid + st];
            c[tid] += c[tid + st];
        }
        __syncthreads();
    }
    const {ACC} total_cnt = c[0];
    const {REAL} fill = (total_cnt > ({ACC})0) ? ({REAL})(s[0] / total_cnt) : ({REAL})0;
    for (long long i = tid; i < n; i += blockDim.x) {
        const {REAL} v = x[i];
        out[i] = isfinite(v) ? v : fill;
    }
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"fill_nonfinite_{real}")
        return _MODULES_BY_REAL[real]


def _cupy_or_none() -> Any:
    """The cupy module when a CUDA device is present, else None."""
    try:
        import cupy as cp

        return cp if cp.cuda.runtime.getDeviceCount() > 0 else None
    except Exception as exc:
        logger.debug("_cupy_or_none: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def mean_fill_nonfinite_gpu(x: Any, dtype: Any = None) -> "np.ndarray | None":
    """Device form of ``mean_fill_nonfinite(x)``: a filled copy of ``x`` (host or device array) in ``dtype`` (default the criterion dtype), or None without a CUDA device."""
    cp = _cupy_or_none()
    if cp is None:
        return None
    dtype = _crit_np_dtype() if dtype is None else np.dtype(dtype).type
    real = "float" if dtype == np.float32 else "double"
    arr = cp.asarray(x, dtype=dtype)
    shape = arr.shape
    a = cp.ascontiguousarray(arr).ravel()
    n = int(a.size)
    if n == 0:
        return np.empty(shape, dtype=dtype)
    k = _kernel(cp, real)
    threads = threads_for(k, n)
    threads = 1 << (int(threads).bit_length() - 1)
    out = cp.empty(n, dtype=dtype)
    k((1,), (threads,), (a, out, np.int64(n)), shared_mem=2 * 8 * threads)
    return out.get().reshape(shape)  # type: ignore[no-any-return]


__all__ = ["mean_fill_nonfinite_gpu"]
