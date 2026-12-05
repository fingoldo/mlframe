"""GPU twin of ``_mrmr_degenerate._float_is_constant_kernel``: whether the non-NaN entries of a float column are non-empty and all equal.

Kernel ``constant_scan_{ACC}``: one thread per entry skips NaN, counts the rest, and folds the value into a minimum and a maximum with 64-bit atomics on
an order-preserving integer key of the double (the sign bit is flipped for non-negative values and all bits for negative ones; -0.0 is first
normalised to +0.0 so it equals 0.0, as the host comparison does). The column is constant iff the count is positive and the minimum key equals the
maximum key, so -inf and +inf differ. Block size from ``threads_for``. Returns ``None`` without a usable CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
__device__ unsigned long long order_key(double v)
{
    if (v == 0.0) v = 0.0;
    const unsigned long long bits = (unsigned long long)__double_as_longlong(v);
    return (bits & 0x8000000000000000ULL) ? ~bits : (bits | 0x8000000000000000ULL);
}

extern "C" __global__ void constant_scan(const {ACC}* __restrict__ x, const long long n, unsigned long long* __restrict__ state)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const {ACC} v = x[i];
    if (v != v) return;
    const unsigned long long key = order_key(v);
    atomicAdd(&state[0], 1ULL);
    atomicMin(&state[1], key);
    atomicMax(&state[2], key);
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The constant-scan kernel, compiled once for double precision."""
    with _CACHE_LOCK:
        if "scan" not in _MODULES:
            # Intentional float64: the column is compared at double precision, so values that differ below single precision are still distinct
            _MODULES["scan"] = cp.RawModule(code=_SRC.replace("{ACC}", "double"), options=("--std=c++14",)).get_function("constant_scan")
        return _MODULES["scan"]


def float_is_constant_dev(values: np.ndarray) -> "bool | None":
    """Device twin of ``_float_is_constant_kernel``: ``True`` iff the non-NaN entries are non-empty and all equal, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    # Intentional float64: values enter the device at double precision (a device array is used in place)
    dev = cp.asarray(values, dtype=cp.float64).ravel()
    n = int(dev.size)
    if n == 0:
        return False
    kern = _kernel(cp)
    state = cp.asarray(np.array([0, np.iinfo(np.uint64).max, 0], dtype=np.uint64))
    t = threads_for(kern, n)
    kern(((n + t - 1) // t,), (t,), (cp.ascontiguousarray(dev), cp.int64(n), state))
    count, lo, hi = (int(v) for v in state.get())
    return bool(count > 0 and lo == hi)
