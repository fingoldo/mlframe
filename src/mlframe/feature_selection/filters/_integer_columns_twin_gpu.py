"""GPU twin of ``_integer_columns.is_integer_col``: whether every finite value of a column is a whole number.

Kernel ``count_nonint``: one thread per value counts the finite values and the finite non-integral ones into two 64-bit integer atomics. The
verdict is ``finite > 0 and non_integral == 0``, the host's rule. Block size from ``threads_for``. Returns ``None`` without a usable CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void count_nonint(const {ACC}* __restrict__ x, const long long n, unsigned long long* __restrict__ counts)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const {ACC} v = x[i];
    if (!isfinite(v)) return;
    atomicAdd(&counts[0], 1ULL);
    if (v != floor(v)) atomicAdd(&counts[1], 1ULL);
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The count kernel, compiled once for double precision."""
    with _CACHE_LOCK:
        if "count" not in _MODULES:
            # Intentional float64: the integer test is exact only on the double value of each entry
            _MODULES["count"] = cp.RawModule(code=_SRC.replace("{ACC}", "double"), options=("--std=c++14",)).get_function("count_nonint")
        return _MODULES["count"]


def is_integer_col_dev(x: np.ndarray) -> "bool | None":
    """Device twin of ``is_integer_col``: the verdict, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    # Intentional float64: the value is tested at double precision, as the host test does
    vals = cp.ascontiguousarray(cp.asarray(x, dtype=cp.float64).ravel())
    n = int(vals.size)
    kern = _kernel(cp)
    counts = cp.zeros(2, dtype=cp.uint64)
    t = threads_for(kern, n)
    kern(((n + t - 1) // t,), (t,), (vals, cp.int64(n), counts))
    finite, non_int = (int(v) for v in counts.get())
    return bool(finite > 0 and non_int == 0)
