"""GPU twin of ``discretization._null_binner._gather_code_columns``: ``out[j] = table[slots[j]]`` for every output row ``j``.

Kernel ``gather_code_columns_dev``: one thread per output byte. The table and the output are viewed as bytes, so one kernel serves every code dtype
(int8 to int64) with the exact bytes of the host copy. Adjacent threads copy adjacent bytes of one row, so the access is coalesced. Block size from
``threads_for``. Returns ``None`` without a usable CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void gather_code_columns_dev(const unsigned char* __restrict__ table, const long long* __restrict__ slots,
        const long long m, const long long row_bytes, unsigned char* __restrict__ out)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= m * row_bytes) return;
    const long long j = idx / row_bytes;
    const long long b = idx - j * row_bytes;
    out[idx] = table[slots[j] * row_bytes + b];
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The gather kernel, compiled once."""
    with _CACHE_LOCK:
        if "gather" not in _MODULES:
            _MODULES["gather"] = cp.RawModule(code=_SRC, options=("--std=c++14",)).get_function("gather_code_columns_dev")
        return _MODULES["gather"]


def gather_code_columns_dev(table: np.ndarray, slots: np.ndarray, out: np.ndarray) -> "np.ndarray | None":
    """Device twin of ``_gather_code_columns``: the ``(len(slots), n)`` array whose row ``j`` is ``table[slots[j]]``, with the dtype of ``out``, or
    ``None`` without a usable device. ``out`` is shaped and typed by the caller, as for the host kernel."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    m = int(slots.shape[0])
    row_bytes = int(out.shape[1]) * int(out.itemsize) if out.ndim == 2 else 0
    result = cp.zeros(out.shape, dtype=out.dtype)
    total = m * row_bytes
    if total == 0:
        return result.get()  # type: ignore[no-any-return]
    tbl = cp.ascontiguousarray(cp.asarray(table)).view(cp.uint8).reshape(-1)
    sl = cp.ascontiguousarray(cp.asarray(slots, dtype=cp.int64))
    kern = _kernel(cp)
    t = threads_for(kern, total)
    kern(((total + t - 1) // t,), (t,), (tbl, sl, cp.int64(m), cp.int64(row_bytes), result.view(cp.uint8).reshape(-1)))
    return result.get()  # type: ignore[no-any-return]
