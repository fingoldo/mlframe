"""GPU twin of ``_numba_utils_root_decision.column_fingerprints``: two independent 64-bit FNV-1a style lanes per column of an integer matrix.

Kernel ``column_fingerprints_dev``: one thread per column walks the rows in order, so each column sees its values exactly as the host loop does, and the
fingerprints equal the host's bit for bit. The matrix is row-major, so adjacent threads read adjacent columns of one row and the loads coalesce. The
kernel is integer-only (no real arithmetic), so no ``{REAL}`` placeholder is needed. Block size from ``threads_for``. Returns ``None`` without a usable
CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for

_SRC = r"""
extern "C" __global__ void column_fingerprints_dev(const unsigned long long* __restrict__ bits, const long long n, const long long k,
        unsigned long long* __restrict__ out)
{
    const long long j = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (j >= k) return;
    unsigned long long h1 = 14695981039346656037ULL;
    unsigned long long h2 = 0x9E3779B97F4A7C15ULL;
    for (long long i = 0; i < n; ++i) {
        const unsigned long long v = bits[i * k + j];
        h1 = (h1 ^ v) * 1099511628211ULL;
        const unsigned long long x = (h2 ^ (v + 0x632BE59BD9B4E019ULL)) * 0xC2B2AE3D27D4EB4FULL;
        h2 = x ^ (x >> 29);
    }
    out[2 * j] = h1;
    out[2 * j + 1] = h2;
}
"""

_MODULES: dict = {}


def _kernel(cp: Any) -> Any:
    """The fingerprint kernel, compiled once."""
    if "fp" not in _MODULES:
        _MODULES["fp"] = cp.RawModule(code=_SRC, options=("--std=c++14",)).get_function("column_fingerprints_dev")
    return _MODULES["fp"]


def column_fingerprints_dev(bits: np.ndarray) -> "np.ndarray | None":
    """Device twin of ``column_fingerprints``: the ``(k, 2)`` uint64 fingerprints of the columns of the ``(n, k)`` integer matrix ``bits``, or ``None``
    without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    mat = np.ascontiguousarray(np.asarray(bits), dtype=np.uint64)
    n, k = mat.shape
    out = cp.zeros((k, 2), dtype=cp.uint64)
    if k == 0:
        return out.get()
    kern = _kernel(cp)
    t = threads_for(kern, k)
    kern(((k + t - 1) // t,), (t,), (cp.asarray(mat), cp.int64(n), cp.int64(k), out))
    return out.get()
