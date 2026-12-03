"""GPU twin of ``_missingness_fe._bitpack_rows_njit``: the per-row bit-pack of an ``(n, k)`` missingness block into one int64 per row.

Kernel ``bitpack_rows``: one thread per row ORs ``1 << j`` for every non-zero ``arr[row, j]``, the same as the host loop. Block size from ``threads_for``.
Returns ``None`` without a usable CUDA device or when ``k`` exceeds 63 (the int64 word).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for

_SRC = r"""
extern "C" __global__ void bitpack_rows(const unsigned char* __restrict__ arr, const long long n, const int k, long long* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    long long acc = 0;
    for (int j = 0; j < k; ++j) {
        if (arr[i * k + j]) acc |= (1LL << j);
    }
    out[i] = acc;
}
"""

_MODULES: dict = {}


def _kernel(cp: Any) -> Any:
    """The bit-pack kernel, compiled once."""
    if "pack" not in _MODULES:
        _MODULES["pack"] = cp.RawModule(code=_SRC, options=("--std=c++14",)).get_function("bitpack_rows")
    return _MODULES["pack"]


def bitpack_rows_dev(arr: np.ndarray) -> "np.ndarray | None":
    """Device twin of ``_bitpack_rows_njit``: an int64 word per row, or ``None`` without a usable device or for ``k > 63``."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    host = np.ascontiguousarray(np.asarray(arr) != 0, dtype=np.uint8)
    n, k = host.shape
    if k > 63:
        return None
    kern = _kernel(cp)
    out = cp.empty(n, dtype=cp.int64)
    t = threads_for(kern, n)
    kern(((n + t - 1) // t,), (t,), (cp.asarray(host), cp.int64(n), cp.int32(k), out))
    return out.get()
