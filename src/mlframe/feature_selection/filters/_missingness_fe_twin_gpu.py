"""GPU twin of ``_missingness_fe._bitpack_rows_njit``: the per-row bit-pack of an ``(n, k)`` missingness block into one int64 per row.

Kernel ``bitpack_rows``: one thread per row ORs ``1 << j`` for every non-zero ``arr[row, j]``, the same as the host loop. Block size from ``threads_for``.
Returns ``None`` without a usable CUDA device or when ``k`` exceeds 63 (the int64 word). The block goes up in row blocks of at most ``_BLOCK_BYTES`` (the rows are independent).

Criterion dtype: none, the kernel is integer-only (no float operand, so no ``crit_float_dtype`` choice applies).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._device_blocks import item_blocks
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_BLOCK_BYTES = 256 << 20  # device bytes of one row block of the flag matrix and its words

_SRC = r"""
// coalescing-ok: one thread per row of a row-major matrix built for this call; a copy made for one call costs more than the strided read (twin_wiring_candidates.md, strided-read table); a shared column-major copy is read by joint_counts_cm
extern "C" __global__ void bitpack_rows(const unsigned char* __restrict__ arr, const long long n, const int k, {XT}* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    {XT} acc = 0;
    for (int j = 0; j < k; ++j) {
        if (arr[i * k + j]) acc |= (({XT})1 << j);
    }
    out[i] = acc;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The bit-pack kernel, compiled once."""
    with _CACHE_LOCK:
        if "pack" not in _MODULES:
            _MODULES["pack"] = cp.RawModule(code=_SRC.replace("{XT}", "long long"), options=("--std=c++14",)).get_function("bitpack_rows")
        return _MODULES["pack"]


def bitpack_rows_dev(arr: np.ndarray) -> "np.ndarray | None":
    """Device twin of ``_bitpack_rows_njit``: an int64 word per row, or ``None`` without a usable device or for ``k > 63``."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    arr_h = arr if hasattr(arr, "shape") else np.asarray(arr)
    n, k = int(arr_h.shape[0]), int(arr_h.shape[1])
    if k > 63:
        return None
    kern = _kernel(cp)
    result = np.empty(n, dtype=np.int64)
    # row blocks: the rows are independent, so the device holds at most _BLOCK_BYTES of one block of the flags and its words at once whatever n is
    for r0, r1 in item_blocks(cp, n, k + 8, _BLOCK_BYTES):
        rows = r1 - r0
        packed = cp.ascontiguousarray((cp.asarray(arr_h[r0:r1]) != 0).astype(cp.uint8))
        out = cp.empty(rows, dtype=cp.int64)
        t = threads_for(kern, rows)
        kern(((rows + t - 1) // t,), (t,), (packed, cp.int64(rows), cp.int32(k), out))
        result[r0:r1] = out.get()
    return result
