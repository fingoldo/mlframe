"""``|M - med|`` of a row-major ``(n, K)`` block in double, written column-major ``(K, n)``, in one tiled launch: the input of the per-column MAD median.

The robust scale took ``cp.abs(M - med)`` (a subtraction that widens a float32 block to double, then an absolute value: two full passes over a double ``(n, K)`` temporary) and the radix select
then transposed that double block to the column-major layout it reads (a third pass). This kernel reads the block once through the 32 x 33 shared tile of the tiled transpose and writes the
double column-major deviations once; the values are those of ``cp.abs(M.astype(float64) - med)``, bit for bit.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from ._raw_module_cache import RawModuleCache

_SRC = r"""
extern "C" __global__ void absdev_transpose(const {REAL}* __restrict__ in, const double* __restrict__ med, double* __restrict__ out, const long long n, const int K) {
    __shared__ double tile[32][33];
    const int tiles_k = (K + 31) / 32;
    const int bx = (int)(blockIdx.x % tiles_k);
    const long long by = blockIdx.x / tiles_k;
    const int col = bx * 32 + threadIdx.x;
    const double m = col < K ? med[col] : 0.0;
    for (int j = 0; j < 32; j += 8) {
        const long long row = by * 32 + threadIdx.y + j;
        if (row < n && col < K) tile[threadIdx.y + j][threadIdx.x] = fabs((double)in[row * (long long)K + col] - m);
    }
    __syncthreads();
    for (int j = 0; j < 32; j += 8) {
        const int orow = bx * 32 + threadIdx.y + j;
        const long long ocol = by * 32 + threadIdx.x;
        if (orow < K && ocol < n) out[(long long)orow * n + ocol] = tile[threadIdx.x][threadIdx.y + j];
    }
}
"""

_MODULES = {"float": RawModuleCache(_SRC.replace("{REAL}", "float")), "double": RawModuleCache(_SRC.replace("{REAL}", "double"))}


def fused_on() -> bool:
    """Whether the MAD deviations come from :func:`absdev_cm` (default) or from the subtract / abs / transpose chain (``MLFRAME_ABSDEV_TRANSPOSE=0``)."""
    return os.environ.get("MLFRAME_ABSDEV_TRANSPOSE", "1").strip().lower() not in ("0", "false", "off", "no")


def kernel(cp: Any, real: Any) -> Any:
    """``absdev_transpose`` compiled for the input element type ``real`` (float32 or double)."""
    return _MODULES["float" if np.dtype(real).itemsize == 4 else "double"].get(cp).get_function("absdev_transpose")


def absdev_cm(cp: Any, M: Any, med: Any) -> "Any | None":
    """The ``(K, n)`` C-contiguous double ``|M[:, k] - med[k]|`` of the C-contiguous ``(n, K)`` float32 / double ``M``, or ``None`` for another layout or type (the caller's chain applies)."""
    if M.ndim != 2 or M.dtype not in (cp.float32, cp.float64) or not M.flags.c_contiguous:
        return None
    n, K = int(M.shape[0]), int(M.shape[1])
    if n < 1 or K < 1:
        return None
    from ._gpu_resident_select_kernels import tiled_transpose_blocks

    med64 = cp.ascontiguousarray(med.reshape(-1), dtype=cp.float64)  # Intentional float64: the median and the deviations are double, as cp.abs(M - med) makes them
    if int(med64.shape[0]) != K:
        return None
    out = cp.empty((K, n), dtype=cp.float64)  # Intentional float64: the deviations are double, as cp.abs(M - med) makes them
    kernel(cp, M.dtype)((tiled_transpose_blocks(n, K),), (32, 8), (M, med64, out, np.int64(n), np.int32(K)))  # launch-ok: a 32x8 block over the 32x32 shared transpose tile, the tile is the algorithm
    return out
