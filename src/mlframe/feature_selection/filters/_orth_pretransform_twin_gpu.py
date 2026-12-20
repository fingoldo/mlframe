"""GPU twin of ``apply_orth_pre_transform`` over a block of source columns: every ``(source column, pre-transform)`` pair of the conditional-basis routing in one fused launch.

``orth_pretransform_dev(src, ia, code, sd)`` returns the ``(n, K)`` matrix whose column ``k`` is the pre-transform ``code[k]`` of the resident source column ``src[ia[k]]``: ``raw`` (identity),
``log_abs`` (``log(|x| + 1e-12)``), ``sqrt_abs`` (``sign(x) * sqrt(|x|)``) and ``tanh`` (``tanh(x / sd[k])``, the frozen or the column's own std, the host's ``tanh(x)`` when it is not above the floor).
The routing host path built each pre-transformed column as its own double vector and uploaded the stacked ``(n, K)`` matrix; here only the source columns go up (a quarter of the bytes at four variants)
and the variants are made where the basis kernels read them. A 32 x 32 tile goes through shared memory, so the source rows are read and the ``(n, K)`` rows are written coalesced.

``orth_pretransform_row_std(block)`` is the per-column standard deviation of such a matrix in double precision (the constant pre-transforms are dropped by it, as the host's ``std <= 1e-12`` test does).

Type-generic source: ``{REAL}`` is the value type, one compiled module per type; the output has the input type.

Device memory: the ``(n, K)`` output block of the call; the caller's column block bounds K.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

#: Codes of the pre-transforms in the kernel.
PRETRANSFORM_CODE = {"raw": 0, "log_abs": 1, "sqrt_abs": 2, "tanh": 3}

_TILE = 32
_ROWS_PER_BLOCK = 8  # thread rows of a tile block: each thread handles four tile rows

_SRC = r"""
extern "C" __global__ void orth_pretransform_{REAL}(const {REAL}* __restrict__ S, const long long n, const int K, const int* __restrict__ ia,
                                                    const int* __restrict__ code, const {REAL}* __restrict__ sd, {REAL}* __restrict__ out)
{
    __shared__ {REAL} tile[32][33];
    __shared__ int s_ia[32], s_code[32];
    __shared__ {REAL} s_sd[32];
    const long long r0 = (long long)blockIdx.x * 32;
    const int k0 = blockIdx.y * 32;
    if (threadIdx.y == 0) {  // the spec of the tile's 32 outputs, read once per block instead of once per thread
        const int kk = k0 + threadIdx.x;
        const bool ok = kk < K;
        s_ia[threadIdx.x] = ok ? ia[kk] : 0;
        s_code[threadIdx.x] = ok ? code[kk] : 0;
        s_sd[threadIdx.x] = ok ? sd[kk] : {REAL}(1.0);
    }
    __syncthreads();
    for (int j = threadIdx.y; j < 32; j += blockDim.y) {
        const long long r = r0 + threadIdx.x;
        const int k = k0 + j;
        {REAL} o = {REAL}(0.0);
        if (r < n && k < K) {
            const {REAL} av = S[(long long)s_ia[j] * n + r];
            switch (s_code[j]) {
                case 0: o = av; break;
                case 1: o = log(fabs(av) + {REAL}(1e-12)); break;
                case 2: {
                    const {REAL} s = sqrt(fabs(av));
                    o = (av > {REAL}(0.0)) ? s : ((av < {REAL}(0.0)) ? -s : {REAL}(0.0));
                    break;
                }
                default: o = tanh(av / s_sd[j]); break;
            }
        }
        tile[j][threadIdx.x] = o;
    }
    __syncthreads();
    for (int j = threadIdx.y; j < 32; j += blockDim.y) {
        const long long r = r0 + j;
        const int k = k0 + threadIdx.x;
        if (r < n && k < K) out[r * K + k] = tile[threadIdx.x][j];
    }
}
"""

_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The pre-transform kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _BY_REAL:
            _BY_REAL[real] = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",)).get_function(f"orth_pretransform_{real}")
        return _BY_REAL[real]


def orth_pretransform_dev(src: Any, ia: Any, code: Any, sd: Any, real: str = "float") -> Any:
    """``(n, K)`` C-contiguous device matrix: column ``k`` is the pre-transform ``code[k]`` (``PRETRANSFORM_CODE``) of the row ``src[ia[k]]``, with ``tanh`` scaled by ``sd[k]``.

    ``src`` is the ``(P, n)`` C-contiguous device matrix of the source columns in the criterion dtype ``real``; ``ia`` / ``code`` are ``(K,)`` int32 and ``sd`` a ``(K,)`` value-type host or device vector.
    """
    import cupy as cp

    # Intentional float64: the ``double`` module evaluates the forms in double precision, as the host does
    dtype = cp.float64 if real == "double" else cp.float32
    n = int(src.shape[1])
    K = len(code)
    out = cp.empty((n, K), dtype=dtype)
    if K == 0 or n == 0:
        return out
    ia_d = cp.asarray(np.ascontiguousarray(ia, dtype=np.int32))
    code_d = cp.asarray(np.ascontiguousarray(code, dtype=np.int32))
    sd_d = cp.asarray(np.ascontiguousarray(sd, dtype=np.float64 if real == "double" else np.float32))  # Intentional float64: the double module takes double scales
    grid = ((n + _TILE - 1) // _TILE, (K + _TILE - 1) // _TILE)
    _kernel(cp, real)(grid, (_TILE, _ROWS_PER_BLOCK), (src, cp.int64(n), cp.int32(K), ia_d, code_d, sd_d, out))  # launch-ok: a 32 x 32 tile transposed through shared memory, 32 x 8 threads, the tile shape fixes the block
    return out


def orth_pretransform_row_std(block: Any) -> Any:
    """``(K,)`` device vector: the population standard deviation of every column of the ``(n, K)`` matrix, accumulated in double precision."""
    import cupy as cp

    wide = block.astype(cp.float64)  # Intentional float64: the constant-column test of the host is in double precision
    return wide.std(axis=0)
