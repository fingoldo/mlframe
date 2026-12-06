"""GPU twin of ``_column_gather.gather_columns_cm``: the columns ``cols`` of a row-major matrix as a column-major ``(len(cols), padded rows)`` block.

One fused launch with a thread per (output row, selected column) pair reads ``data[r, cols[j]]`` once and writes ``out[j, r]`` coalesced along
the rows; the padded tail is written as zeros. Element type is the dtype of the output, one module per type.

Returns ``None`` when no CUDA device is usable or the dtype has no C twin here, so the host path stays in charge.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_C_TYPES = {
    np.dtype(np.uint8): "unsigned char",
    np.dtype(np.int8): "signed char",
    np.dtype(np.int16): "short",
    np.dtype(np.int32): "int",
    np.dtype(np.int64): "long long",
    np.dtype(np.float32): "float",
    np.dtype(np.float64): "double",  # Intentional float64: the twin's statistic is compared with the host at double precision
}

_SRC = r"""
extern "C" __global__ void gather_cm(const {REAL}* __restrict__ data, const long long n_rows, const long long k_cols,
                                        const long long* __restrict__ cols, const long long m_cols, const long long n_pad, {REAL}* out)
{
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long j = (long long)blockIdx.y;
    if (r >= n_pad || j >= m_cols) return;
    const {REAL} zero = ({REAL})0;
    out[j * n_pad + r] = r < n_rows ? data[r * k_cols + cols[j]] : zero;
}

// a block stages TR consecutive rows of the matrix (read coalesced, row after row) and writes every selected column of them as a contiguous run
extern "C" __global__ void gather_cm_tiled(const {REAL}* __restrict__ data, const long long n_rows, const long long k_cols,
                                           const long long* __restrict__ cols, const long long m_cols, const long long n_pad, {REAL}* out)
{
    extern __shared__ char raw[];
    {REAL}* tile = ({REAL}*)raw;
    const long long r0 = (long long)blockIdx.x * TR;
    const long long rows = (n_rows - r0 < TR) ? (n_rows - r0) : TR;
    const long long total = (rows > 0 ? rows : 0) * k_cols;
    for (long long i = threadIdx.x; i < total; i += blockDim.x) tile[i] = data[r0 * k_cols + i];
    __syncthreads();
    const {REAL} zero = ({REAL})0;
    for (long long j = 0; j < m_cols; ++j) {
        for (long long t = threadIdx.x; t < TR; t += blockDim.x) {
            const long long r = r0 + t;
            if (r < n_pad) out[j * n_pad + r] = t < rows ? tile[t * k_cols + cols[j]] : zero;
        }
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()
_TILE_ROWS = 128


def _kernel(cp: Any, dt: np.dtype) -> Any:
    """The gather kernel for one element type, compiled once per type."""
    with _CACHE_LOCK:
        if dt not in _MODULES:
            code = _SRC.replace("{REAL}", _C_TYPES[dt]).replace("TR", str(_TILE_ROWS))
            mod = cp.RawModule(code=code, options=("--std=c++14",))
            _MODULES[dt] = (mod.get_function("gather_cm"), mod.get_function("gather_cm_tiled"))
        return _MODULES[dt]


def gather_columns_cm_dev(data: np.ndarray, cols: np.ndarray, *, pad_to: int = 1, dtype: "np.dtype | type" = np.uint8, variant: str = "tiled") -> "np.ndarray | None":
    """Device gather equal to ``_column_gather.gather_columns_cm(data, cols, pad_to=pad_to, dtype=dtype)``, returned as a host array.

    Returns ``None`` when no CUDA device is usable or the element type is not one of the supported C types.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    try:
        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            return None
    except Exception as exc:  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        logger.debug("gather_columns_cm_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    dt = np.dtype(dtype)
    if dt not in _C_TYPES:
        return None
    cols = cp.ascontiguousarray(cp.asarray(cols, dtype=cp.int64))
    n, k = int(data.shape[0]), int(data.shape[1]) if data.ndim == 2 else 1
    step = max(1, int(pad_to))
    n_pad = -(-n // step) * step
    m = int(cols.shape[0])
    out = cp.zeros((m, n_pad), dtype=dt)
    if n and m:
        src = cp.ascontiguousarray(cp.asarray(data).reshape(n, k).astype(dt, copy=False))
        dcols = cols
        plain, tiled = _kernel(cp, dt)
        if variant != "plain" and _TILE_ROWS * k * dt.itemsize <= 48 * 1024:
            # the plain form read one element per row at a stride of the matrix width (5% load efficiency)
            tiled(((n_pad + _TILE_ROWS - 1) // _TILE_ROWS,), (256,), (src, cp.int64(n), cp.int64(k), dcols, cp.int64(m), cp.int64(n_pad), out), shared_mem=_TILE_ROWS * k * dt.itemsize)  # launch-ok: the tile kernel reads a fixed 256-thread tile (rows per tile is a compile-time constant)
        else:
            threads = threads_for(plain, n_pad)
            plain(((n_pad + threads - 1) // threads, m), (threads,), (src, cp.int64(n), cp.int64(k), dcols, cp.int64(m), cp.int64(n_pad), out))
    return out.get()  # type: ignore[no-any-return]


__all__ = ["gather_columns_cm_dev"]
