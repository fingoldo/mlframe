"""GPU twin of ``_column_gather.gather_columns_cm``: the columns ``cols`` of a row-major matrix as a column-major ``(len(cols), padded rows)`` block.

One fused launch with a thread per (output row, selected column) pair reads ``data[r, cols[j]]`` once and writes ``out[j, r]`` coalesced along
the rows; the padded tail is written as zeros. Element type is the dtype of the output, one module per type.

Returns ``None`` when no CUDA device is usable or the dtype has no C twin here, so the host path stays in charge.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for

_C_TYPES = {
    np.dtype(np.uint8): "unsigned char",
    np.dtype(np.int8): "signed char",
    np.dtype(np.int16): "short",
    np.dtype(np.int32): "int",
    np.dtype(np.int64): "long long",
    np.dtype(np.float32): "float",
    np.dtype(np.float64): "double",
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
"""

_MODULES: dict = {}


def _kernel(cp: Any, dt: np.dtype) -> Any:
    """The gather kernel for one element type, compiled once per type."""
    if dt not in _MODULES:
        code = _SRC.replace("{REAL}", _C_TYPES[dt])
        _MODULES[dt] = cp.RawModule(code=code, options=("--std=c++14",)).get_function("gather_cm")
    return _MODULES[dt]


def gather_columns_cm_dev(data: np.ndarray, cols: np.ndarray, *, pad_to: int = 1, dtype: "np.dtype | type" = np.uint8) -> "np.ndarray | None":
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
    except Exception:
        return None
    dt = np.dtype(dtype)
    if dt not in _C_TYPES:
        return None
    cols = np.ascontiguousarray(cols, dtype=np.int64)
    n, k = int(data.shape[0]), int(np.shape(data)[1]) if np.ndim(data) == 2 else 1
    step = max(1, int(pad_to))
    n_pad = -(-n // step) * step
    m = int(cols.shape[0])
    out = cp.zeros((m, n_pad), dtype=dt)
    if n and m:
        src = cp.ascontiguousarray(cp.asarray(np.asarray(data).reshape(n, k), dtype=dt))
        dcols = cp.asarray(cols)
        kernel = _kernel(cp, dt)
        threads = threads_for(kernel, n_pad)
        grid = ((n_pad + threads - 1) // threads, m)
        kernel(grid, (threads,), (src, cp.int64(n), cp.int64(k), dcols, cp.int64(m), cp.int64(n_pad), out))
    return out.get()


__all__ = ["gather_columns_cm_dev"]
