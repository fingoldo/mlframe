"""GPU twin of ``_random_fourier_features_fe._apply_rff_params``: the closed-form random Fourier expansion ``sqrt(2/m) * cos((X @ W) / bandwidth + b)``
of a ``(n, p)`` block into ``(n, m)`` columns, in one fused launch.

One thread per output cell: it accumulates the ``p`` products of its row of ``X`` with its column of ``W`` in double precision, adds the phase,
and writes the cosine. Nothing ``(n, m)`` in double is staged on the device beyond the output. Returns None when no CUDA device is available,
so the host path stays. ``X`` goes up in row blocks of at most ``_BLOCK_BYTES`` (the rows are independent).

Type-generic source: ``{REAL}`` is the type of the block ``X`` and of the output, taken from the criterion dtype; ``{ACC}`` is the type of the
projection, the phase and the cosine.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._device_blocks import item_blocks
from ._fe_usability_signal import _crit_np_dtype
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_BLOCK_BYTES = 256 << 20  # device bytes of one row block of X and its (rows, m) feature block

_SRC = r"""
extern "C" __global__ void rff_apply_{REAL}(const {REAL}* __restrict__ X, const {ACC}* __restrict__ W, const {ACC}* __restrict__ b, {REAL}* __restrict__ out,
                                           const long long n, const int p, const int m, const {ACC} inv_bw, const {ACC} scale)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * (long long)m) return;
    const long long i = idx / m;
    const int j = (int)(idx % m);
    {ACC} acc = ({ACC})0;
    for (int k = 0; k < p; ++k) {
        acc += ({ACC})X[i * p + k] * W[(long long)k * m + j];
    }
    const {ACC} z = acc * inv_bw + b[j];
    out[idx] = ({REAL})(cos(z) * scale);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"rff_apply_{real}")
        return _MODULES_BY_REAL[real]


def _cupy_or_none() -> Any:
    """The cupy module when a CUDA device is present, else None."""
    try:
        import cupy as cp

        return cp if cp.cuda.runtime.getDeviceCount() > 0 else None
    except Exception as exc:
        logger.debug("_cupy_or_none: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def apply_rff_params_gpu(X: Any, W: Any, b: Any, bandwidth: float) -> "np.ndarray | None":
    """Device form of ``_apply_rff_params(X, W, b, bandwidth)``: the ``(n, m)`` expansion on the host, or None without a CUDA device."""
    cp = _cupy_or_none()
    if cp is None:
        return None
    dtype = _crit_np_dtype()
    real = "float" if dtype == np.float32 else "double"
    X_host = X if hasattr(X, "shape") else np.asarray(X)
    if X_host.ndim == 1:
        X_host = X_host[:, None]
    n, p = int(X_host.shape[0]), int(X_host.shape[1])
    # the projection is summed in double, as the host does, so the device and host expansions agree
    Wd = cp.ascontiguousarray(cp.asarray(W, dtype=cp.float64))  # Intentional float64: the projection is summed in double precision
    m = int(Wd.shape[1])
    if n < 1:
        return np.empty((0, m), dtype=dtype)
    bd = cp.ascontiguousarray(cp.asarray(b, dtype=cp.float64).ravel())  # Intentional float64: the phase offsets are added in double precision
    k = _kernel(cp, real)
    scale = float(np.sqrt(2.0 / m))
    result = np.empty((n, m), dtype=dtype)
    # row blocks: the rows are independent, so the device holds at most _BLOCK_BYTES of one block of X and its (rows, m) features at once whatever n is
    for r0, r1 in item_blocks(cp, n, (p + m) * np.dtype(dtype).itemsize, _BLOCK_BYTES):
        rows = r1 - r0
        Xd = cp.ascontiguousarray(cp.asarray(X_host[r0:r1], dtype=dtype))
        out = cp.empty((rows, m), dtype=dtype)
        total = rows * m
        threads = threads_for(k, total)
        k(
            ((total + threads - 1) // threads,),
            (threads,),
            (Xd, Wd, bd, out, np.int64(rows), np.int32(p), np.int32(m), np.float64(1.0 / float(bandwidth)), np.float64(scale)),  # Intentional float64: the twin's statistic is compared with the host at double precision
        )
        result[r0:r1] = out.get()
    return result


__all__ = ["apply_rff_params_gpu"]
