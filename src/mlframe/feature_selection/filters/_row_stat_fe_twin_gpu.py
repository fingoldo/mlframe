"""GPU twin of ``_row_stat_fe._standardised_block``: the ``(p, n)`` C-contiguous block of the standardised columns ``(A - mu) / sd``, with every
non-finite value set to 0 (the training mean), in one fused launch.

One thread per element of ``A``: it reads the value, its column's mean and spread, and writes the transposed position. Returns None when no CUDA
device is available, so the host path stays. ``A`` goes up in column blocks of at most ``_BLOCK_BYTES`` (the columns are independent).

Type-generic source: ``{REAL}`` is the type of the input and output block, taken from the criterion dtype; ``{ACC}`` is the type of the
standardisation arithmetic and of the frozen mean and spread.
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

_BLOCK_BYTES = 256 << 20  # device bytes of one column block of A and its (width, n) output

_SRC = r"""
extern "C" __global__ void std_block_{REAL}(const {REAL}* __restrict__ A, const {ACC}* __restrict__ mu, const {ACC}* __restrict__ sd, {REAL}* __restrict__ out, const long long n, const int p)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * (long long)p) return;
    const long long i = idx / p;
    const int j = (int)(idx % p);
    const {ACC} z = ((({ACC})A[idx]) - mu[j]) / sd[j];
    out[(long long)j * n + i] = ({REAL})(isfinite(z) ? z : ({ACC})0);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"std_block_{real}")
        return _MODULES_BY_REAL[real]


def _cupy_or_none() -> Any:
    """The cupy module when a CUDA device is present, else None."""
    try:
        import cupy as cp

        return cp if cp.cuda.runtime.getDeviceCount() > 0 else None
    except Exception as exc:
        logger.debug("_cupy_or_none: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def standardised_block_gpu(A: Any, mu: Any, sd: Any) -> "np.ndarray | None":
    """Device form of ``_standardised_block(A, mu, sd)`` for host or device input: the ``(p, n)`` block on the host, or None without a CUDA device."""
    cp = _cupy_or_none()
    if cp is None:
        return None
    dtype = _crit_np_dtype()
    real = "float" if dtype == np.float32 else "double"
    A_host = A if hasattr(A, "shape") else np.asarray(A)
    n, p = int(A_host.shape[0]), int(A_host.shape[1])
    if n == 0 or p == 0:
        return np.zeros((p, n), dtype=dtype)
    mu_h = np.asarray(mu.get() if hasattr(mu, "get") else mu).ravel()
    sd_h = np.asarray(sd.get() if hasattr(sd, "get") else sd).ravel()
    k = _kernel(cp, real)
    result = np.empty((p, n), dtype=dtype)
    # column blocks: the columns are independent, so the device holds at most _BLOCK_BYTES of one block of A and its (width, n) output at once whatever p is
    for c0, c1 in item_blocks(cp, p, 2 * n * np.dtype(dtype).itemsize, _BLOCK_BYTES):
        w = c1 - c0
        Ad = cp.ascontiguousarray(cp.asarray(A_host[:, c0:c1], dtype=dtype))
        mud = cp.asarray(mu_h[c0:c1], dtype=cp.float64).ravel()  # Intentional float64: the frozen mean is staged in double, as the host arithmetic (A - mu) / sd promotes it
        sdd = cp.asarray(sd_h[c0:c1], dtype=cp.float64).ravel()  # Intentional float64: the frozen spread is staged in double, as the host arithmetic (A - mu) / sd promotes it
        out = cp.empty((w, n), dtype=dtype)
        total = n * w
        threads = threads_for(k, total)
        k(((total + threads - 1) // threads,), (threads,), (Ad, mud, sdd, out, np.int64(n), np.int32(w)))
        result[c0:c1] = out.get()
    return result


__all__ = ["standardised_block_gpu"]
