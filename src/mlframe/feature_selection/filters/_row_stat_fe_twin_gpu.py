"""GPU twin of ``_row_stat_fe._standardised_block``: the ``(p, n)`` C-contiguous block of the standardised columns ``(A - mu) / sd``, with every
non-finite value set to 0 (the training mean), in one fused launch.

One thread per element of ``A``: it reads the value, its column's mean and spread, and writes the transposed position. Returns None when no CUDA
device is available, so the host path stays.

Type-generic source: ``{REAL}`` is the type of the input and output block, taken from the criterion dtype; ``{ACC}`` is the type of the
standardisation arithmetic and of the frozen mean and spread.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._fe_usability_signal import _crit_np_dtype
from ._twin_launch import threads_for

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


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    if real not in _MODULES_BY_REAL:
        src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
        _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"std_block_{real}")
    return _MODULES_BY_REAL[real]


def _cupy_or_none() -> Any:
    """The cupy module when a CUDA device is present, else None."""
    try:
        import cupy as cp

        return cp if cp.cuda.runtime.getDeviceCount() > 0 else None
    except Exception:
        return None


def standardised_block_gpu(A: Any, mu: Any, sd: Any) -> "np.ndarray | None":
    """Device form of ``_standardised_block(A, mu, sd)``: the ``(p, n)`` block on the host, or None without a CUDA device."""
    cp = _cupy_or_none()
    if cp is None:
        return None
    dtype = _crit_np_dtype()
    real = "float" if dtype == np.float32 else "double"
    A_host = np.asarray(A, dtype=dtype)
    n, p = A_host.shape
    if n == 0 or p == 0:
        return np.zeros((p, n), dtype=dtype)
    Ad = cp.ascontiguousarray(cp.asarray(A_host))
    # Intentional float64: the frozen mean and spread are staged in double, as the host arithmetic (A - mu) / sd promotes them
    mud = cp.asarray(np.asarray(mu, dtype=np.float64).ravel())
    # Intentional float64: the frozen spread is staged in double, as the host arithmetic (A - mu) / sd promotes it
    sdd = cp.asarray(np.asarray(sd, dtype=np.float64).ravel())
    out = cp.empty((p, n), dtype=dtype)
    k = _kernel(cp, real)
    total = n * p
    threads = threads_for(k, total)
    k(((total + threads - 1) // threads,), (threads,), (Ad, mud, sdd, out, np.int64(n), np.int32(p)))
    return out.get()


__all__ = ["standardised_block_gpu"]
