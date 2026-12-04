"""GPU twin of ``_periodic_fe.apply_modular``: the residue ``x mod period`` (``op='mod'``), ``sin`` or ``cos`` of its phase (``op='sin'``,
``'cos'``) and the square wave ``floor(x / period) mod 2`` (``op='parity'``), with non-finite values scrubbed to 0, in one fused launch.

One thread per element. The input is staged in double precision because the residue of a large timestamp needs it (a float32 timestamp has a
resolution of 128); the output is written in the criterion dtype. Returns None when no CUDA device is available, so the host path stays.

Type-generic source: ``{REAL}`` is the type of the output, taken from the criterion dtype; ``{ACC}`` is the type of the residue and the phase.

Device memory: one column per call (a column block of width one) with the vectors of the same length that the kernel needs, so the footprint is the row count of the call times a few words and does not depend on how many columns the caller scores; the caller's row block bounds it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._fe_usability_signal import _crit_np_dtype
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_OP_CODES = {"mod": 0, "sin": 1, "cos": 2, "parity": 3}

_SRC = r"""
extern "C" __global__ void modular_{REAL}(const {ACC}* __restrict__ x, {REAL}* __restrict__ out, const long long n, const {ACC} p, const int op)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const {ACC} v = x[i];
    if (!isfinite(v)) {
        out[i] = ({REAL})0;
        return;
    }
    const {ACC} q = floor(v / p);
    if (op == 3) {
        out[i] = ({REAL})(q - ({ACC})2 * floor(q / ({ACC})2));
        return;
    }
    const {ACC} r = v - p * q;
    const {ACC} k = ({ACC})2 * ({ACC})3.141592653589793238462643383279 / p;
    {ACC} val = r;
    if (op == 1) val = sin(k * r);
    else if (op == 2) val = cos(k * r);
    out[i] = ({REAL})(isfinite(val) ? val : ({ACC})0);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"modular_{real}")
        return _MODULES_BY_REAL[real]


def _cupy_or_none() -> Any:
    """The cupy module when a CUDA device is present, else None."""
    try:
        import cupy as cp

        return cp if cp.cuda.runtime.getDeviceCount() > 0 else None
    except Exception as exc:
        logger.debug("_cupy_or_none: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def apply_modular_gpu(x: Any, period: float, op: str) -> "np.ndarray | None":
    """Device form of ``apply_modular(x, period, op)`` for host or device input: the host array of the same length and criterion dtype, or None without a CUDA device."""
    cp = _cupy_or_none()
    if cp is None:
        return None
    p = float(period)
    if p <= 0.0:
        raise ValueError(f"modular period must be > 0; got {p!r}")
    if op not in _OP_CODES:
        raise ValueError(f"modular op must be one of {tuple(_OP_CODES)}; got {op!r}")
    dtype = _crit_np_dtype()
    real = "float" if dtype == np.float32 else "double"
    arr = cp.ascontiguousarray(cp.asarray(x, dtype=cp.float64).ravel())  # Intentional float64: the residue is taken in double, as the host does (a float32 timestamp has resolution 128)
    n = int(arr.size)
    out = cp.empty(n, dtype=dtype)
    if n == 0:
        return out.get()  # type: ignore[no-any-return]
    k = _kernel(cp, real)
    threads = threads_for(k, n)
    k(((n + threads - 1) // threads,), (threads,), (arr, out, np.int64(n), np.float64(p), np.int32(_OP_CODES[op])))  # Intentional float64: the twin's statistic is compared with the host at double precision
    return out.get()  # type: ignore[no-any-return]


__all__ = ["apply_modular_gpu"]
