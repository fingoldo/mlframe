"""GPU twin of ``_device_power.small_power``: ``x ** p`` of a floating array as one elementwise kernel.

The exponents 2, 3, -1, -2 and -3 are computed by multiplication and division, as the host form does. Any other exponent calls ``pow`` in the
``{REAL}`` type. Returns ``None`` without CUDA.

Type-generic source: ``{REAL}`` is the value type, one compiled module per type.
"""

from __future__ import annotations

from typing import Any, Optional

from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void small_power_{REAL}(const {REAL}* __restrict__ x, const long long n, const int mode, const {REAL} p, {REAL}* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const {REAL} v = x[i];
    {REAL} r;
    switch (mode) {
        case 2: r = v * v; break;
        case 3: r = v * v * v; break;
        case -1: r = ({REAL})1 / v; break;
        case -2: r = ({REAL})1 / (v * v); break;
        case -3: r = ({REAL})1 / (v * v * v); break;
        default: r = pow(v, p);
    }
    out[i] = r;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()
_MULTIPLY_EXPONENTS: dict[float, int] = {2: 2, 3: 3, -1: -1, -2: -2, -3: -3}


def _kernel(cp: Any, real: str) -> Any:
    """The elementwise power kernel compiled for ``real`` (``"double"`` or ``"float"``)."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            mod = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",))
            _MODULES_BY_REAL[real] = mod.get_function(f"small_power_{real}")
        return _MODULES_BY_REAL[real]


def _cuda_available() -> bool:
    """True when cupy imports and the process sees at least one CUDA device."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def small_power_dev(x: Any, p: float, real: str = "double") -> "Optional[Any]":
    """Device twin of ``small_power(cupy, x, p)``: ``x ** p`` as a device array of the ``real`` type, or ``None`` without CUDA."""
    if not _cuda_available():
        return None
    import cupy as cp

    dt = cp.float64 if real == "double" else cp.float32  # Intentional float64: the twin's statistic is compared with the host at double precision
    v = cp.ascontiguousarray(cp.asarray(x, dtype=dt).ravel())
    n = int(v.shape[0])
    out = cp.empty(n, dtype=dt)
    if n == 0:
        return out.reshape(cp.asarray(x).shape)
    mode = _MULTIPLY_EXPONENTS.get(p, 0)
    kern = _kernel(cp, real)
    bd = threads_for(kern, n)
    kern(((n + bd - 1) // bd,), (bd,), (v, cp.int64(n), cp.int32(mode), dt(p), out))
    return out.reshape(cp.asarray(x).shape)


__all__ = ["small_power_dev"]
