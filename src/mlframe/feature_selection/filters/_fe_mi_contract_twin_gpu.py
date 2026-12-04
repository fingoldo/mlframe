"""GPU twin of ``_fe_mi_contract.quantize_mi_tiebreak`` applied elementwise: snap MI values to the tiebreaker grid.

One thread per value computes ``rint(mi / quantum) * quantum``. ``rint`` rounds half to even, as Python's ``round`` does. A non-positive quantum
or a non-finite value is returned unchanged. Returns ``None`` without CUDA.

Type-generic source: ``{REAL}`` is the value type, one compiled module per type.

Device memory: one column per call (a column block of width one) with the vectors of the same length that the kernel needs, so the footprint is the row count of the call times a few words and does not depend on how many columns the caller scores; the caller's row block bounds it.
"""

from __future__ import annotations

from typing import Any, Optional

from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void quantize_mi_{REAL}(const {REAL}* __restrict__ mi, const long long n, const {REAL} quantum, {REAL}* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const {REAL} m = mi[i];
    if (quantum <= 0 || !isfinite(m)) { out[i] = m; return; }
    out[i] = rint(m / quantum) * quantum;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The elementwise quantisation kernel compiled for ``real`` (``"double"`` or ``"float"``)."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            mod = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",))
            _MODULES_BY_REAL[real] = mod.get_function(f"quantize_mi_{real}")
        return _MODULES_BY_REAL[real]


def _cuda_available() -> bool:
    """True when cupy imports and the process sees at least one CUDA device."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def quantize_mi_tiebreak_dev(mi: Any, quantum: float, real: str = "double") -> "Optional[Any]":
    """Device twin of ``quantize_mi_tiebreak`` over an array: the snapped values as a device vector of the ``real`` type, or ``None`` without CUDA."""
    if not _cuda_available():
        return None
    import cupy as cp

    dt = cp.float64 if real == "double" else cp.float32  # Intentional float64: the twin's statistic is compared with the host at double precision
    m = cp.ascontiguousarray(cp.asarray(mi, dtype=dt).ravel())
    n = int(m.shape[0])
    out = cp.empty(n, dtype=dt)
    if n == 0:
        return out
    kern = _kernel(cp, real)
    bd = threads_for(kern, n)
    kern(((n + bd - 1) // bd,), (bd,), (m, cp.int64(n), dt(quantum), out))
    return out


__all__ = ["quantize_mi_tiebreak_dev"]
