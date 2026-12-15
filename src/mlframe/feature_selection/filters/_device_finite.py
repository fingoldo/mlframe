"""Whether device arrays hold only finite values, in one reduction launch (``cupy.isfinite(x).all()`` is two: the elementwise mask and its reduction, with a boolean buffer between)."""
from __future__ import annotations

import threading
from typing import Any, Optional

_ALL_FINITE: Any = None
_LOCK = threading.Lock()


def _kernel(cp: Any) -> Any:
    """The ``all(isfinite(x))`` reduction, compiled once per process (per element type on first use)."""
    global _ALL_FINITE
    with _LOCK:
        if _ALL_FINITE is None:
            _ALL_FINITE = cp.ReductionKernel("T x", "bool y", "isfinite(x)", "a && b", "y = a", "true", "mlframe_all_finite")
        return _ALL_FINITE


def all_finite(cp: Any, x: Any, axis: Optional[int] = None, out: Any = None) -> Any:
    """Device ``bool`` (a 0-d array, or one per row / column with ``axis``) of whether every value of ``x`` is finite: ``cupy.isfinite(x).all(axis)`` in one launch.
    Integer and boolean arrays are finite throughout (``cupy.isfinite`` says so too); an empty reduction is ``True``. ``out`` (a bool array of the result's shape) receives the result
    in the same launch."""
    if x.dtype not in (cp.float32, cp.float64):  # Intentional float64: both float types reduce in their own type
        return cp.isfinite(x).all(axis=axis, out=out)
    return _kernel(cp)(x, axis=axis, out=out)
