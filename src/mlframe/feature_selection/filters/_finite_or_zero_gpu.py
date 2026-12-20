"""``cp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)`` as one elementwise kernel.

cupy's ``nan_to_num`` checks its arguments in Python on every call (about 1.4 ms of host time per call) before it launches its kernel; the kernel here takes one launch and no checks, and gives the
same values (a non-finite entry becomes 0, a finite one is kept). A non-float input goes through cupy's own function.
"""

from __future__ import annotations

from typing import Any

_KERNEL: Any = None


def finite_or_zero(cp: Any, x: Any) -> Any:
    """A copy of the device array ``x`` with every NaN and infinity replaced by 0."""
    global _KERNEL
    if x.dtype.kind != "f":
        return cp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if _KERNEL is None:
        _KERNEL = cp.ElementwiseKernel("T x", "T y", "y = isfinite(x) ? x : (T)0", "mlframe_finite_or_zero")
    return _KERNEL(x)


__all__ = ["finite_or_zero"]
