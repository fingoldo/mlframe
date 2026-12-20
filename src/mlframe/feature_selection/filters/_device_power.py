"""Small integer powers of a device array by multiplication instead of ``cupy.power``.

``cupy.power(x, 2)`` runs the device ``pow`` in double precision: on a GeForce card (double at 1/32 of the single rate) a 10-million-element square takes 32.9 ms against 1.9 ms for ``x * x`` (cube 41.7 against 8.0 ms),
and the device ``pow`` is not correctly rounded, so it disagrees with the correctly rounded product in 23 percent of the elements of a standard normal sample (cube 34 percent), while numpy's ``power`` disagrees
with the product in 0.19 percent (square) and 26 percent (cube). The multiplication form is therefore both much faster and at least as close to the correctly rounded value; reciprocals use the correctly rounded
division. Non-floating dtypes and other exponents keep ``power``. Numpy inputs are untouched.
"""

from __future__ import annotations

from typing import Any

__all__ = ["nan_sign", "small_power", "zero_ceiling_power", "ZERO_CEILING"]

ZERO_CEILING = 1e9  # the value the negative-power unaries give at an exact zero (``feature_engineering._safe_pow``)


def small_power(xp: Any, x: Any, p: float) -> Any:
    """``x ** p`` for the exponents 2, 3, -1, -2 and -3 of a floating cupy array by multiplication and division; every other case is ``xp.power(x, p)``."""
    if getattr(xp, "__name__", "") != "cupy" or getattr(x, "dtype", None) is None or x.dtype.kind != "f":
        return xp.power(x, p)
    from ._device_power_ktc import small_power_auto

    fused = small_power_auto(x, p)
    if fused is not None:
        return fused
    if p == 2:
        return x * x
    if p == 3:
        return x * x * x
    if p == -1:
        return 1.0 / x
    if p == -2:
        return 1.0 / (x * x)
    if p == -3:
        return 1.0 / (x * x * x)
    return xp.power(x, p)


def nan_sign(xp: Any, x: Any) -> Any:
    """``sign(x)`` with NaN kept NaN, as ``numpy.sign`` gives (``cupy.sign`` returns 0 for NaN, so a NaN operand became a finite 0 in a device unary or ``signed`` binary)."""
    return xp.where(xp.isnan(x), x, xp.sign(x))


def zero_ceiling_power(xp: Any, x: Any, p: float) -> Any:
    """``x ** p`` for the negative-power unaries (``reciproc``, ``invsquared``, ``invqubed``, ``invcbrt``, ``invsqrt``) with ``ZERO_CEILING`` at an exact zero, as the host
    registry's ``_safe_pow`` gives (an infinity there turns into NaN once a binary op multiplies it by another zero); every nonzero element is ``small_power`` of it.
    """
    zero = x == 0
    one = xp.asarray(1, dtype=x.dtype)
    r = small_power(xp, xp.where(zero, one, x), p)
    return xp.where(zero, xp.asarray(ZERO_CEILING, dtype=r.dtype), r)
