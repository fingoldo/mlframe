"""Kernel-tuning entry of ``is_integer_col`` (exactly-integer-valued column test): host probe-then-pass against the device twin, swept in every placement."""

from __future__ import annotations


from typing import Any
import numpy as np
from numba import njit

from ._integer_columns import is_integer_col as _host_fn
from ._integer_columns_twin_gpu import is_integer_col_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 8_000_000]


@njit(cache=True, nogil=True)
def _all_whole_njit(a):
    """1 when every finite value of ``a`` is a whole number and at least one is finite, else 0: one pass with an early exit, no copy of the finite values."""
    seen = False
    for i in range(a.shape[0]):
        v = a[i]
        if np.isfinite(v):
            if v != np.floor(v):
                return 0
            seen = True
    return 1 if seen else 0


def _host_fast(x) -> bool:
    """``is_integer_col`` on the host: integer dtypes and non-float inputs by the numpy form, a float column by the single early-exit pass."""
    a = np.asarray(x)
    if a.ndim == 1 and a.dtype.kind == "f" and a.dtype.itemsize in (4, 8):
        return bool(_all_whole_njit(np.ascontiguousarray(a)))
    return bool(_host_fn(a))


def _sweep_inputs(dims: dict) -> tuple:
    """A double column of whole numbers (the full-pass case: a fractional value would stop the host at its first rows)."""
    return (np.random.default_rng(0).integers(0, 1000, int(dims["n_samples"])).astype(np.float64),)  # Intentional float64: the sweep data is double, the dtype of the host kernel it times


def _host(x: np.ndarray) -> np.ndarray:
    """The host verdict as a one-element vector."""
    return np.asarray([float(_host_fast(x))])


def _dev(x):
    """The device verdict as a one-element vector (None without a device)."""
    out = _dev_fn(x)
    return None if out is None else np.asarray([float(out)])


_SPEC, _auto = column_entry(__name__, "integer_column_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=2)


def is_integer_col_auto(x: Any) -> bool:
    """``is_integer_col(x)`` on the side the cache picks for the row count; integer dtypes and the fractional head probe stay on the host (they cost nothing)."""
    a = np.asarray(x)
    if not np.issubdtype(a.dtype, np.floating) or a.ndim != 1:
        return _host_fn(a)
    head = a[:2_000]
    head = head[np.isfinite(head)]
    if head.size and not np.all(head == np.floor(head)):
        return False
    return bool(_auto(a)[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "is_integer_col_auto"]
