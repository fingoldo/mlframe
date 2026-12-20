"""Kernel-tuning entry of ``_mrmr_degenerate._float_is_constant_kernel`` (whether a float column holds one value besides NaN): host njit scan against the device twin,
swept in every placement. Both sides return a one-element int array (1 constant, 0 not); the key is the row count."""

from __future__ import annotations

import numpy as np
from numba import njit

from ._ktc_entry import column_entry
from ._mrmr_degenerate import _float_is_constant_kernel as _host_fn
from ._mrmr_degenerate_twin_gpu import float_is_constant_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 10_000_000]


def _host(values) -> np.ndarray:
    """The host answer as a one-element array."""
    return np.asarray([int(_host_fn(np.ascontiguousarray(values)))], dtype=np.int64)


def _dev(values):
    """The device answer as a one-element array (None without a usable device)."""
    r = _dev_fn(values)
    return None if r is None else np.asarray([int(r)], dtype=np.int64)


def _sweep_inputs(dims: dict) -> tuple:
    """A constant column with NaN holes, so the host scan runs the whole column (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    x = np.full(n, 3.5)
    x[rng.integers(0, n, max(1, n // 50))] = np.nan
    return (x,)


_SPEC, _auto = column_entry(__name__, "float_is_constant_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=1)


_PREFIX_ROWS = 256  # rows the host reads before the placement choice: a typical column shows two distinct values within its first few rows


@njit(cache=True, nogil=True)
def _differs_in_prefix(values: np.ndarray, limit: int) -> bool:
    """True iff two different non-NaN values occur among the first ``limit`` entries (the column is then not constant, whatever follows)."""
    first = np.nan
    seen = False
    for i in range(min(limit, values.shape[0])):
        v = values[i]
        if v != v:
            continue
        if not seen:
            first = v
            seen = True
        elif v != first:
            return True
    return False


def float_is_constant_auto(values: np.ndarray) -> bool:
    """Whether the non-NaN entries of the float column are non-empty and equal, on the side the cache picks for the row count.

    The sweep times the worst case (a constant column, read to its end), so the cache picks the device at 100000 rows; but almost every column is settled
    by its first rows, where the host scan stops. Those are answered by the host from a prefix (microseconds), and only a column whose prefix is constant
    goes to the placement the cache picks (a column upload and a read per column before: 4.1 s over the 1000 columns of a 100000 x 1000 fit's audit)."""
    if isinstance(values, np.ndarray) and values.ndim == 1 and values.shape[0] > 0 and _differs_in_prefix(values, _PREFIX_ROWS):
        return False
    return bool(_auto(values)[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "float_is_constant_auto"]
