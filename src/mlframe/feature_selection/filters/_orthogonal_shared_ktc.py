"""Kernel-tuning entry of ``mean_fill_nonfinite`` (the non-finite entries of a column replaced by the mean of its finite entries): a parallel njit pass against the device twin, swept
in every placement. The key is the element count; the entry returns a filled copy, the dispatcher writes it back into the caller's array."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ._ktc_entry import column_entry
from ._orthogonal_shared_twin_gpu import mean_fill_nonfinite_gpu as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]


@njit(cache=True, nogil=True, parallel=True)
def _fill_njit(x):
    """Replace the non-finite entries of the flat array ``x`` by the mean of its finite entries (0 when there are none), in place."""
    n = x.shape[0]
    total = 0.0
    cnt = 0
    for i in prange(n):
        v = x[i]
        if np.isfinite(v):
            total += v
            cnt += 1
    if cnt == n:
        return
    fill = total / cnt if cnt > 0 else 0.0
    for i in prange(n):
        if not np.isfinite(x[i]):
            x[i] = fill


def _host(x) -> np.ndarray:
    """A filled copy of ``x`` in its dtype (single and double kept, other float types filled in double and cast back by the caller)."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    x = np.asarray(x)
    work = x.dtype if x.dtype.itemsize in (4, 8) else np.dtype(np.float64)  # Intentional float64: types other than single and double are filled in double
    flat = np.array(x, dtype=work, order="C").reshape(-1)
    with parallel_kernel_entry():
        _fill_njit(flat)
    return np.asarray(flat.reshape(x.shape))


def _dev(x):
    """The device filled copy of ``x`` in its dtype (None without a device, or for a type the kernel does not take)."""
    if x.dtype.kind != "f" or x.dtype.itemsize not in (4, 8):
        return None
    return _dev_fn(x, x.dtype)


def _sweep_inputs(dims: dict) -> tuple:
    """A column of ``n_samples`` values with about 2% NaN and 1% infinities (fixed seed)."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(int(dims["n_samples"])) + 3.0
    x[rng.random(x.shape[0]) < 0.02] = np.nan
    x[rng.random(x.shape[0]) < 0.01] = np.inf
    return (x,)


_SPEC, _auto = column_entry(__name__, "orthogonal_mean_fill_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-7, atol=1e-9, salt=1)


@njit(cache=True, nogil=True)
def _all_finite(flat) -> bool:
    """True iff every entry of the flat array is finite (stops at the first that is not)."""
    for i in range(flat.shape[0]):
        if not np.isfinite(flat[i]):
            return False
    return True


def mean_fill_nonfinite_auto(x: np.ndarray) -> None:
    """Replace the non-finite entries of ``x`` by the mean of its finite entries (0 when there are none), in place, on the side the cache picks for the size.

    A column with nothing to fill (the usual one) returns after one host scan without the interpreter lock: the dispatched kernel copies the column (and on the
    device uploads it and reads it back) to return it unchanged, 1.1 ms a call over the 786 calls of a 100000 x 1000 fit."""
    if x.dtype.kind != "f" or x.size == 0:
        return
    if x.dtype.itemsize in (4, 8) and (x.flags.c_contiguous or x.flags.f_contiguous) and _all_finite(x.ravel(order="K")):
        return
    np.copyto(x, _auto(x), casting="same_kind")


__all__ = ["_SPEC", "_SWEEP_ROWS", "mean_fill_nonfinite_auto"]
