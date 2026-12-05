"""Kernel-tuning entry of the code range (minimum and maximum) of an integer code column behind the batched-MI input guard: the parallel njit reduction against the device twin, swept in every
placement. The pair travels as a two-element array; the key is the row count."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numba import njit, prange

from ._fe_batched_mi_guards_twin_gpu import code_range_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 10_000_000]
_NBINS = 64


@njit(cache=True, nogil=True, parallel=True)
def _range_njit(codes):
    """``[min, max]`` of a non-empty 1-D code array as int64."""
    lo = codes[0]
    hi = codes[0]
    for i in prange(codes.shape[0]):
        lo = min(lo, codes[i])
        hi = max(hi, codes[i])
    out = np.empty(2, dtype=np.int64)
    out[0] = lo
    out[1] = hi
    return out


def _host(codes):
    """The host ``[min, max]`` of the codes by the parallel njit reduction."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    with parallel_kernel_entry():
        return _range_njit(np.ascontiguousarray(codes).ravel())


def _dev(codes):
    """The device ``[min, max]`` of the codes (None without a device)."""
    res = _dev_fn(codes)
    return None if res is None else np.asarray(res, dtype=np.int64)


def _sweep_inputs(dims: dict) -> tuple:
    """A code column over ``[0, _NBINS)`` (fixed seed)."""
    return (np.random.default_rng(0).integers(0, _NBINS, int(dims["n_samples"])).astype(np.int32),)


_SPEC, _auto = column_entry(__name__, "code_range_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=1)


def code_range_auto(codes: np.ndarray) -> Tuple[int, int]:
    """``(min, max)`` of a non-empty host code array on the side the cache picks for its size."""
    lo_hi = _auto(np.ravel(codes))
    return int(lo_hi[0]), int(lo_hi[1])


__all__ = ["_SPEC", "_SWEEP_ROWS", "code_range_auto"]
