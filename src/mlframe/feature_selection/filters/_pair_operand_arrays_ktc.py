"""Kernel-tuning entry of ``pair_operand_arrays`` (the operand index arrays of every ``i < j`` pair of a variable list): a parallel njit fill against the device twin, swept in every
placement. The key is the variable count; the two index arrays travel as one ``(2, C(k, 2))`` array."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ._ktc_entry import column_entry
from ._pair_operand_arrays_twin_gpu import pair_operand_arrays_gpu as _dev_fn

_SWEEP_ROWS = [500, 2_000, 4_000]


@njit(cache=True, nogil=True, parallel=True)
def _pairs_njit(kv):
    """``(2, C(k, 2))`` operands of every ``i < j`` pair of ``kv`` in ``itertools.combinations`` order, parallel over the first operand."""
    k = kv.shape[0]
    out = np.empty((2, k * (k - 1) // 2), dtype=np.int64)
    starts = np.empty(max(k, 1), dtype=np.int64)
    pos = 0
    for i in range(k):
        starts[i] = pos
        pos += k - 1 - i
    for i in prange(k - 1):
        s = starts[i]
        a = kv[i]
        for j in range(i + 1, k):
            out[0, s + j - i - 1] = a
            out[1, s + j - i - 1] = kv[j]
    return out


def _host(k_vars) -> np.ndarray:
    """The host ``(2, C(k, 2))`` operand arrays by the parallel njit fill."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    with parallel_kernel_entry():
        return _pairs_njit(np.ascontiguousarray(k_vars, dtype=np.int64).ravel())  # type: ignore[no-any-return]


def _dev(k_vars):
    """The device ``(2, C(k, 2))`` operand arrays (None without a device)."""
    res = _dev_fn(k_vars)
    return None if res is None else np.stack(res)


def _sweep_inputs(dims: dict) -> tuple:
    """``n_samples`` distinct variable indices in random order (fixed seed)."""
    k = int(dims["n_samples"])
    return (np.random.default_rng(0).choice(10 * k, size=k, replace=False).astype(np.int64),)


_SPEC, _auto = column_entry(__name__, "pair_operand_arrays_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=1)


def pair_operand_arrays_auto(k_vars: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """``(pair_a, pair_b)`` for every ``i < j`` over ``k_vars`` on the side the cache picks for the variable count."""
    out = _auto(np.asarray(k_vars, dtype=np.int64))
    return out[0], out[1]


__all__ = ["_SPEC", "_SWEEP_ROWS", "pair_operand_arrays_auto"]
