"""Kernel-tuning entry of ``_batch_pair_mi_cuda_shared_fused.column_code_bounds`` (per-column minimum and maximum of an integer code matrix): njit host against the device twin, swept in
every placement. Both sides return a ``(2, K)`` int64 array ``[lo, hi]``; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._batch_pair_mi_cuda_shared_fused import column_code_bounds as _host_fn
from ._batch_pair_mi_cuda_shared_fused_twin_gpu import col_min_max_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 4_000_000]
_SWEEP_COLS = 32


def _host(codes) -> np.ndarray:
    """The host bounds as a ``(2, K)`` array."""
    lo, hi = _host_fn(np.asarray(codes))
    return np.stack([lo, hi])


def _dev(codes):
    """The device bounds as a ``(2, K)`` array (None without a CUDA device)."""
    r = _dev_fn(codes)
    return None if r is None else np.stack([np.asarray(r[0]), np.asarray(r[1])])


def _sweep_inputs(dims: dict) -> tuple:
    """An ``(n, 32)`` int16 code matrix with codes in ``[0, 40)`` (fixed seed)."""
    return (np.random.default_rng(0).integers(0, 40, (int(dims["n_samples"]), _SWEEP_COLS)).astype(np.int16),)


_SPEC, _auto = column_entry(__name__, "column_code_bounds_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=1)


def column_code_bounds_auto(factors_data: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """``(lo, hi)`` per-column bounds of a non-empty 2-D code matrix on the side the cache picks for the row count."""
    r = _auto(factors_data)
    return r[0], r[1]


__all__ = ["_SPEC", "_SWEEP_ROWS", "column_code_bounds_auto"]
