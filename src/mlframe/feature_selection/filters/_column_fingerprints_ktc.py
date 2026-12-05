"""Kernel-tuning entry of ``column_fingerprints`` (two 64-bit FNV-1a style lanes per column of an integer bit-pattern matrix): host parallel njit against the device twin, swept in every placement.
The key is the row count of the ``(n, k)`` matrix."""

from __future__ import annotations

import numpy as np

from ._column_fingerprints_twin_gpu import column_fingerprints_dev as _dev_fn
from ._ktc_entry import column_entry
from ._numba_utils_root_decision import column_fingerprints as _host_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 50_000, 200_000]
_SWEEP_COLS = 512


def _sweep_inputs(dims: dict) -> tuple:
    """The float32 bit patterns of ``_SWEEP_COLS`` normal columns (fixed seed)."""
    rng = np.random.default_rng(0)
    return (rng.standard_normal((int(dims["n_samples"]), _SWEEP_COLS), dtype=np.float32).view(np.uint32),)


_SPEC, _auto = column_entry(__name__, "column_fingerprints_backend", _host_fn, _dev_fn, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=2)


def column_fingerprints_auto(bits: np.ndarray) -> np.ndarray:
    """``(k, 2)`` uint64 fingerprints of the columns of ``bits`` on the side the cache picks for the row count."""
    return np.asarray(_auto(np.ascontiguousarray(bits)))


__all__ = ["_SPEC", "_SWEEP_ROWS", "column_fingerprints_auto"]
