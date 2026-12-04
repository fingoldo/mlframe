"""Kernel-tuning entry of ``gather_columns_cm`` (selected columns of a row-major code matrix as a column-major padded block): host njit gather against the device twin, swept in
every placement. The key is the row count."""

from __future__ import annotations

import numpy as np

from ._column_gather import gather_columns_cm as _host_fn
from ._column_gather_twin_gpu import gather_columns_cm_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 4_000_000]


def _sweep_inputs(dims: dict) -> tuple:
    """A (n, 24) uint8 code matrix and sixteen column indices (fixed seed)."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 32, (int(dims["n_samples"]), 24)).astype(np.uint8), np.arange(0, 24, 3, dtype=np.int64).repeat(2)[:16]


def _host(data, cols, pad_to=4):
    """The host gather."""
    return _host_fn(np.asarray(data), np.asarray(cols), pad_to=pad_to, dtype=np.uint8)


def _dev(data, cols, pad_to=4):
    """The device gather (None without a device)."""
    return _dev_fn(data, cols, pad_to=pad_to, dtype=np.uint8)


_SPEC, _auto = column_entry(__name__, "column_gather_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0)


def gather_columns_cm_auto(data: np.ndarray, cols: np.ndarray, *, pad_to: int = 1, dtype: "np.dtype | type" = np.uint8) -> np.ndarray:
    """``gather_columns_cm`` on the side the cache picks for the row count (the swept form is uint8; other element types keep the host gather)."""
    d = np.asarray(data)
    if np.dtype(dtype) != np.uint8 or d.ndim != 2 or d.dtype != np.uint8 or not d.shape[0]:
        return _host_fn(data, cols, pad_to=pad_to, dtype=dtype)
    return _auto(d, np.asarray(cols, dtype=np.int64), int(pad_to))  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "gather_columns_cm_auto"]
