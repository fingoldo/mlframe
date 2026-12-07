"""Kernel-tuning entry of ``_streaming_ridge_probe._train_moments`` (mean and population spread of the first ``sp`` rows of every column): the chunked host merge against the
device twin, swept in every placement. The first operand is the first column, which carries the row count as the key; the columns follow as a sequence. Both sides return a
``(2, p)`` array ``[mean, scale]``."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ._ktc_entry import column_entry
from ._streaming_ridge_probe import _train_moments as _host_fn
from ._streaming_ridge_probe_twin_gpu import train_moments_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 4_000_000]
_SWEEP_COLUMNS = 16
_REAL = {4: "float", 8: "double"}
_NP_TYPE = {4: np.float32, 8: np.float64}  # Intentional float64: the device sweep compares the double-precision path


def _host(_key, columns, sp, rows, itemsize) -> np.ndarray:
    """The host ``[mean, scale]`` pair as a ``(2, p)`` array."""
    mean, scale = _host_fn(columns, int(sp), int(rows), np.dtype(_NP_TYPE[int(itemsize)]))
    return np.stack([mean, scale])


def _dev(_key, columns, sp, rows, itemsize):
    """The device ``[mean, scale]`` pair as a ``(2, p)`` array (a device array stays on the device)."""
    import cupy as cp

    mean, scale = _dev_fn(columns, int(sp), _REAL[int(itemsize)])
    return cp.stack([mean, scale])


def _sweep_inputs(dims: dict) -> tuple:
    """Columns of different offset and spread, with a constant one and a non-finite entry (fixed seed): ``(first column, columns, sp, chunk rows, itemsize)``."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    cols = rng.standard_normal((_SWEEP_COLUMNS, n)) * np.linspace(0.5, 20.0, _SWEEP_COLUMNS)[:, None] + np.linspace(-5.0, 5.0, _SWEEP_COLUMNS)[:, None]
    cols[0, :] = 3.0
    cols[1, rng.integers(0, n, 3)] = np.nan
    return cols[0], cols, n, n, 8


_SPEC, _auto = column_entry(__name__, "train_moments_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-8, atol=1e-10, salt=1)


def train_moments_auto(columns: Sequence[np.ndarray], sp: int, rows: int, dtype: "np.dtype") -> "tuple[np.ndarray, np.ndarray]":
    """``(mean, scale)`` of the first ``sp`` rows of every column on the side the cache picks for the column length; other dtypes take the host merge."""
    itemsize = int(np.dtype(dtype).itemsize)
    if len(columns) == 0 or np.dtype(dtype).kind != "f" or itemsize not in _REAL:
        return _host_fn(columns, sp, rows, dtype)
    r = _auto(columns[0], columns, sp, rows, itemsize)
    return r[0], r[1]


__all__ = ["_SPEC", "_SWEEP_ROWS", "train_moments_auto"]
