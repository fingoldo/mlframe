"""Kernel-tuning entry of ``_oof_cell2d_fe._cells`` (2-D cell index of every row from two edge sets): njit host against the device twin, swept in every placement. Both sides
return the ``(n,)`` int64 cell vector; the cell count is the product of the edge counts and is formed by the dispatcher. The key is the row count."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._oof_cell2d_fe import _cells as _host_fn
from ._oof_cell2d_fe_twin_gpu import cells_gpu as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 10_000_000]
_SWEEP_EDGES = 9


def _host(a, b, ea, eb) -> np.ndarray:
    """The host cell vector."""
    return np.asarray(_host_fn(np.asarray(a), np.asarray(b), np.asarray(ea), np.asarray(eb))[0])


def _dev(a, b, ea, eb):
    """The device cell vector (None without a CUDA device)."""
    r = _dev_fn(a, b, ea, eb)
    return None if r is None else r[0]


def _sweep_inputs(dims: dict) -> tuple:
    """Two columns with a few non-finite values and their quantile edges (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    a = rng.standard_normal(n).astype(np.float32)
    b = rng.standard_normal(n).astype(np.float32)
    a[::101] = np.nan
    b[::211] = np.inf
    q = np.linspace(0.0, 1.0, _SWEEP_EDGES + 2)[1:-1]
    return a, b, np.quantile(a[np.isfinite(a)], q), np.quantile(b[np.isfinite(b)], q)


_SPEC, _auto = column_entry(__name__, "cells2d_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=1)


def cells_auto(a: np.ndarray, b: np.ndarray, ea: np.ndarray, eb: np.ndarray) -> "tuple[np.ndarray, np.int64]":
    """``(cell, n_cells)`` of the rows on the side the cache picks for the row count."""
    return _auto(a, b, ea, eb), np.int64((len(ea) + 1) * (len(eb) + 1))


__all__ = ["_SPEC", "_SWEEP_ROWS", "cells_auto"]
