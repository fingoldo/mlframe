"""Kernel-tuning entry of ``_cat_target_encoding_and_weighted._cell_sum_cnt_njit`` (per-cell sum of the target and row count): host numba against the device twin, swept in every
placement. Both sides return a ``(2, n_cells)`` array of sums and counts; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._cat_target_encoding_and_weighted import _cell_sum_cnt_njit as _host_fn
from ._cat_target_encoding_and_weighted_twin_gpu import cell_sum_cnt_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_CELLS = 64


def _host(classes, y, n_uniq) -> np.ndarray:
    """The host per-cell sums and counts stacked into one array."""
    cls = np.ascontiguousarray(classes, dtype=np.int64)
    yy = np.ascontiguousarray(y, dtype=np.float64)  # Intentional float64: the target statistic is compared at double precision
    return np.stack(_host_fn(cls, yy, int(n_uniq)))


def _dev(classes, y, n_uniq):
    """The device per-cell sums and counts stacked into one array (None without a usable device)."""
    r = _dev_fn(classes, y, int(n_uniq))
    return None if r is None else np.stack(r)


def _sweep_inputs(dims: dict) -> tuple:
    """Cell codes with uneven occupancy, a numeric target, and the cell count (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    classes = (rng.random(n) ** 2 * _SWEEP_CELLS).astype(np.int64)
    return classes, rng.standard_normal(n), _SWEEP_CELLS


_SPEC, _auto = column_entry(__name__, "cell_sum_cnt_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-9, salt=1)


def cell_sum_cnt_auto(classes: np.ndarray, y: np.ndarray, n_uniq: int) -> "tuple[np.ndarray, np.ndarray]":
    """Per-cell ``(sum of y, row count)`` on the side the cache picks for the row count."""
    r = _auto(classes, y, int(n_uniq))
    return r[0], r[1]


__all__ = ["_SPEC", "_SWEEP_ROWS", "cell_sum_cnt_auto"]
