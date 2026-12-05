"""Kernel-tuning entry of ``fold_cell_sum_cnt`` (per-cell sum and count of the target outside one fold): host njit kernel against the device twin, swept in every placement.
``fold_cell_sum_cnt_auto`` has the host signature and returns host arrays."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ._fold_cell_stats import fold_cell_sum_cnt as _host_fn
from ._fold_cell_stats_twin_gpu import fold_cell_sum_cnt_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 8_000_000]
_N_CELLS = 64


def _sweep_inputs(dims: dict) -> tuple:
    """Dense codes in ``[0, 64)``, a normal target, five folds (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    return rng.integers(0, _N_CELLS, n).astype(np.int64), rng.standard_normal(n), rng.integers(0, 5, n).astype(np.int64)


def _pack(sums, cnts) -> np.ndarray:
    """Sums and counts as one (2, n_cells) double array (counts are exact far below 2^53)."""
    return np.stack([np.asarray(sums, dtype=np.float64), np.asarray(cnts, dtype=np.float64)])  # Intentional float64: the sweep compares host and device at double precision, so the result vector is double


def _host(codes, y, fold_ids, skip_fold=1, n_cells=_N_CELLS, valid=None) -> np.ndarray:
    """The host sums and counts, packed."""
    return _pack(*_host_fn(codes, y, fold_ids, skip_fold, n_cells, valid, trusted_codes=True))


def _dev(codes, y, fold_ids, skip_fold=1, n_cells=_N_CELLS, valid=None):
    """The device sums and counts, packed (None without a device)."""
    out = _dev_fn(codes, y, fold_ids, skip_fold, n_cells, valid)
    if out is None:
        return None
    s, c = out
    return _pack(s.get() if hasattr(s, "get") else s, c.get() if hasattr(c, "get") else c)


_SPEC, _auto = column_entry(__name__, "fold_cell_stats_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-9)


def fold_cell_sum_cnt_auto(
    codes: np.ndarray, y: np.ndarray, fold_ids: np.ndarray, skip_fold: int, n_cells: int, valid: Optional[np.ndarray] = None, *, trusted_codes: bool = False
) -> "tuple[np.ndarray, np.ndarray]":
    """``fold_cell_sum_cnt`` on the side the cache picks for the row count; the validation and the host path are the host function's."""
    codes_a = np.asarray(codes)
    if codes_a.ndim != 1 or codes_a.shape[0] == 0 or (not trusted_codes and (int(codes_a.min()) < 0 or int(codes_a.max()) >= int(n_cells))):  # the host raises on bad codes
        return _host_fn(codes, y, fold_ids, skip_fold, n_cells, valid, trusted_codes=trusted_codes)
    packed = _auto(np.ascontiguousarray(codes_a, dtype=np.int64), y, fold_ids, skip_fold, n_cells, valid)
    return packed[0], packed[1]  # counts are double as the host returns them


__all__ = ["_SPEC", "_SWEEP_ROWS", "fold_cell_sum_cnt_auto"]
