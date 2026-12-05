"""Kernel-tuning entry of the occupied-cell count of the conditioning joint (distinct ``(base class, variables...)`` tuples among the rows): the njit bit-map count against the device bit map,
swept in every placement. The key is the row count."""

from __future__ import annotations

import numpy as np

from ._numba_utils_fe_kernels import _occupied_cells_over
from ._confirm_predictor_engineered_twin_gpu import occupied_cells_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_BASE_CLASSES = 40
_NBINS = 16
_FACTORS = 8
_VARS = 3


def _host(base_classes, factors_data, vars_indices, factors_nbins, span):
    """The host occupied-cell count (``-1`` when a code falls outside its bins)."""
    return _occupied_cells_over(base_classes, factors_data, np.asarray(vars_indices, dtype=np.int64), np.asarray(factors_nbins, dtype=np.int64), int(span))


def _dev(base_classes, factors_data, vars_indices, factors_nbins, span):
    """The device occupied-cell count (raises when the cell span exceeds the device bit map)."""
    return _dev_fn(base_classes, factors_data, vars_indices, factors_nbins, int(span))


def _sweep_inputs(dims: dict) -> tuple:
    """Base classes, ``_FACTORS`` integer code columns, the first ``_VARS`` folded in, and their cell span (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    base = rng.integers(0, _BASE_CLASSES, n).astype(np.int32)
    codes = rng.integers(0, _NBINS, (n, _FACTORS)).astype(np.int32)
    return base, codes, np.arange(_VARS, dtype=np.int64), np.full(_FACTORS, _NBINS, dtype=np.int64), _BASE_CLASSES * _NBINS**_VARS


_SPEC, _auto = column_entry(__name__, "occupied_cells_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=1)


def occupied_cells_auto(base_classes: np.ndarray, factors_data: np.ndarray, vars_indices: np.ndarray, factors_nbins: np.ndarray, span: int) -> int:
    """Distinct ``(base class, variables...)`` tuples among the rows on the side the cache picks for the row count, ``-1`` when a code falls outside its bins."""
    return int(_auto(base_classes, factors_data, vars_indices, factors_nbins, int(span)))


__all__ = ["_SPEC", "_SWEEP_ROWS", "occupied_cells_auto"]
