"""Kernel-tuning entry of ``_analytic_mi_null._occupied_bins_per_col`` (distinct non-negative bin codes per column): host numba against the device twin, swept in every placement.
Both sides return an int64 array of length K; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._analytic_mi_null import _occupied_bins_per_col as _host_fn
from ._analytic_mi_null_twin_gpu import occupied_bins_per_col_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_COLS = 64


def _host(disc_2d, nt) -> np.ndarray:
    """The host occupied-bin counts per column."""
    return _host_fn(np.ascontiguousarray(disc_2d), int(nt))  # type: ignore[no-any-return]


def _dev(disc_2d, nt):
    """The device occupied-bin counts per column (None without a usable device)."""
    return _dev_fn(disc_2d, int(nt))


def _sweep_inputs(dims: dict) -> tuple:
    """A code matrix with 21 bin codes per column and a few sentinel negatives (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    codes = rng.integers(0, 21, (n, _SWEEP_COLS)).astype(np.int64)
    codes[:: max(n // 50, 1), 0] = -1
    return codes, 4


_SPEC, _auto = column_entry(__name__, "occupied_bins_per_col_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=1)


def occupied_bins_per_col_auto(disc_2d: np.ndarray, nt: int) -> np.ndarray:
    """Occupied bin counts per column of ``disc_2d`` on the side the cache picks for the row count."""
    return _auto(disc_2d, int(nt))  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "occupied_bins_per_col_auto"]
