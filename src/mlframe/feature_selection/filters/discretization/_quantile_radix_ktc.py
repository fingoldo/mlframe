"""Kernel-tuning entry of the per-column quantile edges of a NaN-free 2-D block (``_finite_quantile_edges_host``: the radix or sort kernels): host njit kernels against the device
bitonic twin, swept in every placement. The key is the row count."""

from __future__ import annotations

import numpy as np

from .._ktc_entry import column_entry
from . import _finite_quantile_edges_host as _host_fn
from ._quantile_radix_twin_gpu import quantile_edges_2d_radix_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_COLUMNS = 16
_SWEEP_BINS = 10


def _host(arr2d: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """The host edges ``(len(quantiles), n_cols)`` of the block."""
    return _host_fn(arr2d, np.ascontiguousarray(quantiles, dtype=np.float64))  # Intentional float64: the quantile grid is the double percentile grid of the host


def _dev(arr2d, quantiles):
    """The device edges of the block (a device block stays on the device; None without CUDA)."""
    return _dev_fn(arr2d, quantiles, "double")


def _sweep_inputs(dims: dict) -> tuple:
    """A float32 block of mixed-scale columns with ties, and the decile grid (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    block = (rng.standard_normal((n, _SWEEP_COLUMNS)) * np.linspace(0.5, 20.0, _SWEEP_COLUMNS)).astype(np.float32)
    block[:, 0] = np.round(block[:, 0])
    return block, np.linspace(0.0, 100.0, _SWEEP_BINS + 1)  # Intentional float64: the quantile grid is the double percentile grid of the host


_SPEC, _auto = column_entry(__name__, "quantile_edges_2d_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def quantile_edges_auto(arr2d: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """``(len(quantiles), n_cols)`` quantile edges of a NaN-free block on the side the cache picks for the row count; an empty block takes the host."""
    arr = np.asarray(arr2d)
    if arr.ndim != 2 or arr.size == 0:
        return _host_fn(arr2d, quantiles)
    return np.asarray(_auto(arr, quantiles))


__all__ = ["_SPEC", "_SWEEP_ROWS", "quantile_edges_auto"]
