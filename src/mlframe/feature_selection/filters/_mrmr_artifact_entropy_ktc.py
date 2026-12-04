"""Kernel-tuning entry of ``column_histograms`` (bin counts of selected columns of the binned matrix): host njit pass against the device twin, swept in every placement.
The key is the row count."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ._ktc_entry import column_entry
from ._mrmr_artifact_entropy import column_histograms as _host_fn
from ._mrmr_artifact_entropy_twin_gpu import column_histograms_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 4_000_000]
_WIDTH = 32


def _sweep_inputs(dims: dict) -> tuple:
    """A (n, 24) int8 binned matrix with codes in ``[0, 32)`` and sixteen column indices (fixed seed)."""
    rng = np.random.default_rng(0)
    return rng.integers(0, _WIDTH, (int(dims["n_samples"]), 24)).astype(np.int8), np.arange(16, dtype=np.int64)


def _host(data, cols, width=_WIDTH):
    """The host counts."""
    return _host_fn(np.asarray(data), np.asarray(cols), width)


def _dev(data, cols, width=_WIDTH):
    """The device counts (None without a device)."""
    return _dev_fn(data, cols, width)


_SPEC, _auto = column_entry(__name__, "column_histograms_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0)


def column_histograms_auto(data: np.ndarray, col_indices: "Sequence[int] | np.ndarray", width: int) -> np.ndarray:
    """``column_histograms`` on the side the cache picks for the row count; an empty column list or a non-matrix stays on the host."""
    d = np.asarray(data)
    cols = np.asarray(col_indices, dtype=np.int64)
    if d.ndim != 2 or cols.size == 0 or not d.shape[0]:
        return _host_fn(data, col_indices, width)
    return _auto(d, cols, int(width))  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "column_histograms_auto"]
