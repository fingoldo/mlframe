"""Kernel-tuning entry of ``_quantile_bin_njit`` called from Python (equi-frequency bin codes of one double-precision column): the host form against ``quantile_bin_dev`` (cut values from
the device sort, bins assigned on the host), swept in every placement. The key is the row count; the sweep column is a standard normal with 10 bins."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._quantile_crossing_cuts_twin_gpu import quantile_bin_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_BINS = 10


def _host(x, n_bins):
    """The host codes."""
    from ._numba_utils import _quantile_bin_njit

    return _quantile_bin_njit(np.ascontiguousarray(x, dtype=np.float64), int(n_bins))  # Intentional float64: the binned column is compared at double precision


def _dev(x, n_bins):
    """The device-cut codes (None where the host form must run)."""
    return _dev_fn(x, int(n_bins))


def _sweep_inputs(dims: dict) -> tuple:
    """A standard normal column (no ties, so the device path applies) and 10 bins (fixed seed)."""
    n = int(dims["n_samples"])
    return np.random.default_rng(0).standard_normal(n), _BINS


_SPEC, _auto = column_entry(__name__, "quantile_bin_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0)


def quantile_bin_auto(x: np.ndarray, n_bins: int) -> np.ndarray:
    """The equi-frequency bin codes of ``x`` on the side the cache picks for its row count; the host form where the device declines."""
    return np.asarray(_auto(np.asarray(x), int(n_bins)))
