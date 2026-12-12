"""Kernel-tuning entry of ``apply_bin_edges`` (the bin code of every value against pre-fit edges, NaN to the sentinel ``n_codes``): the parallel binary search
``apply_bin_edges_host`` against the device twin ``apply_bin_edges_dev``, swept in every placement. The key is the row count; the sweep uses 10 bins and 1% NaN.
"""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from .supervised_binning_twin_gpu import apply_bin_edges_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [1_000, 50_000, 1_000_000]
_BINS = 10


def _host(x, edges):
    """The host codes."""
    from .supervised_binning import apply_bin_edges_host

    return apply_bin_edges_host(x, edges)


def _dev(x, edges):
    """The device codes (None without a usable device)."""
    return _dev_fn(x, edges)


def _sweep_inputs(dims: dict) -> tuple:
    """A normal column with 1% NaN and 10 bins over its quantile edges (fixed seed)."""
    n = int(dims["n_samples"])
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n)
    x[::100] = np.nan
    inner = np.quantile(x[np.isfinite(x)], np.linspace(0, 1, _BINS + 1)[1:-1])
    return x, np.concatenate([[-np.inf], inner, [np.inf]])


_SPEC, _auto = column_entry(__name__, "apply_bin_edges_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0)


def apply_bin_edges_auto(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """The bin codes on the side the cache picks for the row count of ``x``."""
    return np.asarray(_auto(np.asarray(x), edges))
