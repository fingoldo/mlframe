"""Kernel-tuning entry of ``_bayesian_blocks_bin_edges`` (Scargle Bayesian Blocks bin edges of a column, an O(n^2) dynamic program): host njit program against the device twin, swept in
every placement. The key is the row count."""

from __future__ import annotations

import numpy as np

from .._discretization_edges_twin_gpu import bayesian_blocks_bin_edges_dev as _dev_fn
from .._ktc_entry import column_entry
from ._discretization_edges import _bayesian_blocks_bin_edges_host as _host_fn
from ._discretization_edges import _knuth_best_M as _knuth_host
from .._discretization_edges_twin_gpu import knuth_best_M_dev as _knuth_dev_fn

# the dynamic programme is quadratic (10k rows take 1.3 s on the host and on the device): the sweep stops at 10k rows
_SWEEP_ROWS = [1_000, 4_000, 10_000]


def _sweep_inputs(dims: dict) -> tuple:
    """A two-component normal mixture column (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    return (np.where(rng.random(n) < 0.5, rng.standard_normal(n), 4.0 + 0.5 * rng.standard_normal(n)),)


_SPEC, _auto = column_entry(__name__, "bayesian_blocks_edges_backend", _host_fn, _dev_fn, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12)


def bayesian_blocks_bin_edges_auto(a: np.ndarray, p0: float = 0.05, edge_placement: str = "start", subsample_threshold: int = 0, m_max_cap: int = 500) -> np.ndarray:
    """``_bayesian_blocks_bin_edges`` on the side the cache picks for the row count (swept at the default knobs; other knobs keep the host)."""
    arr = np.asarray(a)
    if arr.ndim != 1 or arr.size < 2 or (p0, edge_placement, subsample_threshold, m_max_cap) != (0.05, "start", 0, 500):
        return _host_fn(a, p0, edge_placement, subsample_threshold, m_max_cap)
    return np.asarray(_auto(arr), dtype=np.float64)  # Intentional float64: the sweep compares host and device at double precision, so the result vector is double


# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_KNUTH_ROWS = [10_000, 100_000, 1_000_000]


def _knuth_inputs(dims: dict) -> tuple:
    """A sorted normal column with its range and the bin-count ceiling of the 64 cap (fixed seed)."""
    a = np.sort(np.random.default_rng(0).standard_normal(int(dims["n_samples"])))
    return a, float(a[0]), float(a[-1]), 64


def _knuth_host_arr(a, a_min, a_max, m_max):
    """The host best bin count as a one-element array."""
    return np.asarray([_knuth_host(np.asarray(a), float(a_min), float(a_max), int(m_max))])


def _knuth_dev_arr(a, a_min, a_max, m_max):
    """The device best bin count as a one-element array (None without a device)."""
    r = _knuth_dev_fn(a, float(a_min), float(a_max), int(m_max))
    return None if r is None else np.asarray([r])


_KNUTH_SPEC, _knuth_auto = column_entry(__name__, "knuth_best_M_backend", _knuth_host_arr, _knuth_dev_arr, _knuth_inputs, _KNUTH_ROWS, rtol=0.0, atol=0.0)


def knuth_best_M_auto(a_sorted: np.ndarray, a_min: float, a_max: float, M_max: int) -> int:
    """``_knuth_best_M`` on the side the cache picks for the row count."""
    return int(_knuth_auto(a_sorted, a_min, a_max, M_max)[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "bayesian_blocks_bin_edges_auto", "knuth_best_M_auto"]
