"""Kernel-tuning entries of the inner bin edges of one column (key: the row count): ``_edges_from_quantiles`` and ``_edges_from_uniform`` against the device twins
``quantile_edges_dev`` / ``uniform_edges_dev``, swept in every placement. The quantile entry covers the path without distinct-value facts; with facts the host answers.
"""

from __future__ import annotations

import numpy as np

from ._adaptive_nbins_twin_gpu import quantile_edges_dev as _q_dev_fn
from ._adaptive_nbins_twin_gpu import uniform_edges_dev as _u_dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 4_000_000]
_SWEEP_BINS = 32


def _q_host(x, n_bins=_SWEEP_BINS):
    """The host inner quantile edges of the finite part of ``x``."""
    from ._adaptive_nbins import _edges_from_quantiles

    return _edges_from_quantiles(x, int(n_bins))


def _u_host(x, n_bins=_SWEEP_BINS):
    """The host inner equal-width edges of the finite part of ``x``."""
    from ._adaptive_nbins import _edges_from_uniform

    return _edges_from_uniform(x, int(n_bins))


def _finite_part(x):
    """The finite values of ``x`` (host or device array) on its own side, flattened."""
    import cupy as cp

    xd = cp.asarray(x).ravel()
    return xd[cp.isfinite(xd)]


def _q_dev(x, n_bins=_SWEEP_BINS):
    """The device inner quantile edges with the host's end-point de-duplication (None when the device cannot take them)."""
    nb = int(n_bins)
    if nb < 2:
        return np.empty(0, dtype=np.float64)  # Intentional float64: empty edge vector keeps the edge contract
    xf = _finite_part(x)
    if xf.size == 0:
        return np.empty(0, dtype=np.float64)  # Intentional float64: empty edge vector keeps the edge contract
    inner = _q_dev_fn(xf, nb)
    if inner is None:
        return None
    full = np.unique(np.concatenate([[float(xf.min())], inner, [float(xf.max())]]))
    if full.size <= 2:
        return np.empty(0, dtype=np.float64)  # Intentional float64: empty edge vector keeps the edge contract
    return full[1:-1]


def _u_dev(x, n_bins=_SWEEP_BINS):
    """The device inner equal-width edges of the finite part of ``x`` (None when the device cannot take them)."""
    xf = _finite_part(x)
    if xf.size == 0:
        return np.empty(0, dtype=np.float64)  # Intentional float64: empty edge vector keeps the edge contract
    return _u_dev_fn(xf, int(n_bins))


def _sweep_inputs(dims: dict) -> tuple:
    """A continuous column of the row count and the bin count (fixed seed)."""
    rng = np.random.default_rng(0)
    return rng.standard_normal(int(dims["n_samples"])), _SWEEP_BINS


_Q_SPEC, _q_auto = column_entry(__name__, "adaptive_quantile_edges_backend", _q_host, _q_dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)
_U_SPEC, _u_auto = column_entry(__name__, "adaptive_uniform_edges_backend", _u_host, _u_dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def edges_from_quantiles_auto(x: np.ndarray, n_bins: int, facts: "tuple[np.ndarray, np.ndarray] | None" = None) -> np.ndarray:
    """``_edges_from_quantiles`` on the side the cache picks for the row count; with ``facts`` the host answers."""
    if facts is not None or int(n_bins) < 2:
        from ._adaptive_nbins import _edges_from_quantiles

        return _edges_from_quantiles(x, int(n_bins), facts)
    return np.asarray(_q_auto(x, int(n_bins)), dtype=np.float64)  # Intentional float64: bin-edge output contract


def edges_from_uniform_auto(x: np.ndarray, n_bins: int) -> np.ndarray:
    """``_edges_from_uniform`` on the side the cache picks for the row count."""
    if int(n_bins) < 2:
        return _u_host(x, int(n_bins))  # type: ignore[no-any-return]
    return np.asarray(_u_auto(x, int(n_bins)), dtype=np.float64)  # Intentional float64: bin-edge output contract


__all__ = ["_Q_SPEC", "_U_SPEC", "_SWEEP_ROWS", "edges_from_quantiles_auto", "edges_from_uniform_auto"]
