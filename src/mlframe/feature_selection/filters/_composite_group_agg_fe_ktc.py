"""Kernel-tuning entry of the per-row composite-group residuals (z-score within the group and ratio to the group denominator): the parallel njit pass against the device twin, swept in every
placement. The two residual columns travel as one ``(n, 2)`` array, so the key is the row count."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ._composite_group_agg_fe_twin_gpu import composite_residuals_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_GROUPS = 64


@njit(cache=True, nogil=True, parallel=True, error_model="numpy")
def _residuals_njit(x, inverse, mean_u, std_u, denom_u):
    """``(n, 2)`` ``[z, ratio]``: ``z = (x - mean[g]) / std[g]`` with a non-finite result set to 0, ``ratio = x / denom[g]`` with a non-finite result set to 1."""
    n = x.shape[0]
    out = np.empty((n, 2))
    for i in prange(n):
        g = inverse[i]
        z = (x[i] - mean_u[g]) / std_u[g]
        out[i, 0] = z if np.isfinite(z) else 0.0
        q = x[i] / denom_u[g]
        out[i, 1] = q if np.isfinite(q) else 1.0
    return out


def _host(x, inverse, mean_u, std_u, denom_u):
    """The host ``(n, 2)`` residual columns by the parallel njit pass."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    f = np.float64  # Intentional float64: the residuals are formed in double precision
    with parallel_kernel_entry():
        return _residuals_njit(
            np.ascontiguousarray(x, dtype=f), np.ascontiguousarray(inverse, dtype=np.int64), np.ascontiguousarray(mean_u, dtype=f),
            np.ascontiguousarray(std_u, dtype=f), np.ascontiguousarray(denom_u, dtype=f),
        )


def _dev(x, inverse, mean_u, std_u, denom_u):
    """The device ``(n, 2)`` residual columns (None without a device)."""
    res = _dev_fn(x, inverse, mean_u, std_u, denom_u)
    return None if res is None else np.column_stack(res)


def _sweep_inputs(dims: dict) -> tuple:
    """Rows in ``_GROUPS`` groups with per-group tables, one group with an undefined denominator (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    denom = rng.uniform(0.5, 2.0, _GROUPS)
    denom[0] = np.nan
    return rng.standard_normal(n), rng.integers(0, _GROUPS, n), rng.standard_normal(_GROUPS), rng.uniform(0.5, 1.5, _GROUPS), denom


_SPEC, _auto = column_entry(__name__, "composite_residuals_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def composite_residuals_auto(x: np.ndarray, inverse: np.ndarray, mean_u: np.ndarray, std_u: np.ndarray, denom_u: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """``(z, ratio)`` columns of ``x`` in its dtype, on the side the cache picks for the row count."""
    zr = _auto(x, inverse, mean_u, std_u, denom_u)
    return np.ascontiguousarray(zr[:, 0], dtype=x.dtype), np.ascontiguousarray(zr[:, 1], dtype=x.dtype)


__all__ = ["_SPEC", "_SWEEP_ROWS", "composite_residuals_auto"]
