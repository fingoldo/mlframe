"""Kernel-tuning entry of ``_hermite_robust._huber_irls_lstsq`` (Huber IRLS solve of the warp coefficients): host numpy against the device twin, swept in every placement. The first
operand is the ``(n, d)`` design block, which carries the row count as the key; the row weight travels as an array (empty for none) and a failed solve is an empty coefficient array.
"""

from __future__ import annotations

import numpy as np

from ._hermite_robust import _huber_irls_lstsq as _host_fn
from ._hermite_robust_twin_gpu import huber_irls_lstsq_dev as _dev_fn
from .._ktc_entry import column_entry

_SWEEP_ROWS = [4_000, 40_000, 400_000]
_SWEEP_DEGREE = 6


def _weight(rw):
    """The row weight, or None for the empty sentinel."""
    return None if int(rw.shape[0]) == 0 else rw


def _host(B, y, rw) -> np.ndarray:
    """The host coefficients (empty when the solve fails)."""
    r = _host_fn(np.asarray(B), np.asarray(y), row_weight=_weight(np.asarray(rw)))
    return np.empty(0) if r is None else np.asarray(r)


def _dev(B, y, rw):
    """The device coefficients (empty when the solve fails, None without a usable device)."""
    try:
        import cupy as cp

        r = _dev_fn(B, y, row_weight=_weight(cp.asarray(rw)))
    except ImportError:
        return None
    return np.empty(0) if r is None else r


def _sweep_inputs(dims: dict) -> tuple:
    """A polynomial design block and a cubic target with gross outliers (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    x = rng.uniform(-1.0, 1.0, n)
    B = np.stack([x**k for k in range(_SWEEP_DEGREE)], axis=1)
    y = 0.5 + x - 2.0 * x**3 + 0.05 * rng.standard_normal(n)
    y[rng.integers(0, n, max(3, n // 100))] += 50.0
    return B, y, np.empty(0)


_SPEC, _auto = column_entry(__name__, "huber_irls_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-5, atol=1e-7, salt=3)


def huber_irls_auto(B: np.ndarray, y: np.ndarray, row_weight: "np.ndarray | None" = None) -> "np.ndarray | None":
    """Huber IRLS coefficients of ``y ~ B c`` on the side the cache picks for the row count, or None when the solve fails."""
    rw = np.empty(0) if row_weight is None else np.asarray(row_weight).reshape(-1)
    r = _auto(B, y, rw)
    return None if r.size == 0 else r


__all__ = ["_SPEC", "_SWEEP_ROWS", "huber_irls_auto"]
