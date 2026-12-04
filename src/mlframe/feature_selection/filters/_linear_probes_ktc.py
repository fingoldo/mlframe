"""Kernel-tuning entry of the binary logistic loss and residual of ``_linear_probes`` (``_logistic_loss_and_residual``, the body of every L-BFGS iteration): host njit against the device twin,
swept in every placement. Both sides return one array ``[loss, residual_0, ..., residual_{n-1}]``; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._ktc_entry import column_entry
from ._linear_probes import _logistic_loss_and_residual as _host_fn
from ._linear_probes_twin_gpu import logistic_loss_and_residual_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]


def _host(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The host loss and residual as one array, the loss first."""
    total, r = _host_fn(np.ascontiguousarray(z, dtype=np.float64), np.ascontiguousarray(y))  # Intentional float64: the loss is a sum over rows compared at a tight gradient tolerance
    return np.concatenate(([total], r))


def _dev(z, y):
    """The device loss and residual as one array, the loss first (None without a usable device)."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    total, r = _dev_fn(z, y)
    return cp.concatenate((cp.asarray([total], dtype=r.dtype), r))


def _sweep_inputs(dims: dict) -> tuple:
    """Scores spread over the stable-split range and 0/1 label codes (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    return 3.0 * rng.standard_normal(n), rng.integers(0, 2, n).astype(np.int64)


_SPEC, _auto = column_entry(__name__, "logistic_loss_residual_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-8, atol=1e-9, salt=1)


def logistic_loss_and_residual_auto(z: np.ndarray, y: np.ndarray) -> tuple:
    """``(loss, residual)`` of the scores ``z`` and label codes ``y`` on the side the cache picks for the row count."""
    out = _auto(z, y)
    return float(out[0]), out[1:]


__all__ = ["_SPEC", "_SWEEP_ROWS", "logistic_loss_and_residual_auto"]
