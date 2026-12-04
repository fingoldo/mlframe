"""Kernel-tuning entry of ``_cluster_aggregate_nonlinear.apply_method_nonlinear_host`` (row median, signed max-abs, signed l2 sum): host numba against the device twin, swept in every
placement. Both sides return one value per row; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._cluster_aggregate_nonlinear import apply_method_nonlinear_host as _host_fn
from ._cluster_aggregate_twin_gpu import apply_method_nonlinear_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_MEMBERS = 8
_SWEEP_METHOD = "median"


def _host(Z, method) -> np.ndarray:
    """The host row reduction."""
    return _host_fn(np.asarray(Z), str(method))


def _dev(Z, method):
    """The device row reduction (None without a usable device)."""
    return _dev_fn(Z, str(method))


def _sweep_inputs(dims: dict) -> tuple:
    """A matrix of standardized cluster members with a shared component (fixed seed) and the method name."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    return rng.standard_normal((n, _SWEEP_MEMBERS)) + rng.standard_normal((n, 1)), _SWEEP_METHOD


_SPEC, _auto = column_entry(__name__, "apply_method_nonlinear_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def apply_method_nonlinear_auto(Z: np.ndarray, method: str) -> np.ndarray:
    """Row-reduce ``Z`` with ``method`` on the side the cache picks for the row count; a floating input keeps its dtype."""
    z = np.asarray(Z)
    out = _auto(z, method)
    return out.astype(z.dtype, copy=False) if z.dtype.kind == "f" else out  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "apply_method_nonlinear_auto"]
