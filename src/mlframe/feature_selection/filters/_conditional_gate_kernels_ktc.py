"""Kernel-tuning entry of the conditional-gate mask block (``out[i, j] = av[i]`` where ``cv[i] > taus[j]``, else ``av[i] * 0``): the parallel njit grid against the device twin, swept in every
placement. The key is the row count."""

from __future__ import annotations

import numpy as np

from ._conditional_gate_kernels import _gate_mask_grid_njit
from ._conditional_gate_kernels_twin_gpu import gate_mask_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_TAUS = 17


def _host(cv, av, taus):
    """The host ``(n, n_tau)`` mask block by the parallel njit grid."""
    return _gate_mask_grid_njit(np.ascontiguousarray(cv), np.ascontiguousarray(av), np.ascontiguousarray(taus))


def _sweep_inputs(dims: dict) -> tuple:
    """A gate column, an operand column and ``_TAUS`` thresholds across the gate's range (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    return rng.standard_normal(n), rng.standard_normal(n), np.linspace(-2.0, 2.0, _TAUS)


_SPEC, _auto = column_entry(__name__, "gate_mask_backend", _host, _dev_fn, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=1)


def gate_mask_auto(cv: np.ndarray, av: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """``(n, n_tau)`` mask block in the dtype of ``av`` on the side the cache picks for the row count."""
    return np.asarray(_auto(cv, av, taus), dtype=np.asarray(av).dtype)


__all__ = ["_SPEC", "_SWEEP_ROWS", "gate_mask_auto"]
