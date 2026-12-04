"""Kernel-tuning entry of the Fourier basis evaluation of ``bases`` (``_fourier_eval_njit``): the njit loop against the device twin, swept in every placement. The key is the row count."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from .bases import _fourier_eval_njit as _host_fn
from .bases_twin_gpu import fourier_eval_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000, 4_000_000]
_SWEEP_HARMONICS = 6


def _host(z: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The host Fourier sum of the rescaled input ``z`` with the packed coefficients ``c``."""
    return _host_fn(np.ascontiguousarray(z, dtype=np.float64), np.ascontiguousarray(c, dtype=np.float64))  # type: ignore[no-any-return]  # Intentional float64: the njit evaluator accumulates in double


def _dev(z, c):
    """The device Fourier sum (a device input stays on the device)."""
    return _dev_fn(z, c, "double")


def _sweep_inputs(dims: dict) -> tuple:
    """Rescaled samples in ``[0, 1)`` and a coefficient vector of ``_SWEEP_HARMONICS`` harmonics (fixed seed)."""
    rng = np.random.default_rng(0)
    return rng.random(int(dims["n_samples"])), rng.standard_normal(2 * _SWEEP_HARMONICS)


_SPEC, _auto = column_entry(__name__, "fourier_eval_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-10, salt=1)


def fourier_eval_auto(z: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Fourier basis sum of ``z`` with coefficients ``c`` on the side the cache picks for the row count."""
    return np.asarray(_auto(z, c))


__all__ = ["_SPEC", "_SWEEP_ROWS", "fourier_eval_auto"]
