"""Kernel-tuning entry of ``_binned_numeric_agg_moments._centered_moments_njit`` (mean and centred sums of squares, cubes and fourth powers of one column): host numba against the device
twin, swept in every placement. Both sides return a four-element array; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._binned_numeric_agg_fe import _centered_moments_njit as _host_fn
from ._binned_numeric_agg_fe_twin_gpu import centered_moments_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]


def _host(vf) -> np.ndarray:
    """The host ``(mean, m2, m3, m4)`` as an array."""
    return np.asarray(_host_fn(np.ascontiguousarray(vf, dtype=np.float64)))  # Intentional float64: the moments are compared at double precision


def _dev(vf):
    """The device ``(mean, m2, m3, m4)`` as an array (None without a usable device or for empty input)."""
    r = _dev_fn(vf)
    return None if r is None else np.asarray(r, dtype=np.float64)  # Intentional float64: the moments are compared at double precision


def _sweep_inputs(dims: dict) -> tuple:
    """A skewed column with a large offset (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    return (1.0e3 + rng.standard_normal(n) + 0.3 * rng.standard_normal(n) ** 2,)


_SPEC, _auto = column_entry(__name__, "centered_moments_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-8, atol=1e-8, salt=1)


def centered_moments_auto(vf: np.ndarray) -> "tuple[float, float, float, float]":
    """``(mean, sum((x-mean)^2), sum((x-mean)^3), sum((x-mean)^4))`` of a finite non-empty column on the side the cache picks for the row count."""
    r = _auto(vf)
    return float(r[0]), float(r[1]), float(r[2]), float(r[3])


__all__ = ["_SPEC", "_SWEEP_ROWS", "centered_moments_auto"]
