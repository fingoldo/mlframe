"""Kernel-tuning entry of ``_interaction_information._marginal_mi_codes`` (plug-in MI of two code arrays and the occupied X-bin count): host numpy against the device twin, swept in every
placement. Both sides return a two-element array ``[mi, occupied]``; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._interaction_information import _marginal_mi_codes as _host_fn
from ._interaction_information_twin_gpu import marginal_mi_codes_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_KX = 12
_SWEEP_KY = 4


def _host(x_codes, y_codes, k_x, k_y, inv_n) -> np.ndarray:
    """The host ``[mi, occupied]`` pair as an array."""
    mi, occ = _host_fn(np.asarray(x_codes), np.asarray(y_codes), int(k_x), int(k_y), float(inv_n))
    return np.asarray([mi, occ], dtype=np.float64)  # Intentional float64: the MI statistic is compared at double precision


def _dev(x_codes, y_codes, k_x, k_y, inv_n):
    """The device ``[mi, occupied]`` pair as an array (None without a usable device or when the table exceeds shared memory)."""
    r = _dev_fn(x_codes, y_codes, int(k_x), int(k_y), float(inv_n))
    return None if r is None else np.asarray(r, dtype=np.float64)  # Intentional float64: the MI statistic is compared at double precision


def _sweep_inputs(dims: dict) -> tuple:
    """Two dependent ordinal code columns and the table sizes (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    y = rng.integers(0, _SWEEP_KY, n).astype(np.int32)
    x = ((y * 2 + rng.integers(0, 6, n)) % _SWEEP_KX).astype(np.int32)
    return x, y, _SWEEP_KX, _SWEEP_KY, 1.0 / n


_SPEC, _auto = column_entry(__name__, "marginal_mi_codes_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def marginal_mi_codes_auto(x_codes: np.ndarray, y_codes: np.ndarray, k_x: int, k_y: int, inv_n: float) -> "tuple[float, int]":
    """``(I(X;Y), occupied X bins)`` on the side the cache picks for the row count."""
    r = _auto(x_codes, y_codes, k_x, k_y, inv_n)
    return float(r[0]), int(r[1])


__all__ = ["_SPEC", "_SWEEP_ROWS", "marginal_mi_codes_auto"]
