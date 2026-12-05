"""Kernel-tuning entry of ``_bur_term._mi_pair_njit`` (plug-in MI of two integer-coded columns): host njit loop against the device twin, swept in every placement.
Both sides return a one-element array; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._bur_term import _mi_pair_njit as _host_fn
from ._bur_term_twin_gpu import mi_pair_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 4_000_000]
_SWEEP_KX = 16
_SWEEP_KY = 8


def _host(x, y, k_x, k_y) -> np.ndarray:
    """The host plug-in MI as a one-element array."""
    xi = np.ascontiguousarray(x, dtype=np.int64)
    yi = np.ascontiguousarray(y, dtype=np.int64)
    return np.asarray([_host_fn(xi, yi, int(k_x), int(k_y))])


def _dev(x, y, k_x, k_y):
    """The device plug-in MI as a one-element array (None without a usable device)."""
    r = _dev_fn(x, y, int(k_x), int(k_y))
    return None if r is None else np.asarray([r])


def _sweep_inputs(dims: dict) -> tuple:
    """Two dependent integer-coded columns and their bin counts (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    y = rng.integers(0, _SWEEP_KY, n).astype(np.int64)
    x = ((y * 2 + rng.integers(0, 6, n)) % _SWEEP_KX).astype(np.int64)
    return x, y, _SWEEP_KX, _SWEEP_KY


_SPEC, _auto = column_entry(__name__, "bur_term_mi_pair_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def mi_pair_auto(x: np.ndarray, y: np.ndarray, k_x: int, k_y: int) -> float:
    """Plug-in ``I(X; Y)`` of two integer-coded columns on the side the cache picks for the row count."""
    return float(_auto(x, y, k_x, k_y)[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "mi_pair_auto"]
