"""Kernel-tuning entry of ``_pid_decomposition._mi_x_pair_y_njit`` (plug-in ``I({X_1, X_2}; Y)`` of a count tensor): host njit against the device twin, swept in every
placement. The tensor travels flat with its three extents; the key is the cell count, and the device refuses a tensor above one block's shared memory (the host answers).
"""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._pid_decomposition import _mi_x_pair_y_njit as _host_fn
from ._pid_decomposition_twin_gpu import mi_x_pair_y_gpu as _dev_fn

_SWEEP_ROWS = [2_000, 6_000, 12_000]
_SWEEP_KY = 4


def _host(flat, k1, k2, ky) -> np.ndarray:
    """The host MI as a one-element array."""
    joint = np.ascontiguousarray(flat, dtype=np.float64).reshape(int(k1), int(k2), int(ky))  # Intentional float64: the plug-in MI is computed in double
    return np.asarray([_host_fn(joint)], dtype=np.float64)  # Intentional float64: the MI statistic is compared at double precision


def _dev(flat, k1, k2, ky):
    """The device MI as a one-element array (None without a usable device or above the shared-memory limit)."""
    r = _dev_fn(flat.reshape(int(k1), int(k2), int(ky)))
    return None if r is None else np.asarray([r], dtype=np.float64)  # Intentional float64: the MI statistic is compared at double precision


def _sweep_inputs(dims: dict) -> tuple:
    """A dependent count tensor with ``n_samples`` cells (fixed seed)."""
    rng = np.random.default_rng(0)
    cells = int(dims["n_samples"])
    k1 = k2 = max(2, int(np.sqrt(cells // _SWEEP_KY)))
    joint = rng.poisson(3.0, size=(k1, k2, _SWEEP_KY)).astype(np.float64)  # Intentional float64: count tensor as the host builds it
    joint[:, :, 0] += (np.arange(k1)[:, None] % 2) * 4.0
    return joint.ravel(), k1, k2, _SWEEP_KY


_SPEC, _auto = column_entry(__name__, "mi_x_pair_y_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def mi_x_pair_y_auto(joint: np.ndarray) -> float:
    """``I({X_1, X_2}; Y)`` in nats of the ``(K_x1, K_x2, K_y)`` count tensor on the side the cache picks for its cell count."""
    k1, k2, ky = joint.shape
    return float(_auto(joint.ravel(), k1, k2, ky)[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "mi_x_pair_y_auto"]
