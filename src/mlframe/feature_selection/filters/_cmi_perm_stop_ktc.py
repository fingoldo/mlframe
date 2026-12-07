"""Kernel-tuning entry of the plug-in conditional MI ``I(X; Y | Z)`` of three integer code vectors (``_cmi_perm_stop._cmi_plugin_njit``): host njit against the fused device twin,
swept in every placement. The key is the row count; the permutation stop and the conditional-permutation test call it through ``cmi_plugin_auto``."""

from __future__ import annotations

import numpy as np

from ._cmi_perm_stop_twin_gpu import cmi_plugin_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_K = 8


def _host(x, y, z, kx, ky, kz):
    """The host plug-in CMI (nats) of the code vectors as a 1-element array."""
    from ._cmi_perm_stop import _cmi_plugin_njit

    f = np.int64
    return np.asarray([_cmi_plugin_njit(np.ascontiguousarray(x, dtype=f), np.ascontiguousarray(y, dtype=f), np.ascontiguousarray(z, dtype=f), int(kx), int(ky), int(kz))])


def _dev(x, y, z, kx, ky, kz):
    """The device plug-in CMI (nats) as a 1-element array, None without a device."""
    out = _dev_fn(x, y, z, int(kx), int(ky), int(kz))
    return None if out is None else np.asarray([out])


def _sweep_inputs(dims: dict) -> tuple:
    """Dependent code vectors with ``_SWEEP_K`` levels each (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    z = rng.integers(0, _SWEEP_K, n)
    y = (z + rng.integers(0, 3, n)) % _SWEEP_K
    x = (y + rng.integers(0, 4, n)) % _SWEEP_K
    return x.astype(np.int64), y.astype(np.int64), z.astype(np.int64), _SWEEP_K, _SWEEP_K, _SWEEP_K


_SPEC, _auto = column_entry(__name__, "cmi_plugin_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12)


def cmi_plugin_auto(x: np.ndarray, y: np.ndarray, z_comp: np.ndarray, K_x: int, K_y: int, K_z: int) -> float:
    """Plug-in I(X; Y | Z) on the side the cache picks for the row count."""
    if not np.size(x):
        return 0.0
    return float(_auto(x, y, z_comp, int(K_x), int(K_y), int(K_z))[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "cmi_plugin_auto"]
