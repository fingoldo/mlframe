"""Kernel-tuning entry of ``_mm_mi`` (plug-in MI of two code vectors minus the Miller-Madow term): host bincount path against the device twin, swept in every placement.
The key is the row count."""

from __future__ import annotations

import numpy as np

from ._grouped_agg_heldout_uplift import _mm_mi_host as _host_fn
from ._ktc_entry import column_entry
from ._mm_mi_twin_gpu import mm_mi_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [50_000, 500_000, 4_000_000]
_K, _KY = 10, 2


def _sweep_inputs(dims: dict) -> tuple:
    """Ten-level codes and a correlated two-level target (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    codes = rng.integers(0, _K, n).astype(np.int64)
    return codes, ((codes + rng.integers(0, 12, n)) % 2).astype(np.int64)


def _host(codes, y, k=_K, ky=_KY):
    """The host value as a one-element vector."""
    return np.asarray([_host_fn(np.asarray(codes), k, np.asarray(y), ky)])


def _dev(codes, y, k=_K, ky=_KY):
    """The device value as a one-element vector (None without a device or on out-of-range codes)."""
    out = _dev_fn(codes, k, y, ky)
    return None if out is None else np.asarray([out])


_SPEC, _auto = column_entry(__name__, "mm_mi_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12)


def mm_mi_auto(codes: np.ndarray, k: int, y: np.ndarray, ky: int) -> float:
    """``_mm_mi`` on the side the cache picks for the row count; the host function's argument order."""
    c = np.asarray(codes)
    if c.ndim != 1 or c.dtype.kind not in "iu" or not c.size:
        return _host_fn(codes, k, y, ky)
    return float(_auto(c, y, int(k), int(ky))[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "mm_mi_auto"]
