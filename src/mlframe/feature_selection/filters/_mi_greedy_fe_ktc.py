"""Kernel-tuning entry of the binary transforms of ``_mi_greedy_fe.BINARY_TRANSFORMS`` (one form of a column pair): numpy host against the fused device twin, swept in every
placement. Both sides return the ``(n,)`` column in the criterion dtype; the key is the row count."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ._fe_usability_signal import _crit_np_dtype
from ._ktc_entry import column_entry
from ._mi_greedy_fe_twin_gpu import binary_transforms_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 10_000_000]
_SWEEP_FORM = "ratio_log"


_CODES = {"add": 0, "sub": 1, "mul": 2, "div": 3, "max": 4, "min": 5, "abs_diff": 6, "ratio_log": 7}


@njit(cache=True, nogil=True, parallel=True)
def _binary_njit(a, b, code, out):
    """One fused parallel pass of the binary form ``code`` into ``out`` (the arithmetic runs at the width of ``out``)."""
    for i in prange(a.shape[0]):
        u = a[i]
        w = b[i]
        if code == 0:
            r = u + w
        elif code == 1:
            r = u - w
        elif code == 2:
            r = u * w
        elif code == 3:
            sg = 1.0 if w == 0.0 else (1.0 if w > 0.0 else -1.0)
            r = u / (w + 1e-12 * sg)
        elif code == 4:
            r = u if (u > w or u != u) else w  # a NaN on either side propagates, as np.maximum (the reference form) and the device twin do
        elif code == 5:
            r = u if (u < w or u != u) else w
        elif code == 6:
            r = abs(u - w)
        else:
            r = np.log1p(abs(u)) - np.log1p(abs(w))
        out[i] = r


def _host(a, b, name) -> np.ndarray:
    """The host column of the form ``name``, in one fused parallel pass."""
    dt = _crit_np_dtype()
    av = np.ascontiguousarray(a, dtype=dt)
    bv = np.ascontiguousarray(b, dtype=dt)
    out = np.empty(av.shape[0], dtype=dt)
    _binary_njit(av, bv, _CODES[str(name)], out)
    return out


def _dev(a, b, name):
    """The device column of the form ``name`` (None without a usable device)."""
    real = "float" if _crit_np_dtype() == np.float32 else "double"
    return _dev_fn(a, b, [str(name)], real)[0]


def _sweep_inputs(dims: dict) -> tuple:
    """Two heavy-tailed columns with some zeros in the second (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    a = rng.standard_normal(n) * 5.0
    b = rng.standard_normal(n) * 3.0
    b[::97] = 0.0
    dt = _crit_np_dtype()
    return a.astype(dt), b.astype(dt), _SWEEP_FORM


_SPEC, _auto = column_entry(__name__, "binary_transform_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-4, atol=1e-5, salt=2)


def binary_transform_auto(a: np.ndarray, b: np.ndarray, name: str) -> np.ndarray:
    """The binary form ``name`` of two columns on the side the cache picks for the row count."""
    return _auto(a, b, name)  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "binary_transform_auto"]
