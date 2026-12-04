"""Kernel-tuning entry of ``joint_entropy_2var`` (``H(X_a, X_b)`` of a column pair of the binned matrix): host njit kernel against the device twin, swept in every placement.
The key is the row count."""

from __future__ import annotations

import numpy as np

from .._ktc_entry import column_entry
from .._class_encoding_twin_gpu import joint_entropy_2var_dev as _dev_fn
from ._class_encoding import joint_entropy_2var as _host_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 4_000_000]
_NB = 16


def _sweep_inputs(dims: dict) -> tuple:
    """A (n, 8) int8 binned matrix with sixteen bins per column (fixed seed)."""
    return (np.random.default_rng(0).integers(0, _NB, (int(dims["n_samples"]), 8)).astype(np.int8),)


def _host(fd, a=1, b=4, nb_a=_NB, nb_b=_NB):
    """The host entropy as a one-element vector."""
    return np.asarray([_host_fn(np.asarray(fd), a, b, nb_a, nb_b)])


def _dev(fd, a=1, b=4, nb_a=_NB, nb_b=_NB):
    """The device entropy as a one-element vector (None without a device)."""
    out = _dev_fn(fd, a, b, nb_a, nb_b)
    return None if out is None else np.asarray([out])


_SPEC, _auto = column_entry(__name__, "joint_entropy_2var_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12)


def joint_entropy_2var_auto(factors_data: np.ndarray, ia: int, ib: int, nb_a: int, nb_b: int) -> float:
    """``joint_entropy_2var`` on the side the cache picks for the row count; the host function's argument order."""
    fd = np.asarray(factors_data)
    if fd.ndim != 2 or not fd.shape[0]:
        return float(_host_fn(factors_data, ia, ib, nb_a, nb_b))
    return float(_auto(fd, int(ia), int(ib), int(nb_a), int(nb_b))[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "joint_entropy_2var_auto"]
