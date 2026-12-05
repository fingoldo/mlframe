"""Kernel-tuning entry of ``_modulus_perm_null.residue_mi_per_perm`` (MI of one binned residue against every permuted target): njit host against the device twin, swept in every
placement. Both sides return the ``(n_perm,)`` MI vector; the key is the row count of the residue."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._modulus_perm_null import residue_mi_per_perm as _host_fn
from ._modulus_perm_null_twin_gpu import residue_mi_per_perm_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_PERMS = 32
_SWEEP_BINS = 12
_SWEEP_CLASSES = 3


def _host(r, yi_perms, n_bins) -> np.ndarray:
    """The host per-permutation MI vector."""
    return np.asarray(_host_fn(np.asarray(r), np.asarray(yi_perms), int(n_bins)))


def _dev(r, yi_perms, n_bins):
    """The device per-permutation MI vector (None without a usable device or when the tables exceed shared memory)."""
    return _dev_fn(r, yi_perms, int(n_bins))


def _sweep_inputs(dims: dict) -> tuple:
    """A residue column and permuted copies of a dependent class target (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    r = rng.integers(0, _SWEEP_BINS, n).astype(np.float32)
    y = ((r.astype(np.int64) + rng.integers(0, 4, n)) % _SWEEP_CLASSES).astype(np.int64)
    perms = np.stack([rng.permutation(y) for _ in range(_SWEEP_PERMS)])
    return r, perms, _SWEEP_BINS


_SPEC, _auto = column_entry(__name__, "residue_mi_per_perm_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-8, atol=1e-10, salt=1)


def residue_mi_per_perm_auto(r: np.ndarray, yi_perms: np.ndarray, n_bins: int) -> np.ndarray:
    """``MI(r; yi_perms[p])`` for every permutation on the side the cache picks for the row count."""
    return _auto(r, yi_perms, n_bins)  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "residue_mi_per_perm_auto"]
