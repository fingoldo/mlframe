"""Kernel-tuning entry of the pairwise symmetric-uncertainty matrix of ``correlated_features`` (``_su_pairs_njit`` symmetrised, ``_su_pairs_python`` without numba): host loop against
the device twin, swept in every placement. The codes travel as ``(n, p)`` integers, so the key is the row count."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from .correlated_features import _HAVE_NUMBA, _su_pairs_python
from .correlated_features_twin_gpu import su_pairs_dev as _su_dev

if _HAVE_NUMBA:
    from .correlated_features import _su_pairs_njit

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_COLUMNS = 12
_SWEEP_LEVELS = 8


def _host(codes: np.ndarray, ncats: np.ndarray, h: np.ndarray) -> np.ndarray:
    """The host SU matrix: the parallel njit loop (upper triangle, symmetrised) or the Python loop without numba."""
    if _HAVE_NUMBA and codes.shape[1] > 1:
        su = np.ascontiguousarray(_su_pairs_njit(np.ascontiguousarray(codes), ncats, h))
        return su + su.T  # type: ignore[no-any-return]
    return _su_pairs_python(codes, ncats, h)


def _dev(codes, ncats, h):
    """The device SU matrix of the ``(n, p)`` codes (a device array stays on the device)."""
    return _su_dev(codes, ncats, h, "double")


def _sweep_inputs(dims: dict) -> tuple:
    """Correlated integer code columns with their level counts and entropies (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    base = rng.integers(0, _SWEEP_LEVELS, size=n)
    codes = np.empty((n, _SWEEP_COLUMNS), dtype=np.int64)
    for j in range(_SWEEP_COLUMNS):
        flip = rng.random(n) < 0.1 * (j + 1)
        codes[:, j] = np.where(flip, rng.integers(0, _SWEEP_LEVELS, size=n), base)
    ncats = np.full(_SWEEP_COLUMNS, _SWEEP_LEVELS, dtype=np.int64)
    h = np.empty(_SWEEP_COLUMNS)
    for j in range(_SWEEP_COLUMNS):
        pr = np.bincount(codes[:, j], minlength=_SWEEP_LEVELS) / n
        pr = pr[pr > 0]
        h[j] = float(-(pr * np.log(pr)).sum())
    return codes, ncats, h


_SPEC, _auto = column_entry(__name__, "su_pairs_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def su_pairs_auto(codes: np.ndarray, ncats: np.ndarray, h: np.ndarray) -> np.ndarray:
    """``(p, p)`` symmetric-uncertainty matrix of the ``(n, p)`` codes on the side the cache picks for ``n``."""
    return np.asarray(_auto(codes, ncats, h), dtype=np.float64)  # Intentional float64: symmetric-uncertainty matrix


__all__ = ["_SPEC", "_SWEEP_ROWS", "su_pairs_auto"]
