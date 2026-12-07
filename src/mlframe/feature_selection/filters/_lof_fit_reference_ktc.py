"""Kernel-tuning entry of the LOF reference fit (``(lrd_ref, k_distance_ref)`` of the reference rows): the numpy brute-force ``_lof_fit_reference_host`` against the device twin
``lof_fit_reference_dev``, swept in every placement. The key is the number of reference rows; the sweep frame has 4 columns and k = 20."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._lof_fe_twin_gpu import lof_fit_reference_dev as _dev_fn

_SWEEP_ROWS = [100, 500, 2_000, 6_000]
_SWEEP_COLS = 4
_K = 20


def _host(X_ref, k):
    """``(lrd_ref, k_distance_ref)`` stacked into a ``(2, n)`` array by the host function."""
    from ._lof_fe import _lof_fit_reference_host

    lrd, kdist, _ = _lof_fit_reference_host(np.asarray(X_ref), int(k))
    return np.stack([lrd, kdist])


def _dev(X_ref, k):
    """The device pair stacked the same way, None without a usable device."""
    got = _dev_fn(np.asarray(X_ref), int(k))
    return None if got is None else np.stack([got[0], got[1]])


def _sweep_inputs(dims: dict) -> tuple:
    """A normal ``(n, 4)`` reference matrix in the criterion dtype (fixed seed) and ``k``."""
    from ._fe_usability_signal import _crit_np_dtype

    rng = np.random.default_rng(0)
    return rng.standard_normal((int(dims["n_samples"]), _SWEEP_COLS)).astype(_crit_np_dtype()), _K


_SPEC, _auto = column_entry(__name__, "lof_fit_reference_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-4, atol=1e-6)


def lof_fit_reference_auto(X_ref: np.ndarray, k: int) -> "tuple[np.ndarray, np.ndarray, int]":
    """``(lrd_ref, k_distance_ref, k_eff)`` on the side the cache picks for the reference row count."""
    both = np.asarray(_auto(X_ref, int(k)))
    return both[0], both[1], int(min(int(k), int(X_ref.shape[0]) - 1))
