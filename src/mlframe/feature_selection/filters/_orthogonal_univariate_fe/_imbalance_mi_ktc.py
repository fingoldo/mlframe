"""Kernel-tuning entry of the class-balanced plug-in MI of a finite ``(n, k)`` matrix against class codes: the parallel njit kernel against the device twin, swept in every placement.
The key is the row count."""

from __future__ import annotations

import numpy as np

from .._ktc_entry import column_entry
from ._imbalance_mi import _class_balanced_mi_batch_njit
from ._imbalance_mi_twin_gpu import class_balanced_mi_batch_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 500_000]
_SWEEP_COLS = 16
_SWEEP_CLASSES = 3


def _host(X, y, class_w, n_bins) -> np.ndarray:
    """The host balanced MI of every column of ``X`` by the parallel njit kernel."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    f = np.float64  # Intentional float64: class weights and the MI accumulators are double
    with parallel_kernel_entry():
        return np.asarray(_class_balanced_mi_batch_njit(np.ascontiguousarray(X), np.ascontiguousarray(y, dtype=np.int64), np.ascontiguousarray(class_w, dtype=f), int(n_bins)))


def _dev(X, y, class_w, n_bins):
    """The device balanced MI of every column of ``X`` (None without a device or beyond the kernel's bin and class bounds)."""
    return _dev_fn(X, y, class_w, int(n_bins))


def _sweep_inputs(dims: dict) -> tuple:
    """Columns of mixed strength against imbalanced class codes, the inverse-prior class weights and 10 bins (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    y = rng.choice(_SWEEP_CLASSES, size=n, p=[0.8, 0.15, 0.05]).astype(np.int64)
    X = rng.standard_normal((n, _SWEEP_COLS))
    X[:, :4] += y[:, None] * np.asarray([0.8, 0.4, 0.2, 0.05])
    w = 1.0 / (_SWEEP_CLASSES * np.bincount(y, minlength=_SWEEP_CLASSES))
    return X, y, w, 10


_SPEC, _auto = column_entry(__name__, "class_balanced_mi_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-7, atol=1e-9, salt=1)


def class_balanced_mi_auto(X: np.ndarray, y: np.ndarray, class_w: np.ndarray, n_bins: int) -> np.ndarray:
    """Class-balanced MI of every column of the finite matrix ``X`` on the side the cache picks for the row count."""
    return np.asarray(_auto(X, y, class_w, int(n_bins)), dtype=np.float64)  # Intentional float64: MI output vector

__all__ = ["_SPEC", "_SWEEP_ROWS", "class_balanced_mi_auto"]
