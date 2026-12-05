"""Kernel-tuning entry of the per-category centred moments ``(cnt, mean, m2, m3, m4)`` of a target column (the target-encoding fit): the njit two-pass kernel against the device twin,
swept in every placement. The five vectors travel as one ``(5, n_cats)`` array; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._ktc_entry import column_entry
from ._numba_utils_fe_kernels import _per_cat_centered_moments_njit
from ._target_encoding_fe_twin_gpu import per_cat_centered_moments_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_CATS = 1_000
_SWEEP_EMPTY = 3


def _host(inverse, y, n_cats) -> np.ndarray:
    """The host ``(5, n_cats)`` moments by the njit two-pass kernel."""
    f = np.float64  # Intentional float64: the centred moments are accumulated in double precision
    return np.stack(_per_cat_centered_moments_njit(np.ascontiguousarray(inverse), np.ascontiguousarray(y, dtype=f), int(n_cats)))


def _dev(inverse, y, n_cats):
    """The device ``(5, n_cats)`` moments (None without a device)."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    return cp.stack(_dev_fn(inverse, y, int(n_cats)))


def _sweep_inputs(dims: dict) -> tuple:
    """Category codes over ``_SWEEP_CATS`` categories (the table holds ``_SWEEP_EMPTY`` more, empty ones) and a target with a large offset (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    return rng.integers(0, _SWEEP_CATS, n).astype(np.int64), 100.0 + 0.5 * rng.standard_normal(n), _SWEEP_CATS + _SWEEP_EMPTY


_SPEC, _auto = column_entry(__name__, "target_encoding_moments_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-6, atol=1e-8, salt=1)


def per_cat_centered_moments_auto(inverse: np.ndarray, y: np.ndarray, n_cats: int) -> tuple:
    """``(cnt, mean, m2, m3, m4)`` per category on the side the cache picks for the row count."""
    return tuple(_auto(inverse, y, int(n_cats)))


__all__ = ["_SPEC", "_SWEEP_ROWS", "per_cat_centered_moments_auto"]
