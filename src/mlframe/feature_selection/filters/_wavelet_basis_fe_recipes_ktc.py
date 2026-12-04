"""Kernel-tuning entry of the held-out squared correlation of a wavelet leg with the target (``_heldout_r2``, the ``%3`` stride slice): a parallel njit pass against the device twin,
swept in every placement. The key is the row count; the statistic travels as a one-element array."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ._fe_usability_signal import _crit_np_dtype
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._ktc_entry import column_entry
from ._wavelet_basis_fe_recipes_twin_gpu import heldout_r2_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]


@njit(cache=True, nogil=True, parallel=True)
def _r2_njit(a, b):
    """Squared Pearson correlation of ``a`` with ``b`` from double sums; 0.0 for fewer than 10 rows or a standard deviation below 1e-12."""
    m = a.shape[0]
    if m < 10:
        return 0.0
    sa = 0.0
    sb = 0.0
    for i in prange(m):
        sa += a[i]
        sb += b[i]
    ma = sa / m
    mb = sb / m
    saa = 0.0
    sbb = 0.0
    sab = 0.0
    for i in prange(m):
        da = a[i] - ma
        db = b[i] - mb
        saa += da * da
        sbb += db * db
        sab += da * db
    if np.sqrt(saa / m) < 1e-12 or np.sqrt(sbb / m) < 1e-12:
        return 0.0
    r = sab / np.sqrt(saa * sbb)
    return r * r


def _host(v, y) -> np.ndarray:
    """The host held-out squared correlation of ``v`` with ``y`` as a one-element array."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    dtype = _crit_np_dtype()
    a = np.ascontiguousarray(np.asarray(v)[::3], dtype=dtype)
    b = np.ascontiguousarray(np.asarray(y)[::3], dtype=dtype)
    with parallel_kernel_entry():
        return np.asarray([_r2_njit(a, b)])


def _dev(v, y):
    """The device held-out squared correlation as a one-element array (None without a device)."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    r2 = _dev_fn(v, y, "float" if _crit_np_dtype() == np.float32 else "double")
    return None if r2 is None else np.asarray([r2])


def _sweep_inputs(dims: dict) -> tuple:
    """A signed three-level leg and a target that follows it (fixed seed), in the criterion dtype."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    leg = rng.integers(-1, 2, n)
    y = 0.4 * leg + rng.standard_normal(n)
    return leg.astype(_crit_np_dtype()), y.astype(_crit_np_dtype())


_SPEC, _auto = column_entry(__name__, "wavelet_heldout_r2_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-7, atol=1e-9, salt=1)


def heldout_r2_auto(v: np.ndarray, y: np.ndarray) -> float:
    """Held-out squared correlation of ``v`` with ``y`` on the side the cache picks for the row count."""
    return float(_auto(v, y)[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "heldout_r2_auto"]
