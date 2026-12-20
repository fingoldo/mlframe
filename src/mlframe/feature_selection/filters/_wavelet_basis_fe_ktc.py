"""Kernel-tuning entry of the integer codes of a continuous column for the wavelet joint-MI gate (``_x_codes``): host numpy against the device twin, swept in every placement.
The key is the row count."""

from __future__ import annotations

import numpy as np
from mlframe._finite import all_finite

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._ktc_entry import column_entry
from ._numba_utils_fe_kernels import x_codes_host
from ._wavelet_basis_fe import _x_codes
from ._wavelet_basis_fe_twin_gpu import x_codes_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]


def _host(v, nbins) -> np.ndarray:
    """The host codes of the column ``v``: the njit kernels for a finite column, the numpy form when it holds NaN or inf (``np.unique`` collapses NaN, the distinct scan does not)."""
    v = np.asarray(v)
    if not all_finite(v):
        return _x_codes(v, int(nbins))
    return x_codes_host(v, int(nbins))


def _dev(v, nbins):
    """The device codes of the column ``v`` (None without a device)."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    return _dev_fn(v, int(nbins))


def _sweep_inputs(dims: dict) -> tuple:
    """A continuous column and 10 bins (fixed seed)."""
    return np.random.default_rng(0).standard_normal(int(dims["n_samples"])), 10


_SPEC, _auto = column_entry(__name__, "wavelet_x_codes_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=2)


def x_codes_auto(v: np.ndarray, nbins: int = 10) -> np.ndarray:
    """Integer codes of the column ``v`` (at most ``nbins`` of them) on the side the cache picks for the row count."""
    return np.asarray(_auto(v, int(nbins)), dtype=np.int64)


__all__ = ["_SPEC", "_SWEEP_ROWS", "x_codes_auto"]
