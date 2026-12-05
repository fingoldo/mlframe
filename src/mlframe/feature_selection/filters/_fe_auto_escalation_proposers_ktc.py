"""Kernel-tuning entry of the held-out absolute correlation of the FE auto-escalation proposers (candidate values against the held-out target, non-finite values read as 0): the parallel njit
sums against the device twin, swept in every placement. The key is the row count."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ._fe_auto_escalation_proposers_twin_gpu import heldout_abs_corr_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]


@njit(cache=True, nogil=True, parallel=True, error_model="numpy")
def _abs_corr_njit(x, y):
    """``|corr(x, y)|`` with non-finite ``x`` read as 0; 0.0 for a constant ``x`` (population std below 1e-12), a constant ``y`` or a non-finite result."""
    n = x.shape[0]
    if n == 0:
        return 0.0
    sx = 0.0
    sy = 0.0
    for i in prange(n):
        v = x[i]
        sx += v if np.isfinite(v) else 0.0
        sy += y[i]
    mx = sx / n
    my = sy / n
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for i in prange(n):
        v = x[i]
        dx = (v if np.isfinite(v) else 0.0) - mx
        dy = y[i] - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    if np.sqrt(sxx / n) < 1e-12 or syy <= 0.0:
        return 0.0
    cc = sxy / np.sqrt(sxx * syy)
    return abs(cc) if np.isfinite(cc) else 0.0


def _host(vals_va, y_va):
    """The host held-out ``|corr|`` by the parallel njit sums (0.0 when the lengths differ)."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    f = np.float64  # Intentional float64: the correlation sums run in double precision
    x = np.ascontiguousarray(vals_va, dtype=f).ravel()
    y = np.ascontiguousarray(y_va, dtype=f).ravel()
    if x.shape[0] != y.shape[0]:
        return 0.0
    with parallel_kernel_entry():
        return float(_abs_corr_njit(x, y))


def _sweep_inputs(dims: dict) -> tuple:
    """A candidate correlated with a target, with a few non-finite values (fixed seed)."""
    rng = np.random.default_rng(0)
    y = rng.standard_normal(int(dims["n_samples"]))
    x = 0.5 * y + rng.standard_normal(y.shape[0])
    x[[3, 17]] = np.nan
    x[29] = np.inf
    return x, y


_SPEC, _auto = column_entry(__name__, "heldout_abs_corr_backend", _host, _dev_fn, _sweep_inputs, _SWEEP_ROWS, rtol=1e-6, atol=1e-9, salt=1)


def heldout_abs_corr_auto(vals_va: np.ndarray, y_va: np.ndarray) -> float:
    """Held-out ``|corr|`` of the candidate values with the target on the side the cache picks for the row count."""
    return float(_auto(vals_va, y_va))


__all__ = ["_SPEC", "_SWEEP_ROWS", "heldout_abs_corr_auto"]
