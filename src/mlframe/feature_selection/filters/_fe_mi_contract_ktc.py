"""Kernel-tuning entry of ``_fe_mi_contract.quantize_mi_tiebreak`` applied to a vector of MI values: a parallel njit loop against the device twin, swept in every placement.
The key is the number of values."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ._fe_mi_contract import _MI_TIEBREAK_QUANTUM
from ._fe_mi_contract_twin_gpu import quantize_mi_tiebreak_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 4_000_000]


@njit(cache=True, nogil=True, parallel=True)
def _quantize_njit(mi, quantum):
    """Snap every value to the ``quantum`` grid with half-even rounding; non-finite values and a non-positive quantum pass through."""
    n = mi.shape[0]
    out = np.empty(n)
    for i in prange(n):
        m = mi[i]
        out[i] = np.rint(m / quantum) * quantum if (quantum > 0.0 and np.isfinite(m)) else m
    return out


def _host(mi, quantum=_MI_TIEBREAK_QUANTUM) -> np.ndarray:
    """The snapped values by the parallel njit loop."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    with parallel_kernel_entry():
        return _quantize_njit(np.ascontiguousarray(mi, dtype=np.float64).ravel(), float(quantum))  # type: ignore[no-any-return]  # Intentional float64: MI statistic grid snap


def _dev(mi, quantum=_MI_TIEBREAK_QUANTUM):
    """The snapped values on the device (None without a usable device)."""
    return _dev_fn(mi, float(quantum), "double")


def _sweep_inputs(dims: dict) -> tuple:
    """MI-like values with a few non-finite ones, and the quantum (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    mi = rng.random(n) * 0.5
    mi[:: max(n // 50, 1)] = np.nan
    return mi, float(_MI_TIEBREAK_QUANTUM)


_SPEC, _auto = column_entry(__name__, "quantize_mi_tiebreak_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=1e-15, salt=1)


def quantize_mi_tiebreak_auto(mi: np.ndarray, quantum: float = _MI_TIEBREAK_QUANTUM) -> np.ndarray:
    """The MI values snapped to the tiebreaker grid, on the side the cache picks for their count."""
    return _auto(mi, quantum)  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "quantize_mi_tiebreak_auto"]
