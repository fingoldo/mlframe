"""Kernel-tuning entry of ``robust_scaled`` (median / robust-spread scaling clipped at 5): host numpy against the device twin, swept in every placement."""

from __future__ import annotations

import numpy as np
from mlframe._finite import all_finite
from numba import njit, prange

from ._ktc_entry import column_entry
from ._unary_credit_stats import SPREAD_FLOOR
from ._unary_credit_stats import robust_scaled as _host_numpy
from ._unary_credit_stats_twin_gpu import robust_scaled_dev as _dev

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [20_000, 200_000, 2_000_000]


def _sweep_inputs(dims: dict) -> tuple:
    """A heavy-tailed double column (fixed seed)."""
    return (np.random.default_rng(0).standard_t(3, int(dims["n_samples"])),)


@njit(cache=True, nogil=True, parallel=True)
def _clip_scale_njit(x, med, scale):
    """``clip((x - med) / scale, -5, 5)`` in one parallel pass."""
    n = x.shape[0]
    out = np.empty(n)
    for i in prange(n):
        v = (x[i] - med) / scale
        out[i] = -5.0 if v < -5.0 else (5.0 if v > 5.0 else v)
    return out


def _host(x: np.ndarray) -> np.ndarray:
    """``robust_scaled`` with one ``np.partition`` for the median and both quartiles (the numpy form partitions twice) and a fused parallel scale-and-clip pass."""
    # Intentional float64: regression sums of squares and p-values of the credit test
    a = np.ascontiguousarray(x, dtype=np.float64).ravel()
    n = a.shape[0]
    if n < 2 or not all_finite(a):
        return _host_numpy(x)
    # linear-interpolation quantiles (numpy default): position (n - 1) q, so the order statistics at floor and floor + 1
    pos25, pos75 = 0.25 * (n - 1), 0.75 * (n - 1)
    lo25, lo75 = int(pos25), int(pos75)
    mid = n // 2
    kth = sorted({lo25, min(lo25 + 1, n - 1), lo75, min(lo75 + 1, n - 1), mid - 1, mid})
    part = np.partition(a, kth)
    q25 = part[lo25] + (part[min(lo25 + 1, n - 1)] - part[lo25]) * (pos25 - lo25)
    q75 = part[lo75] + (part[min(lo75 + 1, n - 1)] - part[lo75]) * (pos75 - lo75)
    med = 0.5 * (part[mid - 1] + part[mid]) if n % 2 == 0 else part[mid]
    spread = float(q75 - q25) / 1.349
    scale = spread if spread > SPREAD_FLOOR else max(float(a.std()), SPREAD_FLOOR)
    return _clip_scale_njit(a, float(med), float(scale))  # type: ignore[no-any-return]


_SPEC, robust_scaled_auto = column_entry(__name__, "robust_scaled_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, salt=2)
