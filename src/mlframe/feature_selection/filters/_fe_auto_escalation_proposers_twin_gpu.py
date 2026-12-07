"""GPU twin of ``_fe_auto_escalation_proposers._heldout_abs_corr``: the absolute correlation of a candidate with the held-out target.

The host sanitises the candidate (non-finite values become 0), returns 0.0 for a constant candidate and takes ``abs(corrcoef)``, 0.0 when that is not
finite. The twin computes the five sums (x, y, x*x, y*y, x*y) in one fused pass over the rows, with the sanitisation in the kernel, and the
correlation from the sums on the host. The accumulators are double whatever the input type, so the sums do not lose the target's precision.

Type-generic source: ``{REAL}`` is the input type, one compiled module per type. Selection equivalence is the bar.

Device memory: one column per call (a column block of width one) with the vectors of the same length that the kernel needs, so the footprint is the row count of the call times a few words and does not depend on how many columns the caller scores; the caller's row block bounds it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void abs_corr_sums_{REAL}(const {REAL}* __restrict__ x, const {REAL}* __restrict__ y, const long long n, {ACC}* __restrict__ out)
{
    // Intentional float64: the sums are accumulated in 64-bit whatever the input type
    {ACC} sx = 0.0, sy = 0.0, sxx = 0.0, syy = 0.0, sxy = 0.0;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride) {
        {ACC} v = ({ACC})x[i];
        if (!isfinite(v)) v = 0.0;                                   /* np.nan_to_num: nan and both infinities become 0 */
        const {ACC} t = ({ACC})y[i];
        sx += v; sy += t; sxx += v * v; syy += t * t; sxy += v * t;
    }
    atomicAdd(out + 0, sx);
    atomicAdd(out + 1, sy);
    atomicAdd(out + 2, sxx);
    atomicAdd(out + 3, syy);
    atomicAdd(out + 4, sxy);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()
_BLOCKS = 256


def _kernel(cp: Any, real: str) -> Any:
    """The sums kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"abs_corr_sums_{real}")
        return _MODULES_BY_REAL[real]


def heldout_abs_corr_dev(vals_va: Any, y_va: Any, real: str = "double") -> float:
    """Device twin of ``_heldout_abs_corr(vals_va, y_va)``: the same float, computed from the fused sums of one kernel launch."""
    import cupy as cp

    f = cp.float64 if real == "double" else cp.float32  # Intentional float64: the double sums are read from double input unless the caller asks for float
    x_d = cp.ascontiguousarray(cp.asarray(vals_va, dtype=f).ravel())
    y_d = cp.ascontiguousarray(cp.asarray(y_va, dtype=f).ravel())
    n = int(x_d.shape[0])
    if n == 0 or int(y_d.shape[0]) != n:
        return 0.0
    out = cp.zeros(5, dtype=cp.float64)  # Intentional float64: the five accumulators are double
    _kernel(cp, real)((_BLOCKS,), (threads_for(_kernel(cp, real), n),), (x_d, y_d, np.int64(n), out))
    sx, sy, sxx, syy, sxy = (float(v) for v in cp.asnumpy(out))
    mx, my = sx / n, sy / n
    vx = sxx / n - mx * mx
    vy = syy / n - my * my
    if np.sqrt(max(vx, 0.0)) < 1e-12:
        return 0.0
    cov = sxy / n - mx * my
    if vy <= 0.0:
        return 0.0
    cc = cov / np.sqrt(vx * vy)
    return abs(float(cc)) if np.isfinite(cc) else 0.0
