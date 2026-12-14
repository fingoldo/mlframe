"""Device twin of ``_analytic_p_value`` (the G-test tail of a 2 x K table) and its incomplete-gamma evaluation ``_gammaincc_nb``, one thread per candidate.

The host function is ``_numba_utils_cross_module._analytic_p_value(mi, n, n_classes)``: the regularised upper incomplete gamma ``Q(df / 2, n * mi)`` with
``df = n_classes - 1``, clipped to ``[0, 1]``. Every candidate of one call shares ``n`` and ``n_classes``; the candidates differ in ``mi``.

The p-value is compared with a significance level, so the whole evaluation is double (``{REAL}`` is ``double`` for this kernel). The series and
continued-fraction loops are the host loops, with the same tolerances and iteration caps, in one thread per candidate with no shared memory.

Kernels: ``analytic_p_value``. Returns ``None`` without a usable CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

# The device incomplete gamma; ``_root_decision_twin_gpu`` includes the same source for the root test.
GAMMA_SRC = r"""
// Intentional float64: the p-value is compared with alpha, so the series and the continued fraction run in double.
__device__ {REAL} gammaincc_dev({REAL} a, {REAL} x)
{
    if (x <= ({REAL})0) return ({REAL})1;
    const {REAL} gln = lgamma(a);
    if (x < a + ({REAL})1) {
        {REAL} ap = a;
        {REAL} s = ({REAL})1 / a;
        {REAL} d = s;
        for (int it = 0; it < 10000; ++it) {
            ap += ({REAL})1;
            d *= x / ap;
            s += d;
            if (fabs(d) < fabs(s) * ({REAL})1e-16) break;
        }
        return ({REAL})1 - s * exp(-x + a * log(x) - gln);
    }
    {REAL} b = x + ({REAL})1 - a;
    {REAL} c = ({REAL})1 / ({REAL})1e-300;
    {REAL} d = ({REAL})1 / b;
    {REAL} h = d;
    for (int i = 1; i < 10000; ++i) {
        const {REAL} an = -(({REAL})i) * (({REAL})i - a);
        b += ({REAL})2;
        d = an * d + b;
        if (fabs(d) < ({REAL})1e-300) d = ({REAL})1e-300;
        c = b + an / c;
        if (fabs(c) < ({REAL})1e-300) c = ({REAL})1e-300;
        d = ({REAL})1 / d;
        const {REAL} de = d * c;
        h *= de;
        if (fabs(de - ({REAL})1) < ({REAL})1e-16) break;
    }
    return exp(-x + a * log(x) - gln) * h;
}

// The G-test tail of a 2 x K table (df = K - 1), as _analytic_p_value: 1 when df <= 0, n <= 0 or mi <= 0; the result is clipped to [0, 1].
__device__ {REAL} analytic_p_value_dev({REAL} mi, long long n, long long n_classes)
{
    const long long df = n_classes - 1;
    if (df <= 0 || n <= 0 || mi <= ({REAL})0) return ({REAL})1;
    const {REAL} p = gammaincc_dev(({REAL})0.5 * ({REAL})df, ({REAL})0.5 * ({REAL})2 * ({REAL})n * mi);
    return fmin(({REAL})1, fmax(({REAL})0, p));
}

// One thread per candidate: out[c] is the analytic p-value of mi[c] for a table of n rows and n_classes classes.
extern "C" __global__ void analytic_p_value(const {REAL}* __restrict__ mi, const long long n_cand, const long long n, const long long n_classes,
                                            {REAL}* __restrict__ out)
{
    const long long c = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= n_cand) return;
    out[c] = analytic_p_value_dev(mi[c], n, n_classes);
}
"""

_SRC = GAMMA_SRC
_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _mods(cp: Any) -> dict:
    """The kernels compiled once, double throughout (intentional: the p-value is compared with a significance level)."""
    with _CACHE_LOCK:
        if "f64" not in _MODULES:
            # Intentional float64: the analytic p-value is compared with alpha at full precision
            src = _SRC.replace("{REAL}", "double")
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES["f64"] = {"analytic_p_value": mod.get_function("analytic_p_value")}
        return _MODULES["f64"]  # type: ignore[no-any-return]


def analytic_p_value_dev(mi: np.ndarray, n: int, n_classes: int) -> "np.ndarray | None":
    """Device analytic p-values of the candidates ``mi`` for one table shape ``(n, n_classes)``, on the host as double; ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    try:
        import cupy as cp
    except Exception as exc:
        logger.debug("analytic_p_value_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    mi_h = np.ascontiguousarray(mi, dtype=np.float64)  # Intentional float64: the p-value input at full precision
    n_cand = int(mi_h.shape[0])
    if n_cand == 0:
        return np.empty(0, dtype=np.float64)  # Intentional float64: empty p-value vector
    d_mi = cp.asarray(mi_h)
    out = cp.empty(n_cand, dtype=cp.float64)  # Intentional float64: p-value output
    kern = _mods(cp)["analytic_p_value"]
    t = threads_for(kern, n_cand)
    kern(((n_cand + t - 1) // t,), (t,), (d_mi, np.int64(n_cand), np.int64(n), np.int64(n_classes), out))
    return cp.asnumpy(out)  # type: ignore[no-any-return]


__all__ = ["analytic_p_value_dev", "GAMMA_SRC"]
