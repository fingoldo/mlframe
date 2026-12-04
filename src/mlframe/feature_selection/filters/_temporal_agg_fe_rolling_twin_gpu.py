"""GPU twin of ``_temporal_agg_fe_rolling._rolling_stat_past_only_njit``: the strict-past time-window statistic within each entity.

The host builds the per-row ``prev`` link (the previous row of the same entity, in row order) with a vectorised stable sort; the fused kernel
then has one thread per row walk back the chain while ``times[j] >= t - td``, folding the finite values strictly before ``t`` into count,
sum, Welford mean and m2, min and max, and writes the requested stat (0 count, 1 mean, 2 std with ddof 1, 3 min, 4 max; NaN when empty).
That is the same walk and the same Welford update order as the njit kernel.

``{REAL}`` is the value type (``real`` argument, default float64); the accumulators are ``{ACC}``, float64 (Intentional float64: the window
sums and the Welford m2 are compared with the host at double resolution). Times are int64 (nanoseconds or ordinals, compared exactly) or float
(compared in double, as the njit kernel does); the time type is a typed kernel parameter, one module per (value, time) type. Block size from ``threads_for``. Returns a host numpy array, or ``None`` without CUDA.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void rolling_past_{TSUF}_{REAL}(const {TIME}* __restrict__ times, const {REAL}* __restrict__ vals,
        const long long* __restrict__ prev, const {TIME} td, const int stat, const long long n, {ACC}* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const {TIME} t = times[i];
    const {TIME} lo = t - td;
    long long cnt = 0;
    {ACC} s = 0, mean = 0, m2 = 0, mn = 0, mx = 0;
    long long j = prev[i];
    while (j != -1 && times[j] >= lo) {
        if (times[j] < t) {
            const {ACC} v = ({ACC})vals[j];
            if (isfinite(v)) {
                cnt += 1;
                s += v;
                const {ACC} delta = v - mean;
                mean += delta / ({ACC})cnt;
                m2 += delta * (v - mean);
                if (cnt == 1) { mn = v; mx = v; }
                else { mn = fmin(mn, v); mx = fmax(mx, v); }
            }
        }
        j = prev[j];
    }
    {ACC} r = ({ACC})0 / ({ACC})0;
    if (cnt > 0) {
        if (stat == 0) r = ({ACC})cnt;
        else if (stat == 1) r = s / ({ACC})cnt;
        else if (stat == 2) {
            const {ACC} var = m2 / ({ACC})(cnt - 1);
            r = (cnt <= 1) ? ({ACC})0 : (var > ({ACC})0 ? sqrt(var) : ({ACC})0);
        }
        else if (stat == 3) r = mn;
        else if (stat == 4) r = mx;
    }
    out[i] = r;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _cupy() -> Any:
    """The CuPy module when at least one CUDA device is visible, else ``None``."""
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        return cp
    except Exception as exc:
        logger.debug("_cupy: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def _module(cp: Any, real: str, float_times: bool) -> Any:
    """One module per (value type, time type): int64 times compare exactly; float times compare in double, as the host njit does."""
    with _CACHE_LOCK:
        key = (real, float_times)
        if key not in _MODULES:
            time_c, tsuf = ("{ACC}", "f64") if float_times else ("long long", "i64")
            src = _SRC.replace("{TIME}", time_c).replace("{TSUF}", tsuf).replace("{REAL}", real).replace("{ACC}", "double")
            _MODULES[key] = cp.RawModule(code=src, options=("--std=c++14",))
        return _MODULES[key]


def previous_same_group(group_codes: np.ndarray) -> np.ndarray:
    """``prev[i]`` = the last row before ``i`` with the same group code, or -1 (vectorised: one stable sort, no per-row loop)."""
    g = np.asarray(group_codes, dtype=np.int64).ravel()
    n = g.size
    prev = np.full(n, -1, dtype=np.int64)
    if n < 2:
        return prev
    order = np.argsort(g, kind="stable")
    same = g[order[1:]] == g[order[:-1]]
    prev[order[1:][same]] = order[:-1][same]
    return prev


def rolling_stat_past_only_dev(times: Any, vals: Any, group_codes: Any, td: int, stat_code: int, real: str = "double") -> Optional[np.ndarray]:
    """Device twin of ``_rolling_stat_past_only_njit(times, vals, group_codes, td, stat_code, n_groups)``: the host array of the stat, or ``None`` without CUDA."""
    cp = _cupy()
    if cp is None:
        return None
    t_raw = np.ascontiguousarray(np.asarray(times).ravel())
    float_times = bool(np.issubdtype(t_raw.dtype, np.floating))
    if not float_times and not np.issubdtype(t_raw.dtype, np.integer):
        raise TypeError("times must be an integer or float array")
    n = int(t_raw.size)
    # Intentional float64: float times are compared as exact doubles, as the host njit does
    if float_times:
        t = cp.asarray(t_raw.astype(np.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
        td_arg = cp.float64(float(td))
    else:
        t = cp.asarray(t_raw.astype(np.int64))
        td_arg = cp.int64(int(td))
    # Intentional float64: values are read as double, the window sums are accumulated in double precision
    v_dt = cp.float64 if real == "double" else cp.float32
    v = cp.ascontiguousarray(cp.asarray(vals, dtype=v_dt).ravel())
    p = cp.asarray(previous_same_group(group_codes))
    out = cp.empty(n, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    tsuf = "f64" if float_times else "i64"
    kern = _module(cp, real, float_times).get_function(f"rolling_past_{tsuf}_{real}")
    t_block = max(32, int(threads_for(kern, max(1, n))))
    t_block = min(1024, 1 << (t_block.bit_length() - 1))
    kern(((n + t_block - 1) // t_block,), (t_block,), (t, v, p, td_arg, cp.int32(int(stat_code)), cp.int64(n), out))
    return cp.asnumpy(out)  # type: ignore[no-any-return]


__all__ = ["rolling_stat_past_only_dev", "previous_same_group"]
