"""GPU twin of ``_temporal_agg_fe._expanding_stat_past_only_njit``: the expanding stat over the strict past of each entity.

The host walks the rows in (entity, time) order with a running Welford accumulator per entity. The twin does the same walk with one
thread per entity over that entity's contiguous segment: the segments come from a stable sort of the codes (host prep, cheap), and the
result is scattered back to the original row order. The running arithmetic is the host's: count, mean, Welford std (ddof 1), min, max.

Type-generic source: ``{REAL}`` is the value type, one compiled module per type.

Device memory: one value column and its group codes per call (a column block of width one), the grouped copy and the segment table; the caller's row block bounds n.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading

STAT_CODE = {"count": 0, "mean": 1, "std": 2, "min": 3, "max": 4}

_SRC = r"""
extern "C" __global__ void expanding_stat_past_{REAL}(
        const {REAL}* __restrict__ vals, const long long* __restrict__ seg_start, const int n_groups, const int stat_code,
        {REAL}* __restrict__ out)
{
    const int g = (int)(blockDim.x * blockIdx.x + threadIdx.x);
    if (g >= n_groups) return;
    const long long s0 = seg_start[g];
    const long long s1 = seg_start[g + 1];
    long long cnt = 0;
    {REAL} run_sum = {REAL}(0.0), run_mean = {REAL}(0.0), run_m2 = {REAL}(0.0);
    const {REAL} pinf = {REAL}(1.0) / {REAL}(0.0);
    {REAL} run_min = pinf, run_max = -pinf;
    const {REAL} nan_v = nan("");
    for (long long p = s0; p < s1; ++p) {
        {REAL} o = nan_v;
        if (cnt > 0) {
            if (stat_code == 0) o = {REAL}(cnt);
            else if (stat_code == 1) o = run_sum / {REAL}(cnt);
            else if (stat_code == 2) o = (cnt > 1 && run_m2 > {REAL}(0.0)) ? sqrt(run_m2 / {REAL}(cnt - 1)) : {REAL}(0.0);
            else if (stat_code == 3) o = run_min;
            else o = run_max;
        }
        out[p] = o;
        const {REAL} v = vals[p];
        if (isfinite(v)) {
            const {REAL} delta = v - run_mean;
            run_sum += v;
            run_mean += delta / {REAL}(cnt + 1);
            run_m2 += delta * (v - run_mean);
            run_min = v < run_min ? v : run_min;
            run_max = v > run_max ? v : run_max;
            cnt += 1;
        }
    }
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real)
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"expanding_stat_past_{real}")
        return _MODULES_BY_REAL[real]


def expanding_stat_past_only_dev(sorted_vals: Any, group_codes: Any, stat: str, real: str = "double") -> Any:
    """Device array aligned with ``sorted_vals``: the expanding ``stat`` over each entity's strict past, equal to ``_expanding_stat_past_only``.

    ``group_codes`` are the dense per-entity codes aligned with ``sorted_vals`` (already in (entity, time) order). The first row of each
    entity is NaN, as on the host."""
    import cupy as cp

    # Intentional float64: the expanding statistics are value-construction features compared exactly with the host float64 walk
    dtype = cp.float64 if real == "double" else cp.float32
    gc = np.ascontiguousarray(cp.asnumpy(group_codes) if hasattr(group_codes, "get") else np.asarray(group_codes), dtype=np.int64).ravel()
    vals = cp.ascontiguousarray(cp.asarray(sorted_vals, dtype=dtype).ravel())
    n = int(gc.shape[0])
    if n == 0:
        return cp.empty(0, dtype=dtype)
    n_groups = int(gc.max()) + 1
    order = np.argsort(gc, kind="stable")
    counts = np.bincount(gc, minlength=n_groups)
    seg_start = np.zeros(n_groups + 1, dtype=np.int64)
    np.cumsum(counts, out=seg_start[1:])
    order_d = cp.asarray(order)
    grouped_vals = cp.take(vals, order_d)
    grouped_out = cp.empty(n, dtype=dtype)
    threads = threads_for(_kernel(cp, real), n_groups)
    grid = ((n_groups + threads - 1) // threads,)
    _kernel(cp, real)(grid, (threads,), (grouped_vals, cp.asarray(seg_start), np.int32(n_groups), np.int32(STAT_CODE[stat]), grouped_out))
    out = cp.empty(n, dtype=dtype)
    out[order_d] = grouped_out
    return out
