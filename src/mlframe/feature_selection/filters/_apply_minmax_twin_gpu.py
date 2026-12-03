"""GPU twin of ``hermite_fe._minmax_replay._apply_minmax_njit``: the fitted min-max (-1, 1) replay ``2 * (x - lo) / span - 1``, with the optional
symmetric clip, in one elementwise launch.

Kernel ``apply_minmax_dev``: one thread per value, the host's operation order kept (``2 * (x - lo)``, then ``/ span``, then ``- 1``), so the device
equals the host to the last bit on IEEE hardware. The output is float64 by the host contract (the replayed coefficients and outputs are kept at
double), so the ``{REAL}`` placeholder is double here and the marker below records it. Block size from ``threads_for``. Returns ``None`` without a usable
CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for

_SRC = r"""
extern "C" __global__ void apply_minmax_dev(const {REAL}* __restrict__ x, const long long n, const {REAL} lo, const {REAL} span,
        const int has_clip, const {REAL} clip_val, {REAL}* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    {REAL} z = 2 * (x[i] - lo) / span - 1;
    if (has_clip) {
        if (z > clip_val) z = clip_val;
        else if (z < -clip_val) z = -clip_val;
    }
    out[i] = z;
}
"""

_MODULES: dict = {}


def _kernel(cp: Any) -> Any:
    """The elementwise kernel, compiled once for double precision."""
    if "minmax" not in _MODULES:
        # Intentional float64: the host replay returns float64 and the clip bound is compared at that precision
        _MODULES["minmax"] = cp.RawModule(code=_SRC.replace("{REAL}", "double"), options=("--std=c++14",)).get_function("apply_minmax_dev")
    return _MODULES["minmax"]


def apply_minmax_dev(x: np.ndarray, lo: float, span: float, has_clip: bool, clip_val: float) -> "np.ndarray | None":
    """Device twin of ``_apply_minmax_njit``: the float64 replay of ``x``, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    # Intentional float64: the host contract returns float64 values
    host = np.ascontiguousarray(np.asarray(x).ravel(), dtype=np.float64)
    n = host.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    kern = _kernel(cp)
    out = cp.empty(n, dtype=cp.float64)
    t = threads_for(kern, n)
    kern(((n + t - 1) // t,), (t,), (cp.asarray(host), cp.int64(n), cp.float64(lo), cp.float64(span), cp.int32(int(bool(has_clip))), cp.float64(clip_val), out))
    return out.get()
