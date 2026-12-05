"""GPU twin of ``_relative_uplift.relative_uplift_array``: ``engineered_mi / baseline_mi`` elementwise, NaN where the baseline is not finite or not positive.

One fused launch over the replicate: each thread reads one engineered value and one baseline, and writes the ratio or NaN. The output is in the
criterion dtype, as the host returns it. Returns None when no CUDA device is available, so the host path stays.

Type-generic source: ``{REAL}`` is the criterion dtype of the values and of the output; there is no accumulation, so no ``{ACC}``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._fe_usability_signal import _crit_np_dtype
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void rel_uplift_{REAL}(const {REAL}* __restrict__ e, const {REAL}* __restrict__ b, {REAL}* __restrict__ out, const long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const {REAL} bi = b[i];
    const {REAL} nan_v = ({REAL})__longlong_as_double(0x7FF8000000000000LL);
    out[i] = (isfinite(bi) && bi > ({REAL})0) ? e[i] / bi : nan_v;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            _MODULES_BY_REAL[real] = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",)).get_function(f"rel_uplift_{real}")
        return _MODULES_BY_REAL[real]


def _cupy_or_none() -> Any:
    """The cupy module when a CUDA device is present, else None."""
    try:
        import cupy as cp

        return cp if cp.cuda.runtime.getDeviceCount() > 0 else None
    except Exception as exc:
        logger.debug("_cupy_or_none: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def relative_uplift_array_gpu(engineered_mi: Any, baseline_mi: Any) -> "np.ndarray | None":
    """Device form of ``relative_uplift_array``; the host array of the same length and criterion dtype, or None without a CUDA device."""
    cp = _cupy_or_none()
    if cp is None:
        return None
    dtype = _crit_np_dtype()
    real = "float" if dtype == np.float32 else "double"
    e = cp.ascontiguousarray(cp.asarray(engineered_mi, dtype=dtype).ravel())
    b = cp.ascontiguousarray(cp.asarray(baseline_mi, dtype=dtype).ravel())
    n = int(e.size)
    out = cp.empty(n, dtype=dtype)
    if n == 0:
        return out.get()  # type: ignore[no-any-return]
    k = _kernel(cp, real)
    threads = threads_for(k, n)
    k(((n + threads - 1) // threads,), (threads,), (e, b, out, np.int64(n)))
    return out.get()  # type: ignore[no-any-return]


__all__ = ["relative_uplift_array_gpu"]
