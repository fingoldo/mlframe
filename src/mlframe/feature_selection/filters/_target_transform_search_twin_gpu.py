"""GPU twin of ``_target_transform_search._mutual_information``: the plug-in MI (nats) of two integer code vectors.

The host function bins the pair into a joint histogram with ``np.bincount`` and reads the MI off the normalised table. The twin counts the
pairs in one fused launch (one thread per row, ``atomicAdd`` into the ``(ka, kb)`` joint table) and reduces the table on the device with the
same formula, so the value matches the host within rounding. Type-generic source: ``{REAL}`` is the count and probability type, one compiled
module per type.
"""

from __future__ import annotations

from typing import Any

from pyutilz.performance.gpu_hw_launch import block_size_for
import threading

_SRC = r"""
extern "C" __global__ void mi_joint_{REAL}(
        const long long* __restrict__ a, const long long* __restrict__ b, const long long n, const long long kb,
        {REAL}* __restrict__ joint)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    atomicAdd(&joint[a[i] * kb + b[i]], ({REAL})1.0);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The joint-count kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real)
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"mi_joint_{real}")
        return _MODULES_BY_REAL[real]


def _mutual_information_dev(a: Any, b: Any, real: str = "double") -> float:
    """Plug-in MI (nats) of two integer code vectors ``a`` and ``b``, equal to ``_target_transform_search._mutual_information(a, b)``.

    The counts are exact in ``real`` up to 2**24 rows (float) or 2**53 rows (double); the reduction runs on the device."""
    import cupy as cp

    # Intentional float64: the joint table and the MI reduction stay in double; the float module serves the float32 criterion
    dtype = cp.float64 if real == "double" else cp.float32
    a_d = cp.ascontiguousarray(cp.asarray(a, dtype=cp.int64).ravel())
    b_d = cp.ascontiguousarray(cp.asarray(b, dtype=cp.int64).ravel())
    n = int(a_d.shape[0])
    ka = int(a_d.max()) + 1 if n else 1
    kb = int(b_d.max()) + 1 if n else 1
    joint = cp.zeros(ka * kb, dtype=dtype)
    if n == 0:
        return 0.0
    threads = block_size_for(_kernel(cp, real), work_items=n)  # from the device, not a literal
    grid = ((n + threads - 1) // threads,)
    _kernel(cp, real)(grid, (threads,), (a_d, b_d, cp.int64(n), cp.int64(kb), joint))
    joint = joint.reshape(ka, kb)
    joint /= joint.sum()
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    m = joint > 0
    return float((joint[m] * cp.log(joint[m] / (pa @ pb)[m])).sum())
