"""GPU twin of ``_wavelet_basis_fe._x_codes``: the integer codes of a continuous column for the joint-MI admission gate.

The host keeps the distinct values as their ranks when the column has at most ``nbins`` distinct values (``searchsorted`` left), and
otherwise bins by the ``nbins - 1`` interior linear quantiles (``np.digitize``, right open). The distinct values and the quantile edges come
from the fused rank selection of ``_target_encoding_order_stats_twin_gpu`` (keys and one device sort of the keys), and one fused kernel counts, for
each element, the edges below it (strict for the rank codes, at or below for the digitize codes).

``{REAL}`` is the value type (``real`` argument, default float64); the edges and accumulators are ``{ACC}`` (Intentional float64: the
quantile edges are interpolated at double resolution, as the host does). Block size from ``threads_for``. Returns an int64 device array, or
``None`` without CUDA.

Device memory: one column per call (a column block of width one) with the vectors of the same length that the kernel needs, so the footprint is the row count of the call times a few words and does not depend on how many columns the caller scores; the caller's row block bounds it.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._target_encoding_order_stats_twin_gpu import count_le, key_to_double, keys_of, select_keys, sorted_keys
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void xcodes_count_{REAL}(const {REAL}* __restrict__ x, const long long n, const {ACC}* __restrict__ edges,
        const int m, const int strict, long long* __restrict__ out)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;
    const {ACC} v = ({ACC})x[idx];
    long long c = 0;
    for (int j = 0; j < m; ++j) c += (strict ? (edges[j] < v) : (edges[j] <= v)) ? 1 : 0;
    out[idx] = c;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _cupy() -> Any:
    """Return the cupy module when a CUDA device is visible, else None."""
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        return cp
    except Exception as exc:
        logger.debug("_cupy: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def _module(cp: Any, real: str) -> Any:
    """Compile the fused source once per value type and cache the RawModule in _MODULES."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            _MODULES[real] = cp.RawModule(code=src, options=("--std=c++14",))
        return _MODULES[real]


def x_codes_dev(v: Any, nbins: int = 10, real: str = "double") -> Optional[Any]:
    """Device twin of ``_x_codes(v, nbins)``: integer bin codes as a device array, or ``None`` without CUDA."""
    cp = _cupy()
    if cp is None:
        return None
    # Intentional float64: the value type is float64 by default, matching the host binning
    x = cp.ascontiguousarray(cp.asarray(v, dtype=cp.float64 if real == "double" else cp.float32).ravel())
    n = int(x.size)
    if n == 0:
        return cp.empty(0, dtype=cp.int64)
    _, keys = keys_of(cp, x, real)

    distinct: list = []
    rank = 0
    sk = sorted_keys(cp, keys, n)  # one sort serves every round of the distinct-value walk
    while len(distinct) <= nbins and rank < n:
        key = select_keys(cp, keys, n, [rank], real, sorted_keys=sk)[0]
        distinct.append(key)
        c = int(count_le(cp, keys, n, [key], real)[0])
        rank = c
        if c >= n:
            break

    kern = _module(cp, real).get_function(f"xcodes_count_{real}")
    if len(distinct) <= nbins:
        edges_vals = [key_to_double(k) for k in distinct]
        strict = 1
    else:
        qs = np.linspace(0.0, 1.0, nbins + 1)[1:-1]
        ranks_needed: set[int] = set()
        spans = []
        for q in qs:
            h = (n - 1) * float(q)
            lo = int(np.floor(h))
            hi = min(lo + 1, n - 1)
            spans.append((lo, hi, h - lo))
            ranks_needed.update((lo, hi))
        ranks = sorted(ranks_needed)
        kv = dict(zip(ranks, select_keys(cp, keys, n, ranks, real, sorted_keys=sk)))
        vals = {r: key_to_double(kv[r]) for r in ranks}
        edges_vals = [vals[lo] + frac * (vals[hi] - vals[lo]) for lo, hi, frac in spans]
        strict = 0
    # Intentional float64: edges are held as exact doubles for the comparison
    edges = cp.asarray(np.asarray(edges_vals, dtype=np.float64))
    out = cp.empty(n, dtype=cp.int64)
    t = max(32, int(threads_for(kern, n)))
    t = min(1024, 1 << (t.bit_length() - 1))
    kern(((n + t - 1) // t,), (t,), (x, cp.int64(n), edges, cp.int32(len(edges_vals)), cp.int32(strict), out))
    return out


__all__ = ["x_codes_dev"]
