"""GPU twin of ``_synergy_detector._two_way_margins``: the (a, b), (a, t) and (b, t) margins of a flat ``ka x kb x kt`` count table.

One fused kernel covers the three margins by index range, one thread per output cell: each ``(a, b)`` cell sums over ``t``, each ``(a, t)``
cell over ``b`` and each ``(b, t)`` cell over ``a``, so every output is written by a single thread with a fixed summation order (no atomics,
deterministic). The table index is ``(a * kb + b) * kt + t`` as on the host.

``{REAL}`` is the table value type (``real`` argument, default double); the margins are accumulated in ``{ACC}``, double (Intentional
double: the margins feed the deviance and the iterative fit, which is compared at double resolution). Block size from ``threads_for``.
Returns ``(nab, nat, nbt)`` as host numpy arrays, or ``None`` without CUDA.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void two_way_margins_{REAL}(const {REAL}* __restrict__ tab, const int ka, const int kb, const int kt,
        {ACC}* __restrict__ nab, {ACC}* __restrict__ nat, {ACC}* __restrict__ nbt)
{
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    const int n_ab = ka * kb, n_at = ka * kt, n_bt = kb * kt;
    if (idx < n_ab) {
        const int a = idx / kb, b = idx % kb;
        {ACC} s = 0;
        for (int t = 0; t < kt; ++t) s += ({ACC})tab[(a * kb + b) * kt + t];
        nab[idx] = s;
    } else if (idx < n_ab + n_at) {
        const int q = idx - n_ab;
        const int a = q / kt, t = q % kt;
        {ACC} s = 0;
        for (int b = 0; b < kb; ++b) s += ({ACC})tab[(a * kb + b) * kt + t];
        nat[q] = s;
    } else if (idx < n_ab + n_at + n_bt) {
        const int q = idx - n_ab - n_at;
        const int b = q / kt, t = q % kt;
        {ACC} s = 0;
        for (int a = 0; a < ka; ++a) s += ({ACC})tab[(a * kb + b) * kt + t];
        nbt[q] = s;
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _cupy() -> Any:
    """Return the ``cupy`` module when it imports and reports at least one CUDA device, otherwise None."""
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        return cp
    except Exception as exc:
        logger.debug("_cupy: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def _module(cp: Any, real: str) -> Any:
    """Compile and cache the CUDA raw module for the value type ``real``, substituting ``{REAL}`` and ``{ACC}`` into the source."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            _MODULES[real] = cp.RawModule(code=src, options=("--std=c++14",))
        return _MODULES[real]


def two_way_margins_dev(tab: Any, ka: int, kb: int, kt: int, real: str = "double") -> Optional[tuple]:
    """Device twin of ``_two_way_margins(tab, ka, kb, kt)``: ``(nab, nat, nbt)`` as host arrays of shape ``(ka, kb)``, ``(ka, kt)``, ``(kb, kt)``, or ``None`` without CUDA."""
    cp = _cupy()
    if cp is None:
        return None
    # Intentional float64: the table is read as double, the margins are accumulated in double precision
    tb = cp.ascontiguousarray(cp.asarray(tab, dtype=cp.float64 if real == "double" else cp.float32).ravel())
    if int(tb.size) != ka * kb * kt:
        raise ValueError("table size must be ka * kb * kt")
    nab = cp.zeros((ka, kb), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    nat = cp.zeros((ka, kt), dtype=cp.float64)
    nbt = cp.zeros((kb, kt), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    total = ka * kb + ka * kt + kb * kt
    kern = _module(cp, real).get_function(f"two_way_margins_{real}")
    t = max(32, int(threads_for(kern, max(1, total))))
    t = min(1024, 1 << (t.bit_length() - 1))
    kern(((total + t - 1) // t,), (t,), (tb, np.int32(ka), np.int32(kb), np.int32(kt), nab.ravel(), nat.ravel(), nbt.ravel()))
    return cp.asnumpy(nab), cp.asnumpy(nat), cp.asnumpy(nbt)


__all__ = ["two_way_margins_dev"]
