"""GPU twin of ``_pair_operand_arrays.pair_operand_arrays``: the ``(pair_a, pair_b)`` operands of every ``i < j`` pair over ``k_vars``, in
``itertools.combinations`` order, in one fused launch.

One thread per pair index ``m``: it finds its row ``i`` by a binary search over the row start offsets of the upper triangle, takes ``j = i + 1 +
(m - start_i)``, and writes ``k_vars[i]`` and ``k_vars[j]``. The indices are exact integers. Returns None when no CUDA device is available, so the
host path stays.

The kernel is integer-only, so it has no ``{REAL}`` placeholder; the index type is ``long long`` on both sides.

Device memory: the pairs are produced in row blocks of ``_BLOCK_PAIRS`` pairs (a block of pair indices at a time, copied to the host result) so the device holds two int64 vectors of one block, never the whole k (k - 1) / 2 triangle.

Criterion dtype: none, the kernel is integer-only (no float operand, so no ``crit_float_dtype`` choice applies).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void pair_operands(const {XT}* __restrict__ kv, const long long k, {XT}* __restrict__ pa, {XT}* __restrict__ pb, const long long m_total, const long long m_off)
{
    const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= m_total) return;
    const long long m = m_off + q;  // the pair index in the whole triangle; the outputs hold one block of pairs
    // start of row i in the upper triangle: S(i) = i*k - i*(i+1)/2; find the largest i with S(i) <= m
    long long lo = 0, hi = k - 2;
    while (lo < hi) {
        const long long mid = (lo + hi + 1) / 2;
        const long long s_mid = mid * k - mid * (mid + 1) / 2;
        if (s_mid <= m) lo = mid; else hi = mid - 1;
    }
    const long long i = lo;
    const long long s_i = i * k - i * (i + 1) / 2;
    const long long j = i + 1 + (m - s_i);
    pa[q] = kv[i];
    pb[q] = kv[j];
}
"""

_BLOCK_PAIRS = 1 << 22  # pairs per launch: two int64 vectors of 32 MiB each
_MODULE: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The fused kernel, compiled once per process."""
    with _CACHE_LOCK:
        if "k" not in _MODULE:
            _MODULE["k"] = cp.RawModule(code=_SRC.replace("{XT}", "long long"), options=("--std=c++14",)).get_function("pair_operands")
        return _MODULE["k"]


def _cupy_or_none() -> Any:
    """The cupy module when a CUDA device is present, else None."""
    try:
        import cupy as cp

        return cp if cp.cuda.runtime.getDeviceCount() > 0 else None
    except Exception as exc:
        logger.debug("_cupy_or_none: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def pair_operand_arrays_gpu(k_vars: Any) -> "tuple[np.ndarray, np.ndarray] | None":
    """Device form of ``pair_operand_arrays(k_vars)``: the two int64 host arrays of length ``C(k, 2)``, or None without a CUDA device."""
    cp = _cupy_or_none()
    if cp is None:
        return None
    kd = cp.asarray(k_vars, dtype=cp.int64).ravel()
    k = int(kd.shape[0])
    m_total = k * (k - 1) // 2
    if m_total == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    out_a = np.empty(m_total, dtype=np.int64)
    out_b = np.empty(m_total, dtype=np.int64)
    k_fn = _kernel(cp)
    width = min(m_total, _BLOCK_PAIRS)
    pa = cp.empty(width, dtype=cp.int64)
    pb = cp.empty(width, dtype=cp.int64)
    threads = threads_for(k_fn, width)
    for m0 in range(0, m_total, width):
        cnt = min(width, m_total - m0)
        k_fn(((cnt + threads - 1) // threads,), (threads,), (kd, np.int64(k), pa, pb, np.int64(cnt), np.int64(m0)))
        pa[:cnt].get(out=out_a[m0 : m0 + cnt])
        pb[:cnt].get(out=out_b[m0 : m0 + cnt])
    return out_a, out_b


__all__ = ["pair_operand_arrays_gpu"]
