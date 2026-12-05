"""GPU twin of ``_target_encoding_order_stats.global_order_stats``: the all-rows order statistics of ``y`` by fused rank selection.

No sort is run. Each value is mapped to an order-preserving 64-bit key (the bit pattern of the double, sign-folded), and every requested rank
is found by bisection over the key space: one fused kernel per bisection step counts, for all targets at once, the keys at or below each
target (one block per target, grid-stride over the rows, shared-memory reduction). The trimmed mean of ``scipy.stats.trim_mean`` is the
sum of the ranks ``[k, n - k)`` with ``k = int(0.1 n)``: the two boundary keys are selected, then one fused kernel sums the values strictly
between them and the boundary counts give the ties. Linear interpolation for the quantiles matches numpy's default method.

``{REAL}`` is the input value type (``real`` argument, default float64). The keys and the accumulators are float64 (Intentional float64): the
order statistics are compared with the host values at double resolution. Block sizes come from ``threads_for``. Returns a dict of Python
floats, or ``None`` without CUDA.

Device memory: the keys of one target column (a column block of width one) and their sorted copy; the caller's row block bounds n.
"""

from __future__ import annotations

import struct
from typing import Any, Optional, Sequence

import numpy as np

from ._target_encoding_order_stats import ORDER_STATS, _TRIM_FRAC
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void os_to_keys_{REAL}(const {REAL}* __restrict__ y, const long long n, {ACC}* __restrict__ vals, long long* __restrict__ keys)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;
    const {ACC} v = ({ACC})y[idx];
    vals[idx] = v;
    const long long bits = *reinterpret_cast<const long long*>(&v);
    keys[idx] = bits >= 0 ? bits : -(bits & 0x7FFFFFFFFFFFFFFFLL);
}

extern "C" __global__ void os_count_le(const long long* __restrict__ keys, const long long n, const long long* __restrict__ targets, long long* __restrict__ counts)
{
    extern __shared__ long long cs[];
    const int b = blockIdx.x, T = blockDim.x, tid = threadIdx.x;
    const long long t = targets[b];
    long long c = 0;
    for (long long r = tid; r < n; r += T) c += (keys[r] <= t) ? 1 : 0;
    cs[tid] = c;
    __syncthreads();
    for (int st = T / 2; st > 0; st >>= 1) { if (tid < st) cs[tid] += cs[tid + st]; __syncthreads(); }
    if (tid == 0) counts[b] = cs[0];
}

extern "C" __global__ void os_open_sum(const long long* __restrict__ keys, const {ACC}* __restrict__ vals, const long long n,
        const long long lo_key, const long long hi_key, {ACC}* __restrict__ out)
{
    extern __shared__ {ACC} sh[];
    const int T = blockDim.x, tid = threadIdx.x;
    {ACC} s = 0, c = 0;
    for (long long r = tid; r < n; r += T) {
        if (keys[r] > lo_key && keys[r] < hi_key) { s += vals[r]; c += 1; }
    }
    sh[tid] = s;
    sh[T + tid] = c;
    __syncthreads();
    for (int st = T / 2; st > 0; st >>= 1) {
        if (tid < st) { sh[tid] += sh[tid + st]; sh[T + tid] += sh[T + tid + st]; }
        __syncthreads();
    }
    if (tid == 0) { out[0] = sh[0]; out[1] = sh[T]; }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()
_KEY_MIN = -(2**63 - 1)
_KEY_MAX = 2**63 - 1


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


def _block(kernel: Any, work: int) -> int:
    """Block size for a launch over ``work`` items: the occupancy size from ``threads_for``, clamped to 32..1024 and rounded down to a power of two."""
    t = max(32, int(threads_for(kernel, max(1, int(work)))))
    return min(1024, 1 << (t.bit_length() - 1))


def keys_of(cp: Any, y: Any, real: str = "double") -> tuple:
    """Device ``(vals, keys)``: the double values of ``y`` and their order-preserving int64 keys."""
    n = int(y.size)
    # Intentional float64: values are held as exact doubles, the order statistics compare them at double resolution
    vals = cp.empty(n, dtype=cp.float64)
    keys = cp.empty(n, dtype=cp.int64)
    k = _module(cp, real).get_function(f"os_to_keys_{real}")
    t = _block(k, n)
    k(((n + t - 1) // t,), (t,), (y, cp.int64(n), vals, keys))
    return vals, keys


def count_le(cp: Any, keys: Any, n: int, targets: Sequence[int], real: str = "double") -> np.ndarray:
    """Number of keys at or below each target, one fused launch (block per target)."""
    k = _module(cp, real).get_function("os_count_le")
    tg = cp.asarray(np.asarray(list(targets), dtype=np.int64))
    out = cp.empty(len(targets), dtype=cp.int64)
    T = _block(k, n)
    k((len(targets),), (T,), (keys, cp.int64(n), tg, out), shared_mem=8 * T)
    return cp.asnumpy(out)  # type: ignore[no-any-return]


def sorted_keys(cp: Any, keys: Any, n: int) -> Any:
    """The first ``n`` int64 keys sorted on the device; pass the result as ``sorted_keys=`` to :func:`select_keys` to select several rounds from one sort."""
    return cp.sort(keys[:n])


def select_keys(cp: Any, keys: Any, n: int, ranks: Sequence[int], real: str = "double", *, sorted_keys: Any = None) -> list:
    """Key of the 0-based order statistic of each rank: one device sort of the int64 keys (the k-th smallest key is the k-th order statistic, ties included), so the
    bisection over the key space (about 64 full passes, one block per target each) is not run. ``sorted_keys`` reuses a sort made by :func:`sorted_keys`."""
    if n > 0:
        sk = sorted_keys if sorted_keys is not None else cp.sort(keys[:n])
        return [int(sk[int(r)]) for r in ranks]
    return _select_keys_bisect(cp, keys, n, ranks, real)


def _select_keys_bisect(cp: Any, keys: Any, n: int, ranks: Sequence[int], real: str = "double") -> list:
    """Reference: key of the 0-based order statistic of each rank by bisection over the int64 key space (all ranks share each launch)."""
    R = len(ranks)
    lo = [_KEY_MIN] * R
    hi = [_KEY_MAX] * R
    while True:
        active = [i for i in range(R) if lo[i] < hi[i]]
        if not active:
            break
        mids = [(lo[i] + hi[i]) // 2 for i in active]
        counts = count_le(cp, keys, n, mids, real)
        for pos, i in enumerate(active):
            if int(counts[pos]) >= ranks[i] + 1:
                hi[i] = mids[pos]
            else:
                lo[i] = mids[pos] + 1
    return lo


def key_to_double(key: int) -> float:
    """Exact double whose order-preserving key is ``key`` (inverse of the device key map)."""
    k = int(key)
    bits = k if k >= 0 else ((-k) | (1 << 63))
    return struct.unpack("<d", struct.pack("<Q", bits))[0]  # type: ignore[no-any-return]


def global_order_stats_dev(y_arr: Any, stats: Sequence[str], real: str = "double") -> Optional[dict]:
    """Device twin of ``global_order_stats(y_arr, stats)``: the requested stats as Python floats, or ``None`` without CUDA."""
    cp = _cupy()
    if cp is None:
        return None
    wanted = [s for s in stats if s in ORDER_STATS]
    if not wanted:
        return {}
    y = cp.ascontiguousarray(cp.asarray(y_arr, dtype=cp.float64 if real == "double" else cp.float32).ravel())  # Intentional float64: the twin's statistic is compared with the host at double precision
    n = int(y.size)
    if n == 0:
        return {s: 0.0 for s in wanted}
    vals, keys = keys_of(cp, y, real)
    k_trim = int(_TRIM_FRAC * n)
    ranks = _needed_ranks(wanted, n, k_trim)
    kv = select_keys(cp, keys, n, ranks, real)
    val = {r: key_to_double(kk) for r, kk in zip(ranks, kv)}
    g = _assemble_stats(cp, wanted, keys, vals, n, k_trim, dict(zip(ranks, kv)), val, real)
    return {k: (v if np.isfinite(v) else 0.0) for k, v in g.items()}


def _lin_ranks(n: int, q: float) -> tuple:
    """Lower rank, upper rank and interpolation fraction of the linear-method quantile ``q`` of ``n`` values."""
    h = (n - 1) * q
    lo = int(np.floor(h))
    return lo, min(lo + 1, n - 1), h - lo


def _needed_ranks(wanted: Sequence[str], n: int, k_trim: int) -> list:
    """The sorted order-statistic ranks the requested stats read."""
    need = {0, n - 1}
    for stat, q in (("median", 0.5), ("q10", 0.10), ("q90", 0.90)):
        if stat in wanted:
            need.update(_lin_ranks(n, q)[:2])
    if "iqr" in wanted:
        need.update(_lin_ranks(n, 0.10)[:2])
        need.update(_lin_ranks(n, 0.90)[:2])
    if "trimmed_mean" in wanted:
        need.update({k_trim, n - k_trim - 1})
    return sorted(need)


def _assemble_stats(cp: Any, wanted: Sequence[str], keys: Any, vals: Any, n: int, k_trim: int, key_of: dict, val: dict, real: str) -> dict:
    """The requested stats from the selected order statistics ``val``."""

    def quant(q: float) -> float:
        """Linear-method quantile ``q``, interpolated from the selected order statistics of its two neighbouring ranks."""
        lo, hi, frac = _lin_ranks(n, q)
        return val[lo] + frac * (val[hi] - val[lo])  # type: ignore[no-any-return]

    g: dict = {}
    for stat in wanted:
        if stat == "median":
            g[stat] = quant(0.5)
        elif stat == "trimmed_mean":
            g[stat] = _trimmed_mean(cp, keys, vals, n, k_trim, key_of, val, real)
        elif stat == "q10":
            g[stat] = quant(0.10)
        elif stat == "q90":
            g[stat] = quant(0.90)
        elif stat == "iqr":
            g[stat] = quant(0.90) - quant(0.10)
        elif stat == "min":
            g[stat] = val[0]
        elif stat == "max":
            g[stat] = val[n - 1]
    return g


def _trimmed_mean(cp: Any, keys: Any, vals: Any, n: int, k: int, key_of: dict, val: dict, real: str) -> float:
    """Mean of the ranks ``[k, n - k)``: the strictly inner values by one fused sum, the boundary ties by their counts."""
    ka, kb = key_of[k], key_of[n - k - 1]
    a, b = val[k], val[n - k - 1]
    if ka == kb:
        return float(a)
    c = count_le(cp, keys, n, [kb - 1, ka], real)
    count_lt_b, count_le_a = int(c[0]), int(c[1])
    open_sum, _ = _open_sum(cp, keys, vals, n, ka, kb, real)
    total = open_sum + a * (count_le_a - k) + b * (n - k - count_lt_b)
    return float(total / (n - 2 * k))


def _open_sum(cp: Any, keys: Any, vals: Any, n: int, lo_key: int, hi_key: int, real: str) -> tuple:
    """Sum and count of the values whose key lies strictly between ``lo_key`` and ``hi_key``, one fused block."""
    k = _module(cp, real).get_function("os_open_sum")
    # Intentional float64: the sum of the inner values is accumulated in double precision
    out = cp.empty(2, dtype=cp.float64)
    T = _block(k, n)
    k((1,), (T,), (keys, vals, cp.int64(n), cp.int64(lo_key), cp.int64(hi_key), out), shared_mem=16 * T)
    res = cp.asnumpy(out)
    return float(res[0]), float(res[1])


__all__ = ["global_order_stats_dev", "keys_of", "count_le", "select_keys", "key_to_double"]
