"""Multi-core exact quantiles of a large finite column: ``np.quantile(a, qs)`` (linear method), value for value.

``np.quantile`` partitions the column on one core (introselect: 29 ms for 1M rows and 11 quantile points). The kernels here take the same order statistics in two parallel passes over the
column: a histogram of the top 16 bits of the order-preserving integer key of every value, then a gather of the elements of the few bins that hold the wanted ranks, which are selected
inside the (small) bins. The interpolation between the neighbouring order statistics repeats numpy's lerp on those values, so the result equals ``np.quantile``; a one-off comparison with
``np.quantile`` on first use switches the module to numpy when the installed numpy interpolates differently.
"""

from __future__ import annotations

import logging
import threading

import numpy as np
from numba import get_num_threads, njit, prange

from mlframe._numba_parallel_guard import parallel_kernel_entry

logger = logging.getLogger(__name__)

#: Below this many rows numpy's single-core partition is cheaper than waking the thread pool.
_PARALLEL_MIN_N = 200_000
_BINS = 1 << 16
_SELF_CHECK: "dict[str, bool]" = {}
_SELF_CHECK_LOCK = threading.Lock()


@njit(cache=True, nogil=True)
def _plan(hist: np.ndarray, tot: np.ndarray, ks: np.ndarray) -> tuple:
    """Where the ranks ``ks`` live: ``(bin of each rank, rank inside its bin, slot of each wanted bin, start of each wanted bin in the gather buffer, start of each chunk's share of it,
    elements the selections of all ranks walk)``."""
    nchunk = hist.shape[0]
    cum = np.cumsum(tot)
    nk = ks.shape[0]
    binof = np.empty(nk, dtype=np.int64)
    rank_in_bin = np.empty(nk, dtype=np.int64)
    slot = np.full(_BINS, -1, dtype=np.int64)
    ubins = np.empty(nk, dtype=np.int64)
    nb = 0
    for j in range(nk):
        b = np.searchsorted(cum, ks[j], side="right")  # the first bin whose running count exceeds the rank
        binof[j] = b
        rank_in_bin[j] = ks[j] - (cum[b] - tot[b])
        if slot[b] < 0:
            slot[b] = nb
            ubins[nb] = b
            nb += 1
    offs = np.zeros(nb + 1, dtype=np.int64)
    for t in range(nb):
        offs[t + 1] = offs[t] + tot[ubins[t]]
    coff = np.empty((nchunk, nb), dtype=np.int64)
    for t in range(nb):
        run = offs[t]
        for c in range(nchunk):
            coff[c, t] = run
            run += hist[c, ubins[t]]
    work = 0
    for j in range(nk):
        work += tot[binof[j]]
    return binof, rank_in_bin, slot, offs, coff, work


@njit(cache=True, nogil=True)
def _pick(buf: np.ndarray, binof: np.ndarray, rank_in_bin: np.ndarray, slot: np.ndarray, offs: np.ndarray) -> np.ndarray:
    """The value of every rank: the ``rank_in_bin``-th smallest of the gathered elements of its bin."""
    out = np.empty(binof.shape[0], dtype=buf.dtype)
    for j in range(binof.shape[0]):
        t = slot[binof[j]]
        seg = buf[offs[t] : offs[t + 1]]
        out[j] = np.partition(seg, rank_in_bin[j])[rank_in_bin[j]]
    return out


@njit(parallel=True, nogil=True, cache=True)
def _order_stats_f32(a: np.ndarray, ks: np.ndarray, nchunk: int) -> np.ndarray:
    """Values of the ascending, distinct ranks ``ks`` (0-based) of the finite float32 column ``a``."""
    n = a.shape[0]
    bits = a.view(np.uint32)
    step = (n + nchunk - 1) // nchunk
    hist = np.zeros((nchunk, _BINS), dtype=np.int32)
    for c in prange(nchunk):
        for i in range(c * step, min(n, (c + 1) * step)):
            b = bits[i]
            m = np.uint32(0xFFFFFFFF) if (b >> np.uint32(31)) else np.uint32(0x80000000)
            hist[c, (b ^ m) >> np.uint32(16)] += 1
    tot = np.zeros(_BINS, dtype=np.int64)
    for b in prange(_BINS):
        acc = 0
        for c in range(nchunk):
            acc += hist[c, b]
        tot[b] = acc
    binof, rank_in_bin, slot, offs, coff, work = _plan(hist, tot, ks)
    if work > n // 2:  # ties or a concentrated column: the wanted bins hold too much, the caller's numpy partition serves
        return np.empty(0, dtype=a.dtype)
    buf = np.empty(offs[offs.shape[0] - 1], dtype=a.dtype)
    for c in prange(nchunk):
        pos = coff[c].copy()
        for i in range(c * step, min(n, (c + 1) * step)):
            b = bits[i]
            m = np.uint32(0xFFFFFFFF) if (b >> np.uint32(31)) else np.uint32(0x80000000)
            t = slot[(b ^ m) >> np.uint32(16)]
            if t >= 0:
                buf[pos[t]] = a[i]
                pos[t] += 1
    return np.asarray(_pick(buf, binof, rank_in_bin, slot, offs))


@njit(parallel=True, nogil=True, cache=True)
def _order_stats_f64(a: np.ndarray, ks: np.ndarray, nchunk: int) -> np.ndarray:
    """Values of the ascending, distinct ranks ``ks`` (0-based) of the finite double-precision column ``a``."""
    n = a.shape[0]
    bits = a.view(np.uint64)
    step = (n + nchunk - 1) // nchunk
    hist = np.zeros((nchunk, _BINS), dtype=np.int32)
    for c in prange(nchunk):
        for i in range(c * step, min(n, (c + 1) * step)):
            b = bits[i]
            m = np.uint64(0xFFFFFFFFFFFFFFFF) if (b >> np.uint64(63)) else np.uint64(0x8000000000000000)
            hist[c, (b ^ m) >> np.uint64(48)] += 1
    tot = np.zeros(_BINS, dtype=np.int64)
    for b in prange(_BINS):
        acc = 0
        for c in range(nchunk):
            acc += hist[c, b]
        tot[b] = acc
    binof, rank_in_bin, slot, offs, coff, work = _plan(hist, tot, ks)
    if work > n // 2:  # ties or a concentrated column: the wanted bins hold too much, the caller's numpy partition serves
        return np.empty(0, dtype=a.dtype)
    buf = np.empty(offs[offs.shape[0] - 1], dtype=a.dtype)
    for c in prange(nchunk):
        pos = coff[c].copy()
        for i in range(c * step, min(n, (c + 1) * step)):
            b = bits[i]
            m = np.uint64(0xFFFFFFFFFFFFFFFF) if (b >> np.uint64(63)) else np.uint64(0x8000000000000000)
            t = slot[(b ^ m) >> np.uint64(48)]
            if t >= 0:
                buf[pos[t]] = a[i]
                pos[t] += 1
    return np.asarray(_pick(buf, binof, rank_in_bin, slot, offs))


def _linear_quantiles(a: np.ndarray, qs: np.ndarray) -> np.ndarray:
    """``np.quantile(a, qs)`` for a contiguous finite float32 / double-precision column by the parallel order-statistic kernels."""
    n = a.shape[0]
    virtual = (n - 1) * qs
    prev = np.floor(virtual)
    nxt = prev + 1
    above = virtual >= n - 1
    prev[above] = -1
    nxt[above] = -1
    prev = np.where(virtual < 0, 0, prev).astype(np.intp)
    nxt = np.where(virtual < 0, 0, nxt).astype(np.intp)
    ranks = np.unique(np.concatenate([prev % n, nxt % n])).astype(np.int64)  # a rank of -1 is the last order statistic
    kernel = _order_stats_f32 if a.dtype == np.float32 else _order_stats_f64
    with parallel_kernel_entry():
        values = kernel(a, ranks, 2 * get_num_threads())
    if values.shape[0] != ranks.shape[0]:
        return np.asarray(np.quantile(a, qs))
    lookup = dict(zip(ranks.tolist(), values))
    previous = np.array([lookup[int(i) % n] for i in prev], dtype=a.dtype)
    following = np.array([lookup[int(i) % n] for i in nxt], dtype=a.dtype)
    gamma = virtual - prev
    diff = following - previous
    out = previous + diff * gamma
    late = gamma >= 0.5
    out[late] = (following - diff * (1 - gamma))[late]
    return np.asarray(out)


def _self_check(dtype: np.dtype) -> bool:
    """Whether the kernels reproduce ``np.quantile`` here for ``dtype`` (checked once per dtype on a fixed column with ties)."""
    key = np.dtype(dtype).str
    with _SELF_CHECK_LOCK:
        if key not in _SELF_CHECK:
            rng = np.random.default_rng(12345)
            probe = np.round(rng.standard_normal(40_000) * 50).astype(dtype)
            qs = np.linspace(0.0, 1.0, 11)
            try:
                ok = bool(np.array_equal(_linear_quantiles(probe, qs), np.quantile(probe, qs)))
            except Exception as exc:  # numba build problem: numpy serves
                logger.warning("fast quantile kernels unavailable for %s (%s: %s); numpy serves", key, type(exc).__name__, exc)
                ok = False
            if not ok:
                logger.warning("fast quantile kernels differ from np.quantile for %s on this numpy; numpy serves", key)
            _SELF_CHECK[key] = ok  # audit-exempt: sentinel_cached_as_answer -- a kernel that failed to build here would fail again, and each try costs a compile
        return _SELF_CHECK[key]


def finite_quantile(a: np.ndarray, qs: np.ndarray) -> np.ndarray:
    """``np.quantile(a, qs)`` of an all-finite 1-D column, multi-core for a large float32 / double-precision column (same values), numpy otherwise."""
    a = np.asarray(a)
    # Intentional float64: the quantile points are taken in double precision, as np.quantile does
    qs = np.asarray(qs, dtype=np.float64)
    # Intentional float64: the quantile points are taken in double precision, as np.quantile does
    if a.ndim != 1 or a.size < _PARALLEL_MIN_N or a.dtype not in (np.float32, np.float64) or qs.ndim != 1 or not _self_check(a.dtype):
        return np.asarray(np.quantile(a, qs))
    return _linear_quantiles(np.ascontiguousarray(a), qs)
