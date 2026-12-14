"""Device twin of the per-node permutation test of the honest bycol MDLP search, with a counter-hash draw in place of the serial LCG.

Step (a) of the bycol twin. The node test of ``_mdlp_permutation_batch_njit`` shuffles the labels with ``shuffle_labels_into`` (xorshift64, seeded
``base_seed + p``), which is a sequential generator: a draw cannot be taken by a thread without the previous ones. Here every draw is a pure
function of a counter: the node key is ``splitmix64(splitmix64(seed) + node_id * GOLDEN)``, the permutation key of permutation ``p`` is
``splitmix64(node_key + p * GOLDEN)``, and the Fisher-Yates step at position ``i`` (from ``n - 1`` down to ``1``) swaps with
``j = ((splitmix64(perm_key + i * GOLDEN) >> 32) * (i + 1)) >> 32``. One thread owns one permutation, so the draws are independent of the schedule.

The statistic of each permutation is the MDLP best-split gain of ``_mdlp_best_split_inc_njit`` over the sorted column (the labels move, the
sorted values do not), in ``{ACC}`` (double: the gain is compared with a threshold). The node is accepted when fewer than
``n_permutations - q_idx`` null gains reach the observed gain, the decision of ``_mdlp_permutation_batch_njit``.

``node_id`` is the caller's node identity (for example ``(depth << 32) | split_index``); ``perm_gains_hashed_ref`` and ``accept_split_hashed_ref``
are the host references with the same draws. Kernels: ``perm_gain_hashed``. Returns ``None`` without a usable CUDA device or for more than 16 classes.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_MAX_CLASSES = 16
# A null gain within this relative tolerance of the observed gain counts as reaching it: device and host gains differ by rounding, so an exact tie must not flip.
TIE_TOL = 1e-12

_SRC = r"""
__device__ unsigned long long splitmix64(unsigned long long z)
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ {ACC} xlogx(long long k)
{
    return k > 0 ? ({ACC})k * log(({ACC})k) : ({ACC})0;
}

// One thread per permutation: the labels are shuffled in its scratch row, then the MDLP best-split gain is scanned over the sorted column.
// The gain is -1 when the node has no split (fewer than 2 * min_split rows, or a single class), as the host kernel returns.
// coalescing-ok: one thread per permutation walks its own label row, every fetched byte is used; the x gain read is per-column and shared by all threads
extern "C" __global__ void perm_gain_hashed(const {REAL}* __restrict__ x, const int* __restrict__ y, const long long n, const int K,
                                            const unsigned long long node_key, const long long n_perm, const long long min_split,
                                            int* __restrict__ lab, {ACC}* __restrict__ gains)
{
    const long long p = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (p >= n_perm) return;
    int* L = lab + p * n;
    for (long long i = 0; i < n; ++i) L[i] = y[i];
    const unsigned long long pk = splitmix64(node_key + (unsigned long long)p * 0x9E3779B97F4A7C15ULL);
    for (long long i = n - 1; i > 0; --i) {
        const unsigned long long h = splitmix64(pk + (unsigned long long)i * 0x9E3779B97F4A7C15ULL);
        const long long j = (long long)(((h >> 32) * (unsigned long long)(i + 1)) >> 32);
        const int t = L[i];
        L[i] = L[j];
        L[j] = t;
    }
    if (n < 2 * min_split) { gains[p] = ({ACC})-1; return; }
    long long ct[16], cl[16], cr[16];
    for (int k = 0; k < K; ++k) ct[k] = 0;
    for (long long i = 0; i < n; ++i) ct[L[i]] += 1;
    {ACC} s_tot = 0;
    for (int k = 0; k < K; ++k) s_tot += xlogx(ct[k]);
    const {ACC} n_f = ({ACC})n;
    const {ACC} h_full = (xlogx(n) - s_tot) / n_f;
    if (h_full <= ({ACC})0) { gains[p] = ({ACC})-1; return; }
    for (int k = 0; k < K; ++k) { cl[k] = 0; cr[k] = ct[k]; }
    {ACC} s_l = 0, s_r = s_tot;
    {ACC} best = ({ACC})-1e300;
    for (long long i = 0; i < n - 1; ++i) {
        const int yi = L[i];
        const long long c_l = cl[yi], c_r = cr[yi];
        s_l += xlogx(c_l + 1) - xlogx(c_l);
        s_r += xlogx(c_r - 1) - xlogx(c_r);
        cl[yi] = c_l + 1;
        cr[yi] = c_r - 1;
        const long long n_l = i + 1, n_r = n - n_l;
        if (n_l < min_split || n_r < min_split) continue;
        if (L[i] == L[i + 1]) continue;
        if (x[i] == x[i + 1]) continue;
        const {ACC} h_split = (xlogx(n_l) - s_l + xlogx(n_r) - s_r) / n_f;
        const {ACC} g = h_full - h_split;
        if (g > best) best = g;
    }
    gains[p] = best;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _mods(cp: Any) -> dict:
    """The kernels compiled once: x is double and the statistic is double (the gain is compared with the order statistic of the null)."""
    with _CACHE_LOCK:
        if "f64" not in _MODULES:
            # Intentional float64: the gain is compared with the (1 - alpha) order statistic of the null gains at full precision
            src = _SRC.replace("{REAL}", "double").replace("{ACC}", "double")
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES["f64"] = {"perm_gain_hashed": mod.get_function("perm_gain_hashed")}
        return _MODULES["f64"]  # type: ignore[no-any-return]


def _splitmix64(z: int) -> int:
    """splitmix64 finaliser on a Python int (the host side of the counter draws)."""
    z = (z + _GOLDEN) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def node_key(seed: int, node_id: int) -> int:
    """The per-node key: ``splitmix64(splitmix64(seed) + node_id * GOLDEN)``, a 64-bit integer."""
    base = _splitmix64(int(seed) & _MASK64)
    return _splitmix64((base + (int(node_id) & _MASK64) * _GOLDEN) & _MASK64)


def perm_labels_hashed_ref(y: np.ndarray, n_permutations: int, seed: int, node_id: int) -> np.ndarray:
    """Host reference of the draws: row ``p`` is ``y`` read through the counter-hash Fisher-Yates of permutation ``p`` (the same arithmetic as the kernel)."""
    n = y.shape[0]
    nk = node_key(seed, node_id)
    out = np.empty((n_permutations, n), dtype=np.int32)
    for p in range(n_permutations):
        lab = np.asarray(y, dtype=np.int32).copy()
        pk = _splitmix64((nk + p * _GOLDEN) & _MASK64)
        for i in range(n - 1, 0, -1):
            h = _splitmix64((pk + i * _GOLDEN) & _MASK64)
            j = ((h >> 32) * (i + 1)) >> 32
            lab[i], lab[j] = lab[j], lab[i]
        out[p] = lab
    return out


def perm_gains_hashed_ref(x: np.ndarray, y: np.ndarray, n_classes: int, min_split: int, n_permutations: int, seed: int, node_id: int) -> np.ndarray:
    """Host reference of the null gains: the MDLP best-split gain of each hashed permutation of ``y`` over the sorted ``x`` (``x`` must be sorted)."""
    from .supervised_binning import _mdlp_best_split_inc_njit

    labels = perm_labels_hashed_ref(y, n_permutations, seed, node_id)
    xs = np.ascontiguousarray(x, dtype=np.float64)  # Intentional float64: host reference gain at the production width
    gains = np.empty(n_permutations, dtype=np.float64)  # Intentional float64: null gain vector
    for p in range(n_permutations):
        _, g, _, _, _ = _mdlp_best_split_inc_njit(xs, labels[p].astype(np.int64), n_classes, min_split)
        gains[p] = g
    return gains


def _order_statistic_index(n_permutations: int, alpha: float) -> int:
    """Index of the ``(1 - alpha)`` order statistic, as ``_mdlp_permutation_batch_njit``."""
    q_idx = min(math.ceil((1.0 - alpha) * n_permutations) - 1, n_permutations - 1)
    return max(0, q_idx)


def accept_decision(gains: np.ndarray, gain: float, alpha: float) -> bool:
    """The node decision on the null gains: accepted when at most ``B - 1 - q_idx`` draws reach the observed gain (the ``_mdlp_permutation_batch_njit`` rule)."""
    max_reach = gains.shape[0] - 1 - _order_statistic_index(gains.shape[0], alpha)
    return bool(int(np.count_nonzero(gains >= gain - TIE_TOL * max(1.0, abs(gain)))) <= max_reach)


def accept_split_hashed_ref(x: np.ndarray, y: np.ndarray, n_classes: int, gain: float, min_split: int, n_permutations: int, seed: int, node_id: int, alpha: float) -> bool:
    """Host reference of the accept decision with the hashed draws."""
    return accept_decision(perm_gains_hashed_ref(x, y, n_classes, min_split, n_permutations, seed, node_id), gain, alpha)


def perm_gains_hashed_dev(x: np.ndarray, y: np.ndarray, n_classes: int, min_split: int, n_permutations: int, seed: int, node_id: int) -> "np.ndarray | None":
    """Device null gains (one thread per permutation), on the host as ``double``; ``None`` without a usable device or above 16 classes."""
    if gpu_globally_disabled() or not cuda_available_for_run() or n_classes > _MAX_CLASSES:
        return None
    try:
        import cupy as cp
    except Exception as exc:
        logger.debug("perm_gains_hashed_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    n = int(x.shape[0])
    d_x = cp.asarray(np.ascontiguousarray(x, dtype=np.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
    d_y = cp.asarray(np.ascontiguousarray(y, dtype=np.int32))
    lab = cp.empty(n_permutations * n, dtype=cp.int32)
    gains = cp.empty(n_permutations, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kern = _mods(cp)["perm_gain_hashed"]
    t = threads_for(kern, n_permutations)
    kern(((n_permutations + t - 1) // t,), (t,), (d_x, d_y, np.int64(n), np.int32(n_classes), np.uint64(node_key(seed, node_id)),
                                                  np.int64(n_permutations), np.int64(min_split), lab, gains))
    return cp.asnumpy(gains)  # type: ignore[no-any-return]


def accept_split_hashed_dev(x: np.ndarray, y: np.ndarray, n_classes: int, gain: float, min_split: int, n_permutations: int, seed: int, node_id: int,
                            alpha: float) -> "bool | None":
    """Device accept decision of one node: the null gains are computed on the device and the count of draws reaching ``gain`` is a device reduction."""
    if gpu_globally_disabled() or not cuda_available_for_run() or n_classes > _MAX_CLASSES:
        return None
    import cupy as cp

    n = int(x.shape[0])
    d_x = cp.asarray(np.ascontiguousarray(x, dtype=np.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
    d_y = cp.asarray(np.ascontiguousarray(y, dtype=np.int32))
    lab = cp.empty(n_permutations * n, dtype=cp.int32)
    gains = cp.empty(n_permutations, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kern = _mods(cp)["perm_gain_hashed"]
    t = threads_for(kern, n_permutations)
    kern(((n_permutations + t - 1) // t,), (t,), (d_x, d_y, np.int64(n), np.int32(n_classes), np.uint64(node_key(seed, node_id)),
                                                  np.int64(n_permutations), np.int64(min_split), lab, gains))
    max_reach = n_permutations - 1 - _order_statistic_index(n_permutations, alpha)
    reach = int((gains >= float(gain) - TIE_TOL * max(1.0, abs(float(gain)))).sum())
    return reach <= max_reach


__all__ = [
    "accept_decision",
    "accept_split_hashed_dev",
    "accept_split_hashed_ref",
    "node_key",
    "perm_gains_hashed_dev",
    "perm_gains_hashed_ref",
    "perm_labels_hashed_ref",
]
