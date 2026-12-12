"""Kernel-tuning entries of the group-distance statistics of ``_group_distance_fe``: the KL divergence of every group's bin counts from the global histogram (key: the number of groups) and
the Wasserstein-1 distance of every group to the sorted global column (key: the row count). Host njit loops against the device twins, swept in every placement.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ._group_distance_fe_twin_gpu import kl_from_bin_counts_dev as _kl_dev_fn
from ._group_distance_fe_twin_gpu import wasserstein1_groups_dev as _w1_dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_KL_SWEEP_ROWS = [1_000, 10_000, 100_000]
_KL_SWEEP_BINS = 64
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_W1_SWEEP_ROWS = [100_000, 1_000_000, 4_000_000]
_W1_SWEEP_GROUPS = 200
_KL_EPS = 1e-9


@njit(cache=True, nogil=True, parallel=True)
def _kl_rows_njit(counts, hist, eps):
    """``KL(P_g || P_global)`` of every row ``g`` of the ``(G, B)`` count matrix, Laplace-smoothed by ``eps``, parallel over groups."""
    G, B = counts.shape
    out = np.empty(G)
    sq = 0.0
    for b in range(B):
        sq += hist[b] + eps
    for g in prange(G):
        sp = 0.0
        for b in range(B):
            sp += counts[g, b] + eps
        kl = 0.0
        for b in range(B):
            p = (counts[g, b] + eps) / sp
            q = (hist[b] + eps) / sq
            kl += p * np.log(p / q)
        out[g] = kl
    return out


def _kl_host(g_counts: np.ndarray, global_hist: np.ndarray) -> np.ndarray:
    """``(G,)`` KL divergences of the ``(G, B)`` group counts by the parallel njit loop."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    f = np.float64  # Intentional float64: KL divergence statistic input
    with parallel_kernel_entry():
        return _kl_rows_njit(np.ascontiguousarray(g_counts, dtype=f), np.ascontiguousarray(global_hist, dtype=f), _KL_EPS)  # type: ignore[no-any-return]


def _kl_dev(g_counts, global_hist):
    """The device KL divergences of the ``(G, B)`` group counts (None when the device cannot take them)."""
    return _kl_dev_fn(g_counts, global_hist)


def _kl_sweep_inputs(dims: dict) -> tuple:
    """``(G, 64)`` group bin counts drawn around a global histogram, and that histogram (fixed seed)."""
    rng = np.random.default_rng(0)
    G = int(dims["n_samples"])
    hist = rng.integers(10, 1000, _KL_SWEEP_BINS).astype(np.int64)
    counts = rng.poisson(hist / 20.0, size=(G, _KL_SWEEP_BINS)).astype(np.int64)
    return counts, hist


_KL_SPEC, _kl_auto = column_entry(__name__, "group_kl_backend", _kl_host, _kl_dev, _kl_sweep_inputs, _KL_SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def kl_from_bin_counts_auto(g_counts: np.ndarray, global_hist: np.ndarray) -> np.ndarray:
    """``(G,)`` KL divergences of the ``(G, B)`` group bin counts from ``global_hist`` on the side the cache picks for ``G``."""
    return np.asarray(_kl_auto(g_counts, global_hist), dtype=np.float64)  # Intentional float64: statistic output


def _w1_host(x, gid, n_groups, global_sorted, order=None):
    """``(n_groups,)`` Wasserstein-1 distances of the groups of ``x`` to ``global_sorted`` by the parallel njit merge (``order``: ascending order of the finite values)."""
    from ._group_distance_fe import _wasserstein1_all_groups

    x = np.asarray(x)
    if order is None:
        fin = np.flatnonzero(np.isfinite(x))
        order = fin[np.argsort(x[fin], kind="stable")]
    return _wasserstein1_all_groups(x, np.asarray(order), np.asarray(gid), int(n_groups), np.asarray(global_sorted))


def _w1_dev(x, gid, n_groups, global_sorted, order=None):
    """The device Wasserstein-1 distances of the groups; non-finite rows are dropped on the device (None when the device cannot take them)."""
    import cupy as cp

    xd = cp.asarray(x)
    keep = cp.isfinite(xd)
    return _w1_dev_fn(xd[keep], cp.asarray(gid)[keep], int(n_groups), global_sorted)


def _w1_sweep_inputs(dims: dict) -> tuple:
    """A column, its ``_W1_SWEEP_GROUPS`` shifted groups, the sorted global column and the ascending order of the column (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    gid = rng.integers(0, _W1_SWEEP_GROUPS, n).astype(np.int64)
    x = rng.standard_normal(n) + 0.01 * gid
    return x, gid, _W1_SWEEP_GROUPS, np.sort(x), np.argsort(x, kind="stable")


_W1_SPEC, _w1_auto = column_entry(__name__, "group_wasserstein1_backend", _w1_host, _w1_dev, _w1_sweep_inputs, _W1_SWEEP_ROWS, rtol=1e-9, atol=1e-9, salt=1)


def wasserstein1_groups_auto(x: np.ndarray, gid: np.ndarray, n_groups: int, global_sorted: np.ndarray, order: np.ndarray) -> np.ndarray:
    """``(n_groups,)`` Wasserstein-1 distances of the groups of ``x`` (``order``: ascending order of its finite values) on the side the cache picks for the row count."""
    return np.asarray(_w1_auto(x, gid, int(n_groups), global_sorted, order), dtype=np.float64)  # Intentional float64: statistic output


__all__ = ["_KL_SPEC", "_KL_SWEEP_ROWS", "_W1_SPEC", "_W1_SWEEP_ROWS", "kl_from_bin_counts_auto", "wasserstein1_groups_auto"]
