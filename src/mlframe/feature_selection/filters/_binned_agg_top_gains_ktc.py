"""Kernel-tuning entry of the permutation loop of ``linear_usability_keeps`` (per draw, the max over the candidates of the mean fold gain under the draw's argsort of uniform cell keys):
numpy host loop against the device twin ``top_gains_dev``, swept in every placement. The key is the number of draws of the sweep's fixed (seeded, cached) pair; a call is keyed by the draw count
that carries its work (:func:`equivalent_sweep_draws`: draws x candidates x cells against the sweep's candidates and cells).
"""

from __future__ import annotations


import logging
from typing import Any
import numpy as np
import pandas as pd
from numba import njit, prange

from mlframe._numba_parallel_guard import parallel_kernel_entry
from mlframe.utils.log_throttle import log_throttle

from ._binned_agg_linear_usability import _mean_gains_by_cell, _pair_state
from ._binned_agg_linear_usability_host_work_twin_gpu import top_gains_dev as _dev_fn
from ._ktc_entry import column_entry
import threading

logger = logging.getLogger(__name__)
_SWEEP_ROWS = [500, 4_000, 32_000]
_SWEEP_CELLS = 24
_SWEEP_CANDS = 6
_STATE: dict = {}
_CACHE_LOCK = threading.RLock()


def _sweep_state() -> tuple:
    """``(prep, sums, means)`` of a seeded pair: 3000 rows, 3 classes, ``_SWEEP_CELLS`` cells, ``_SWEEP_CANDS`` candidate cell-mean vectors."""
    with _CACHE_LOCK:
        if not _STATE:
            rng = np.random.default_rng(0)
            n = 3000
            X = pd.DataFrame({"g": rng.standard_normal(n), "a": rng.standard_normal(n)}, copy=False)
            st = _pair_state(X, ["g", "a"], rng.integers(0, 3, n), rng.integers(0, _SWEEP_CELLS, n), "ktc_sweep")
            _STATE["v"] = (st["prep"], st["sums"], rng.standard_normal((_SWEEP_CANDS, st["n_cells"])), st["n_cells"])
        return _STATE["v"]  # type: ignore[no-any-return]


def _host_numpy(uniforms, prep, sums, means):
    """The numpy reference of the permutation loop (per-draw argsort, ``_mean_gains_by_cell`` per candidate): the oracle of the tests."""
    order = np.argsort(np.asarray(uniforms), axis=1)
    return np.max([_mean_gains_by_cell(prep, sums, np.asarray(m)[order]) for m in means], axis=0)


@njit(cache=True, nogil=True)
def _candidate_sums(cv, cnt, sb, sy, u, cy, cc):
    """Per fold, the squares ``cc`` (D-free), cross sums ``u`` with the base columns and ``cy`` with the class indicators of the cell-valued candidate ``cv``."""
    K, NC = cnt.shape
    for k in range(K):
        s2 = 0.0
        for c in range(NC):
            s2 += cv[c] * cv[c] * cnt[k, c]
        cc[k] = s2
        for p in range(u.shape[1]):
            a = 0.0
            for c in range(NC):
                a += sb[k, c, p] * cv[c]
            u[k, p] = a
        for j in range(cy.shape[1]):
            a = 0.0
            for c in range(NC):
                a += sy[k, c, j] * cv[c]
            cy[k, j] = a


@njit(cache=True, nogil=True)
def _fold_gain(k, u, cy, cc, cc_sum, a_inv, b_train, a_inv_b, gram, rhs, yy, sst, sse_base, w, u_tr, cy_tr, beta_c, beta_b):
    """The out-of-fold gain of fold ``k``: the Schur-complement solve of the bordered training normal equations (``_gains_from_sums`` for one fold and one candidate)."""
    K, P, J = rhs.shape[0], rhs.shape[1], rhs.shape[2]
    cc_tr = cc_sum - cc[k]
    for p in range(P):
        t = 0.0
        for kk in range(K):
            t += u[kk, p]
        u_tr[p] = t - u[k, p]
    for j in range(J):
        t = 0.0
        for kk in range(K):
            t += cy[kk, j]
        cy_tr[j] = t - cy[k, j]
    dot = 0.0
    for p in range(P):
        t = 0.0
        for q in range(P):
            t += a_inv[k, p, q] * u_tr[q]
        w[p] = t
        dot += u_tr[p] * t
    schur = cc_tr - dot
    usable = schur > 1e-12 * max(cc_tr, 1e-300)
    for j in range(J):
        t = 0.0
        for p in range(P):
            t += w[p] * b_train[k, p, j]
        beta_c[j] = (cy_tr[j] - t) / schur if usable else 0.0
    explained = 0.0
    quad = 0.0
    cross = 0.0
    bb = 0.0
    for j in range(J):
        bb += beta_c[j] * beta_c[j]
        explained += beta_c[j] * cy[k, j]
        for p in range(P):
            beta_b[p, j] = a_inv_b[k, p, j] - w[p] * beta_c[j]
        for p in range(P):
            explained += beta_b[p, j] * rhs[k, p, j]
            cross += beta_b[p, j] * u[k, p] * beta_c[j]
            for q in range(P):
                quad += beta_b[p, j] * gram[k, p, q] * beta_b[q, j]
    quad += 2.0 * cross + cc[k] * bb
    return (sse_base[k] - (yy[k] - 2.0 * explained + quad)) / sst[k] if sst[k] > 0 else 0.0


@njit(cache=True, nogil=True, parallel=True)
def _top_gains_njit(uniforms, means, cnt, sb, sy, a_inv, b_train, a_inv_b, gram, rhs, yy, sst, sse_base):
    """Per draw, the max over the candidates of the fold-mean gain of the candidate whose cell values are permuted by the draw's argsort, parallel over draws."""
    D, NC = uniforms.shape
    M = means.shape[0]
    K, P, J = rhs.shape[0], rhs.shape[1], rhs.shape[2]
    out = np.empty(D)
    for d in prange(D):
        order = np.argsort(uniforms[d])
        cv = np.empty(NC)
        u = np.empty((K, P))
        cy = np.empty((K, J))
        cc = np.empty(K)
        w, u_tr, cy_tr, beta_c, beta_b = np.empty(P), np.empty(P), np.empty(J), np.empty(J), np.empty((P, J))
        best = -np.inf
        for m in range(M):
            for c in range(NC):
                cv[c] = means[m, order[c]]
            _candidate_sums(cv, cnt, sb, sy, u, cy, cc)
            cc_sum = cc.sum()
            gain_sum = 0.0
            for k in range(K):
                gain_sum += _fold_gain(k, u, cy, cc, cc_sum, a_inv, b_train, a_inv_b, gram, rhs, yy, sst, sse_base, w, u_tr, cy_tr, beta_c, beta_b)
            best = max(best, gain_sum / K)
        out[d] = best
    return out


def _host(uniforms, prep=None, sums=None, means=None):
    """Per-draw maximum over the candidates of the mean fold gain, by the parallel njit loop (the sweep state when no state is given)."""
    if prep is None:
        prep, sums, means, _ = _sweep_state()
    f = np.float64  # Intentional float64: the gains are compared with a host-statistic threshold
    return _top_gains_njit(
        np.ascontiguousarray(uniforms, dtype=f), np.ascontiguousarray(means, dtype=f), np.ascontiguousarray(sums["count"], dtype=f), np.ascontiguousarray(sums["base"], dtype=f),
        np.ascontiguousarray(sums["Y"], dtype=f), np.ascontiguousarray(prep["a_inv"], dtype=f), np.ascontiguousarray(prep["b_train"], dtype=f), np.ascontiguousarray(prep["a_inv_b"], dtype=f),
        np.ascontiguousarray(prep["gram"], dtype=f), np.ascontiguousarray(prep["rhs"], dtype=f), np.ascontiguousarray(prep["yy"], dtype=f), np.ascontiguousarray(prep["sst"], dtype=f),
        np.ascontiguousarray(prep["sse_base"], dtype=f),
    )


def _dev(uniforms, prep=None, sums=None, means=None):
    """The device per-draw maxima (None when the device cannot take the shape)."""
    if prep is None:
        prep, sums, means, _ = _sweep_state()
    u = uniforms.get() if hasattr(uniforms, "get") else uniforms
    return _dev_fn(prep, sums, np.asarray(means), np.asarray(u))


def _sweep_inputs(dims: dict) -> tuple:
    """Uniform draws ``(draws, cells)`` (fixed seed)."""
    return (np.random.default_rng(1).random((int(dims["n_samples"]), _sweep_state()[3])),)


_SPEC, _auto = column_entry(__name__, "binned_agg_top_gains_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-9, salt=3)


def equivalent_sweep_draws(n_draws: int, n_cands: int, n_cells: int) -> int:
    """The draw count of the sweep's pair (``_SWEEP_CANDS`` candidates over ``_SWEEP_CELLS`` cells) that carries the work of ``n_draws`` draws of ``n_cands`` candidates over ``n_cells`` cells.

    Both sides do a fold-gain evaluation per (draw, candidate) whose cost grows with the cells, so the work is ``draws x candidates x cells``. The cache is keyed by the sweep's draw count alone, and the
    caller asks in batches of 500 draws: keyed by the batch, every call landed in the host region (500 draws of the sweep's 6 candidates), and a pair with a few hundred candidates ran the host loop for
    seconds with the device idle.
    """
    work = int(n_draws) * max(1, int(n_cands)) * max(1, int(n_cells))
    return max(1, -(-work // (_SWEEP_CANDS * _SWEEP_CELLS)))


def top_gains_auto(uniforms: np.ndarray, prep: dict, sums: dict, means: Any) -> np.ndarray:
    """Per-draw candidate maxima of the mean fold gain on the side the cache picks for the work of the call (:func:`equivalent_sweep_draws`); the host answers when the device declines or fails."""
    u = np.asarray(uniforms)
    m = np.asarray(means)
    if _SPEC is not None and u.ndim == 2:
        try:
            if str(_SPEC.choose(n_samples=equivalent_sweep_draws(u.shape[0], m.shape[0] if m.ndim >= 1 else 1, u.shape[1]))) == "device":
                dev = _dev(u, prep, sums, m)
                if dev is not None:
                    return np.asarray(dev.get() if hasattr(dev, "get") else dev)
        except Exception as exc:  # the cache is optional; the host answer stands, visible once at warning level
            log_throttle(logger, "binned_agg_top_gains.device_failed", logging.WARNING, "binned_agg_top_gains: the device route failed or the tuning-cache choice raised (%s: %s); the host kernel answers", type(exc).__name__, exc)
    with parallel_kernel_entry():
        return np.asarray(_host(u, prep, sums, m))


__all__ = ["_SPEC", "_SWEEP_ROWS", "equivalent_sweep_draws", "top_gains_auto"]
