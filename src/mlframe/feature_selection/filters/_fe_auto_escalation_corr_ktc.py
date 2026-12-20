"""Kernel-tuning entry of the duplicate-operand check of the FE auto-escalation (|Spearman| of each operand pair over its jointly finite rows): the host loop of stable double argsorts
against the batched device twin, swept in every placement. The key is the row count of a pair; ``duplicate_operand_rank_corr_auto`` takes every pair of the call at once.
"""

from __future__ import annotations

import logging

from typing import Sequence

import numpy as np
from numba import njit, prange

from ._fe_auto_escalation_corr_twin_gpu import duplicate_operand_rank_corr_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
logger = logging.getLogger(__name__)


_SWEEP_ROWS = [5_000, 20_000, 100_000]
_PAIRS = 6


def _sweep_inputs(dims: dict) -> tuple:
    """Six operand pairs as an (n, 12) matrix: columns (2i, 2i+1) are a pair, half of them near copies (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    cols = []
    for i in range(_PAIRS):
        a = rng.standard_normal(n)
        cols += [a, a + (0.05 if i % 2 else 1.0) * rng.standard_normal(n)]
    return (np.stack(cols, axis=1),)


def _host_pairs_numpy(pairs: Sequence[tuple]) -> np.ndarray:
    """The host |Spearman| (ordinal ranks of a stable double argsort) per jointly finite pair; NaN where a side is constant (the ordinal ranks of its ties are no evidence). The reference of the njit form."""
    out = np.full(len(pairs), np.nan)
    for i, (a, b) in enumerate(pairs):
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 2 or np.ptp(a[ok]) == 0.0 or np.ptp(b[ok]) == 0.0:
            continue
        ra = np.argsort(np.argsort(a[ok], kind="stable"), kind="stable").astype(np.float64)  # Intentional float64: rank statistic
        rb = np.argsort(np.argsort(b[ok], kind="stable"), kind="stable").astype(np.float64)  # Intentional float64: rank statistic
        if float(np.std(ra)) > 0.0 and float(np.std(rb)) > 0.0:
            out[i] = abs(float(np.corrcoef(ra, rb)[0, 1]))
    return out


@njit(cache=True, nogil=True)
def _ordinal_ranks(v):
    """Ranks ``0 .. m-1`` by a stable sort (the double argsort of the numpy form: one argsort and a scatter)."""
    order = np.argsort(v, kind="mergesort")
    r = np.empty(v.shape[0])
    for k in range(order.shape[0]):
        r[order[k]] = k
    return r


@njit(cache=True, nogil=True, parallel=True)
def _rank_corr_njit(A, B):
    """``|corr(rank(a), rank(b))|`` for the columns of ``A`` and ``B`` on their jointly finite rows (ordinal ranks), NaN for fewer than two rows or a constant side; parallel over pairs."""
    n, P = A.shape
    out = np.full(P, np.nan)
    for j in prange(P):
        m = 0
        for i in range(n):
            if np.isfinite(A[i, j]) and np.isfinite(B[i, j]):
                m += 1
        if m < 2:
            continue
        a = np.empty(m)
        b = np.empty(m)
        k = 0
        for i in range(n):
            if np.isfinite(A[i, j]) and np.isfinite(B[i, j]):
                a[k] = A[i, j]
                b[k] = B[i, j]
                k += 1
        if a.min() == a.max() or b.min() == b.max():
            continue  # a constant side carries no rank evidence: NaN, as the device twin gives, not the ordinal ranks of its ties
        ra = _ordinal_ranks(a)
        rb = _ordinal_ranks(b)
        mean = 0.5 * (m - 1)  # the ranks are a permutation of 0 .. m-1, so both means are equal
        saa = 0.0
        sab = 0.0
        for i in range(m):
            da = ra[i] - mean
            saa += da * da
            sab += da * (rb[i] - mean)
        out[j] = abs(sab / saa)  # the two rank variances are equal too: sbb == saa
    return out


def _host_pairs(pairs: Sequence[tuple]) -> np.ndarray:
    """The host |Spearman| per jointly finite pair: the parallel njit form for pairs of one length, the numpy loop otherwise."""
    if len(pairs) and len({len(a) for a, _ in pairs} | {len(b) for _, b in pairs}) == 1:
        f = np.float64  # Intentional float64: rank statistic
        return _rank_corr_njit(np.ascontiguousarray(np.stack([np.asarray(a, dtype=f) for a, _ in pairs], axis=1)), np.ascontiguousarray(np.stack([np.asarray(b, dtype=f) for _, b in pairs], axis=1)))  # type: ignore[no-any-return]
    return _host_pairs_numpy(pairs)


def _host(m):
    """The host values of the pairs held in the columns of ``m``."""
    m = np.asarray(m)
    return _host_pairs([(m[:, 2 * i], m[:, 2 * i + 1]) for i in range(m.shape[1] // 2)])


def _dev(m):
    """The device values of the pairs held in the columns of ``m`` (None without a device)."""
    return _dev_fn([(m[:, 2 * i], m[:, 2 * i + 1]) for i in range(int(m.shape[1]) // 2)])


_SPEC, _auto = column_entry(__name__, "duplicate_operand_rank_corr_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-3, atol=1e-3, salt=2)


def duplicate_operand_rank_corr_auto(pairs: Sequence[tuple]) -> np.ndarray:
    """``|corr(rank(a[ok]), rank(b[ok]))|`` per ``(a, b)`` on the side the cache picks for the pair length (NaN where a side is constant)."""
    if _SPEC is not None and len(pairs):
        try:
            if str(_SPEC.choose(n_samples=int(max(len(a) for a, _ in pairs)))) == "device":
                dev = _dev_fn(list(pairs))
                if dev is not None:
                    return np.asarray(dev, dtype=np.float64)  # Intentional float64: the sweep compares host and device at double precision, so the result vector is double
        except Exception as exc:  # the cache is optional: the host loop stands
            logger.debug("device cache unavailable (%s: %s); the host loop stands", type(exc).__name__, exc)
    return _host_pairs(list(pairs))


__all__ = ["_SPEC", "_SWEEP_ROWS", "duplicate_operand_rank_corr_auto"]
