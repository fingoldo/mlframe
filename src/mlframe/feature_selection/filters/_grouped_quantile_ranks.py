"""Percentile rank within a group: the sorted linear quantiles, the nogil rank kernel and its numpy twin, and the CDF position of a value in a sorted group.

Carved out of ``_grouped_quantile_fe`` (which re-exports every name here) to keep that module under the line budget.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence

import numpy as np
from numba import njit, prange
from mlframe._numba_parallel_guard import parallel_kernel_entry
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

from ._numba_utils_shared import _member_pct_ranks_njit  # the kernel lives with the shared numba helpers; re-exported here for the callers of this module


class RankIndexed(Protocol):
    """Values readable by rank with a length ``size``: a sorted array, or a stand-in that holds only the order statistics a quantile reads."""

    size: int

    def __getitem__(self, rank: int) -> Any:
        """The value of rank ``rank``."""


def _sorted_linear_quantiles(sv: "np.ndarray | RankIndexed", qs: Sequence[float]) -> np.ndarray:
    """``np.quantile(x, qs)`` (linear method, double precision result) computed from ``sv = np.sort(x)``: the same virtual index and the same lerp as numpy's
    ``_quantile``, so the values equal numpy's bit for bit (checked on 6000 random arrays, in single and double precision, with ties)."""
    n = sv.size
    # Intentional float64: np.quantile returns double precision and these values equal it bit for bit
    out = np.empty(len(qs), dtype=np.float64)
    for k, q in enumerate(qs):
        v = q * (n - 1)
        lo = int(np.floor(v))
        hi = min(lo + 1, n - 1)
        t = v - lo
        a = sv[lo]
        b = sv[hi]
        diff = float(b - a)  # the difference in the value type, then the interpolation in double: a float32 scalar times a Python float would stay float32
        r = float(a) + diff * t
        if t >= 0.5:
            r = float(b) - diff * (1 - t)
        out[k] = r
    return out


def _member_pct_ranks(order: np.ndarray, sv: np.ndarray, vals: np.ndarray, finite: np.ndarray) -> np.ndarray:
    """:func:`_pct_rank_in_sorted` of the group's own values ``vals`` against ``sv = vals[finite][order]``, from the sort permutation: a member's left and right insertion ranks are the start and end of its run of
    equal values (ties get the average rank), so no search is needed. A non-finite value is ranked by the search, as before (NaN and +inf at the end, -inf at the start).
    """
    m = sv.size
    ranks = np.empty(m, dtype=np.float64)  # Intentional float64: rank positions, as the searchsorted midpoint is formed
    if m:
        _member_pct_ranks_njit(np.ascontiguousarray(order, dtype=np.int64), np.ascontiguousarray(sv), ranks)
    out = np.empty(vals.shape, dtype=np.float64)  # Intentional float64: rank positions, as the searchsorted midpoint is formed
    out[finite] = ranks
    if not finite.all():
        out[~finite] = _pct_rank_in_sorted(sv, vals[~finite])
    return out


def _member_pct_ranks_numpy(order: np.ndarray, sv: np.ndarray, vals: np.ndarray, finite: np.ndarray) -> np.ndarray:
    """The numpy twin of :func:`_member_pct_ranks`, kept as the reference the equality test compares the kernel against."""
    m = sv.size
    starts = np.flatnonzero(np.concatenate(([True], sv[1:] != sv[:-1])))
    counts = np.diff(np.concatenate((starts, [m])))
    lo = np.repeat(starts, counts)
    hi = np.repeat(starts + counts, counts)
    ranks = np.empty(m, dtype=np.float64)  # Intentional float64: rank positions, as the searchsorted midpoint is formed
    ranks[order] = (lo + hi) / (2.0 * m)
    out = np.empty(vals.shape, dtype=np.float64)  # Intentional float64: rank positions, as the searchsorted midpoint is formed
    out[finite] = ranks
    if not finite.all():
        out[~finite] = _pct_rank_in_sorted(sv, vals[~finite])
    return out


@njit(cache=True, nogil=True, parallel=True)
def _pct_rank_njit(sv, x):
    """Midpoint of the left and right insertion ranks of every ``x`` in the ascending ``sv``, over ``m``; a NaN query gives 0.5."""
    m = sv.shape[0]
    out = np.empty(x.shape[0])
    for i in prange(x.shape[0]):
        v = x[i]
        if np.isnan(v):
            out[i] = 0.5
            continue
        lo = 0
        hi = m
        while lo < hi:
            mid = (lo + hi) >> 1
            if sv[mid] < v:
                lo = mid + 1
            else:
                hi = mid
        r = lo
        hi2 = m
        while r < hi2:
            mid = (r + hi2) >> 1
            if sv[mid] <= v:
                r = mid + 1
            else:
                hi2 = mid
        out[i] = (lo + r) / (2.0 * m)
    return out


def _pct_rank_in_sorted(sorted_vals: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Empirical CDF position of each ``x`` in ``sorted_vals`` - the fraction of group values ``<= x`` via the midpoint of the left / right insertion ranks (ties get
    their average rank, matching ``rank(pct=True)`` semantics). Returns values in ``[0, 1]``; an empty reference and a NaN query yield 0.5 (neutral).
    """
    m = sorted_vals.size
    if m == 0:
        return np.full(x.shape, 0.5, dtype=_crit_np_dtype())
    with parallel_kernel_entry():
        ranks = _pct_rank_njit(np.ascontiguousarray(sorted_vals, dtype=np.float64), np.ascontiguousarray(x, dtype=np.float64).ravel())  # Intentional float64: ranks of double keys
    return ranks.reshape(x.shape)  # type: ignore[no-any-return]
