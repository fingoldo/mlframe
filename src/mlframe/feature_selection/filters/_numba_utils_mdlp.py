"""Shared MDLP ``@njit`` kernels: the supervised edges of a sorted column and the held-out-validated cut search, hosted here so the kernel-tuning-cache modules import them from the numba-utils family."""

from __future__ import annotations


from typing import Any
import numpy as np
from numba import njit

from ._internals import _entropy_from_counts_njit
from ._numba_utils_cross_module import _compact_labels
from .supervised_binning import _mdlp_best_split_inc_njit as _best_split


@njit(cache=True, nogil=True)
def _supervised_edges_sorted(xsrt: np.ndarray, cuts: np.ndarray, q_fallback: np.ndarray, q_refine: np.ndarray) -> np.ndarray:
    """:func:`_supervised_edges` for a column given by its SORTED values: the bin sizes of the cuts are differences of insertion positions in ``xsrt`` (a value belongs to bin ``b`` when
    exactly ``b`` cuts are <= it, so bin ``b`` holds the values from ``cuts[b-1]`` up to, not including, ``cuts[b]``), so no per-row binary search is run. Same edges.
    """
    if cuts.shape[0] == 0:
        return q_fallback
    n = xsrt.shape[0]
    k = cuts.shape[0]
    cmax = 0
    prev = 0
    for b in range(k + 1):
        if b < k:
            lo = 0
            hi = n
            c = cuts[b]
            while lo < hi:
                mid = (lo + hi) // 2
                if xsrt[mid] < c:
                    lo = mid + 1
                else:
                    hi = mid
            pos = lo
        else:
            pos = n
        if pos - prev > cmax:
            cmax = pos - prev
        prev = pos
    if cmax <= (1.0 - 1.0 / (2.0 * 5)) * n:
        return cuts
    if q_refine.shape[0] == 0:
        return cuts
    merged = np.concatenate((cuts, q_refine))
    merged.sort()
    out = np.empty(merged.shape[0], dtype=np.float64)  # Intentional float64: bin-edge / cut vector, compared against values at full precision
    m = 0
    for i in range(merged.shape[0]):
        if m == 0 or merged[i] != out[m - 1]:
            out[m] = merged[i]
            m += 1
    return out[:m]


@njit(cache=True, nogil=True)
def oos_dedupe_presorted_njit(x: np.ndarray, y: np.ndarray, order_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distinct ``(x, y)`` pairs in ``(x, y)`` order, read off the ascending order ``order_row`` of ``x``: one pass, with the labels of a run of tied values sorted and de-duplicated on their own."""
    n = x.shape[0]
    xd = np.empty(n, dtype=np.float64)  # Intentional float64: MDLP cut search at the production binning width (cut points must match supervised_binning)
    yd = np.empty(n, dtype=y.dtype)
    m = 0
    i = 0
    while i < n:
        xv = x[order_row[i]]
        j = i + 1
        while j < n and x[order_row[j]] == xv:
            j += 1
        if j - i == 1:
            xd[m] = xv
            yd[m] = y[order_row[i]]
            m += 1
        else:
            ys = np.empty(j - i, dtype=y.dtype)
            for t in range(j - i):
                ys[t] = y[order_row[i + t]]
            ys.sort()
            for t in range(ys.shape[0]):
                if t == 0 or ys[t] != ys[t - 1]:
                    xd[m] = xv
                    yd[m] = ys[t]
                    m += 1
        i = j
    return xd[:m], yd[:m]


@njit(cache=True, nogil=True)
def oos_mdlp_cuts_presorted_njit(
    x: np.ndarray, y: np.ndarray, order_row: np.ndarray, n_classes_total: int, min_split: int, max_depth: int, tol: float, val_min: int, holdout_frac: float
) -> np.ndarray:
    """``oos_mdlp_cuts_njit`` on a column whose ascending order ``order_row`` is known: the distinct pairs come out already sorted (:func:`oos_dedupe_presorted_njit`) and the train rows are the
    sorted rows outside the holdout, so nothing is sorted per split. The split is a uniform random holdout of the sorted pairs drawn with the same generator calls as ``oos_mdlp_cuts_njit``.
    """
    xd, yd = oos_dedupe_presorted_njit(x, y, order_row)
    n = xd.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)  # Intentional float64: bin-edge / cut vector, compared against values at full precision
    perm = np.arange(n)
    for i in range(n - 1, 0, -1):
        j = np.random.randint(0, i + 1)
        t = perm[i]
        perm[i] = perm[j]
        perm[j] = t
    n_hold = int(np.rint(holdout_frac * n))
    if n_hold < 1:
        n_hold = 1
    if n_hold > n:
        n_hold = n
    hold_idx = perm[:n_hold]
    is_hold = np.zeros(n, dtype=np.bool_)
    for h in range(n_hold):
        is_hold[hold_idx[h]] = True
    xt = np.empty(n - n_hold, dtype=np.float64)  # Intentional float64: MDLP cut search at the production binning width (cut points must match supervised_binning)
    yt = np.empty(n - n_hold, dtype=yd.dtype)
    m = 0
    for i in range(n):
        if not is_hold[i]:
            xt[m] = xd[i]
            yt[m] = yd[i]
            m += 1
    cuts: np.ndarray = oos_cuts_from_split_njit(xt, yt, xd[hold_idx], yd[hold_idx], n_classes_total, min_split, max_depth, tol, val_min)
    return cuts


@njit(cache=True, nogil=True)
def _oos_holdout_gain(xh: np.ndarray, yh: np.ndarray, best_split: float, nc: int, val_min: int):
    """Mirror of ``_holdout_gain``: the train-node cut ``best_split`` re-scored on the holdout rows whose label the node saw (``yh >= 0``).
    Returns ``(gain, n_l, n_r)``; ``gain`` is -1.0 when either side has fewer than ``val_min`` holdout rows."""
    cnt_l = np.zeros(nc, dtype=np.int64)
    cnt_r = np.zeros(nc, dtype=np.int64)
    n_l = 0
    n_r = 0
    for i in range(xh.shape[0]):
        c = yh[i]
        if c < 0:
            continue
        if xh[i] <= best_split:
            cnt_l[c] += 1
            n_l += 1
        else:
            cnt_r[c] += 1
            n_r += 1
    n = n_l + n_r
    if n == 0:
        return -1.0, 0, 0
    if n_l < val_min or n_r < val_min:
        return -1.0, n_l, n_r
    cnt_t = cnt_l + cnt_r
    h_full = _entropy_from_counts_njit(cnt_t, n)
    h_left = _entropy_from_counts_njit(cnt_l, n_l)
    h_right = _entropy_from_counts_njit(cnt_r, n_r)
    h_split = (n_l * h_left + n_r * h_right) / n
    return h_full - h_split, n_l, n_r


@njit(cache=True, nogil=True)
def holdout_perm_njit(n: int, holdout_frac: float) -> Any:
    """The holdout split of ``oos_mdlp_cuts_njit``: a Fisher-Yates permutation of ``n`` rows drawn with numba's generator (the caller seeds it), and the holdout size
    ``n_hold`` (at least one row, at most ``n``). The holdout rows are ``perm[:n_hold]``; the train rows are ``perm[n_hold:]``."""
    perm = np.arange(n)
    for i in range(n - 1, 0, -1):
        j = np.random.randint(0, i + 1)
        t = perm[i]
        perm[i] = perm[j]
        perm[j] = t
    n_hold = int(np.rint(holdout_frac * n))
    if n_hold < 1:
        n_hold = 1
    if n_hold > n:
        n_hold = n
    return perm, n_hold


@njit(cache=True, nogil=True)
def oos_cuts_from_split_njit(
    xt_in: np.ndarray, yt_in: np.ndarray, xh_in: np.ndarray, yh_in: np.ndarray, n_classes_total: int, min_split: int, max_depth: int, tol: float, val_min: int
) -> np.ndarray:
    """The held-out recursion on an explicit split: ``xt_in`` sorted ascending with aligned ``yt_in``, holdout ``xh_in``/``yh_in``."""
    xt = np.ascontiguousarray(xt_in)
    yt = np.ascontiguousarray(yt_in)
    xh = np.ascontiguousarray(xh_in)
    yh = np.ascontiguousarray(yh_in)
    n = xt.shape[0] + xh.shape[0]
    nh = xh.shape[0]
    max_nodes = 2 * n + 4
    st_ts = np.empty(max_nodes, dtype=np.int64)
    st_te = np.empty(max_nodes, dtype=np.int64)
    st_hs = np.empty(max_nodes, dtype=np.int64)
    st_he = np.empty(max_nodes, dtype=np.int64)
    st_d = np.empty(max_nodes, dtype=np.int64)
    out = np.empty(n, dtype=np.float64)  # Intentional float64: MDLP cut search at the production binning width (cut points must match supervised_binning)
    n_out = 0
    rank = np.full(n_classes_total, -1, dtype=np.int64)
    yh_c = np.empty(nh, dtype=np.int64)
    st_ts[0] = 0
    st_te[0] = xt.shape[0]
    st_hs[0] = 0
    st_he[0] = nh
    st_d[0] = 0
    top = 1
    while top > 0:
        top -= 1
        ts = st_ts[top]
        te = st_te[top]
        hs = st_hs[top]
        he = st_he[top]
        depth = st_d[top]
        n_node = te - ts
        if n_node < 2 * min_split or depth >= max_depth:
            continue
        yc, nc = _compact_labels(yt[ts:te], n_classes_total)
        if nc <= 1:
            continue
        bi, bg, _h, _nl, _nr = _best_split(xt[ts:te], yc, nc, min_split)
        if bi < 0 or bg <= 0.0:
            continue
        bs = 0.5 * (xt[ts + bi] + xt[ts + bi + 1])
        # Holdout labels in the node's class space; labels the node never saw become -1 and are dropped by the gain.
        for c in range(n_classes_total):
            rank[c] = -1
        k = 0
        for i in range(ts, te):
            c = yt[i]
            if rank[c] < 0:
                rank[c] = 0
        for c in range(n_classes_total):
            if rank[c] >= 0:
                rank[c] = k
                k += 1
        for h in range(hs, he):
            c = yh[h]
            yh_c[h] = rank[c] if (c >= 0 and c < n_classes_total) else -1
        oos_gain, oos_nl, oos_nr = _oos_holdout_gain(xh[hs:he], yh_c[hs:he], bs, nc, val_min)
        if oos_gain <= 0.0:
            continue
        n_oos = oos_nl + oos_nr
        df = nc - 1
        null_mean = df / (2.0 * n_oos) if (df > 0 and n_oos > 0) else 0.0
        if oos_gain <= null_mean or oos_gain < tol * bg:
            continue
        out[n_out] = bs
        n_out += 1
        left = bi + 1
        # Holdout rows go to the child by the same cut (x <= bs): partition the holdout segment in place (its statistics are counts only).
        a = hs
        b = he - 1
        while a <= b:
            if xh[a] <= bs:
                a += 1
            else:
                tx = xh[a]
                xh[a] = xh[b]
                xh[b] = tx
                ty = yh[a]
                yh[a] = yh[b]
                yh[b] = ty
                ty2 = yh_c[a]
                yh_c[a] = yh_c[b]
                yh_c[b] = ty2
                b -= 1
        hl = a
        st_ts[top] = ts
        st_te[top] = ts + left
        st_hs[top] = hs
        st_he[top] = hl
        st_d[top] = depth + 1
        top += 1
        st_ts[top] = ts + left
        st_te[top] = te
        st_hs[top] = hl
        st_he[top] = he
        st_d[top] = depth + 1
        top += 1
    res: np.ndarray = out[:n_out].copy()
    res.sort()
    return res
