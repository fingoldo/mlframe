"""Rank-binned plug-in MI of bootstrap resamples without gathering or re-sorting the resample.

The bootstrap scorers (modular, decomposition, orthogonal) draw B resamples of the rows (``idx``: row indices with repeats, in draw order) and bin every candidate column into
equi-frequency RANK bins of each resample (``_plugin_mi_classif_njit``): gather ``(sample_n, k)`` values, stable-argsort every column, cut the sorted positions into ``n_bins`` slices of
``m // n_bins`` (+1 for the first ``m % n_bins``), count ``(bin, class)`` cells. Equal values are ordered by their position in the resample (stable sort).

Here each column is sorted ONCE. A resample is a multiset of rows, so its sorted order is the full sorted order with every row repeated by its multiplicity, and all replicates advance over
the sorted rows together. A block of equal values is emitted in the order of its draws, which is what the stable argsort of the gathered values does; a column with many repeated values counting-sorts
the draws by dense rank instead. The MI equals the gather-and-argsort path bit for bit for every column, ties included.
"""

from __future__ import annotations

import math
import threading
from contextlib import contextmanager

import numpy as np
from numba import njit, prange

from mlframe._numba_parallel_guard import parallel_kernel_entry

from ._cache_release import register_cache_releaser
from ._fe_frame_device_store import select_columns

__all__ = ["bootstrap_rank_mi"]

_TILE = 16  # the most columns a thread ranks together; their buffers are reused


_TIE_FRACTION_MAX = 0.01  # a column with at most this fraction of repeated values takes the sorted walk, the others the counting sort of the draws
_TILE_BUFFER_BYTES = 64 * 1024 * 1024  # the transposed columns of one tile (width x rows x 4 bytes) stay under this per thread


def _tile_for(k: int, n_rows: int = 0) -> int:
    """Columns per thread for a ``k``-column call over ``n_rows`` rows: at most ``_TILE``, fewer when ``k`` is small so that every thread of the pool gets a tile (16 columns took ONE tile, so one thread
    and 12 percent of the CPU, for 1.9 s a column at 2000000 rows), and fewer when the transposed columns of a tile would pass ``_TILE_BUFFER_BYTES`` (16 columns of 10000000 rows are 640 MB per thread)."""
    import numba

    by_threads = -(-int(k) // max(1, int(numba.get_num_threads())))
    by_bytes = max(1, _TILE_BUFFER_BYTES // (4 * max(int(n_rows), 1))) if n_rows else _TILE
    return max(1, min(_TILE, by_threads, by_bytes))


@njit(cache=True, nogil=True)
def _mi_of_hist(hist: np.ndarray, m: int) -> float:
    """Plug-in MI (nats) of the ``(bins, classes)`` count table ``hist`` of ``m`` rows, summed as ``_plugin_mi_classif_njit`` sums it."""
    n_bins, n_classes = hist.shape
    hist_x = np.zeros(n_bins, dtype=np.int64)
    hist_y = np.zeros(n_classes, dtype=np.int64)
    for bb in range(n_bins):
        for c in range(n_classes):
            hist_x[bb] += hist[bb, c]
            hist_y[c] += hist[bb, c]
    log_n = math.log(m)
    mi = 0.0
    for bb in range(n_bins):
        if hist_x[bb] == 0:
            continue
        log_hx = math.log(hist_x[bb])
        for c in range(n_classes):
            n_xy = hist[bb, c]
            if n_xy == 0 or hist_y[c] == 0:
                continue
            mi += (n_xy / m) * (math.log(n_xy) + log_n - log_hx - math.log(hist_y[c]))
    if mi < 0.0:
        mi = 0.0
    return mi


@njit(cache=True, fastmath=True, nogil=True)
def _replicate_mis(rk: np.ndarray, n_blocks: int, y_codes: np.ndarray, n_classes: int, idx: np.ndarray, lens: np.ndarray, binpos: np.ndarray, n_bins: int, out: np.ndarray, col: int) -> None:
    """``out[b, col]`` = MI of replicate ``b`` for a column whose rows have the dense ranks ``rk``: the draws are counted by rank, and every draw of one value takes the bin of
    that value's first position in the sorted resample (the tie rule of the rank binners: a run of equal values, repeats of one row included, is never split across bins)."""
    n_rep = idx.shape[0]
    start = np.zeros(n_blocks + 1, dtype=np.int64)
    hist = np.zeros((n_bins, n_classes), dtype=np.int64)
    for b in range(n_rep):
        m = lens[b]
        start[:] = 0
        hist[:, :] = 0
        for t in range(m):
            start[rk[idx[b, t]] + 1] += 1
        for blk in range(n_blocks):
            start[blk + 1] += start[blk]
        for t in range(m):
            r = idx[b, t]
            hist[binpos[b, start[rk[r]]], y_codes[r]] += 1
        out[b, col] = _mi_of_hist(hist, m)


@njit(cache=True, nogil=True)
def _radix_sort_pairs(vals: np.ndarray, va: np.ndarray, ra: np.ndarray, vb: np.ndarray, rb: np.ndarray) -> None:
    """Stable LSD radix sort (4 passes of 8 bits) of the ``uint32`` order-preserving keys ``vals`` carrying their row ids; the result is in ``(va, ra)``."""
    n = vals.shape[0]
    for i in range(n):
        va[i] = vals[i]
        ra[i] = i
    cnt = np.empty(257, dtype=np.int64)
    for shift in (0, 8, 16, 24):
        cnt[:] = 0
        for i in range(n):
            cnt[((va[i] >> np.uint32(shift)) & np.uint32(0xFF)) + 1] += 1
        for d in range(256):
            cnt[d + 1] += cnt[d]
        for i in range(n):
            d = (va[i] >> np.uint32(shift)) & np.uint32(0xFF)
            q = cnt[d]
            cnt[d] = q + 1
            vb[q] = va[i]
            rb[q] = ra[i]
        for i in range(n):
            va[i] = vb[i]
            ra[i] = rb[i]


@njit(cache=True, fastmath=True, nogil=True)
def _walk_sorted(
    ord_rows: np.ndarray,
    sv: np.ndarray,
    y_codes: np.ndarray,
    counts_t: np.ndarray,
    idx: np.ndarray,
    cum: np.ndarray,
    n_classes: int,
    out: np.ndarray,
    col: int,
) -> None:
    """``out[b, col]`` for a column with few repeated values: walk the rows in sorted order, a row emitted ``counts_t[row, b]`` times into replicate ``b``.

    ``cum[b, s]`` is the end position of equi-frequency slice ``s`` of replicate ``b`` (slices of ``m // n_bins`` rows, the first ``m % n_bins`` one longer, as ``_quantile_bin_njit`` cuts them).
    A run of equal values takes the bin of its first sorted position in every replicate, so the draw order inside it does not matter."""
    n = ord_rows.shape[0]
    n_rep = counts_t.shape[1]
    n_bins = cum.shape[1]
    hist = np.zeros((n_rep, n_bins, n_classes), dtype=np.int64)
    pos = np.zeros(n_rep, dtype=np.int64)
    cur = np.zeros(n_rep, dtype=np.int64)
    last = n_bins - 1
    p = 0
    while p < n:
        q = p + 1
        while q < n and sv[q] == sv[p]:
            q += 1
        # rows p .. q - 1 hold one value: in every replicate all its draws (repeats of a row included) take the bin of their first sorted position
        for b in range(n_rep):
            total = 0
            for z in range(p, q):
                total += counts_t[ord_rows[z], b]
            if total == 0:
                continue
            while pos[b] >= cum[b, cur[b]] and cur[b] < last:
                cur[b] += 1
            for z in range(p, q):
                row = ord_rows[z]
                hist[b, cur[b], y_codes[row]] += counts_t[row, b]
            pos[b] += total
        p = q
    for b in range(n_rep):
        out[b, col] = _mi_of_hist(hist[b], pos[b])


@njit(cache=True, fastmath=True, nogil=True)
def _float32_sort_keys(row, keys):
    """Order-preserving uint32 sort keys of one float32 column given as raw bits; False when the column has a non-finite value."""
    n = row.shape[0]
    for i in range(n):
        u = row[i]
        if (u & np.uint32(0x7F800000)) == np.uint32(0x7F800000):
            return False
        if u == np.uint32(0x80000000):
            u = np.uint32(0)  # -0.0 equals +0.0
        if u & np.uint32(0x80000000):
            u = ~u
        else:
            u = u | np.uint32(0x80000000)
        keys[i] = u
    return True


@njit(cache=True, fastmath=True, nogil=True)
def _rank_blocks(va, ra, rk):
    """Dense rank of every row from the sorted values ``va`` (rows ordered by ``ra``) into ``rk``; returns the largest rank."""
    n = va.shape[0]
    blk = 0
    for pp in range(n):
        if pp > 0 and va[pp] != va[pp - 1]:
            blk += 1
        rk[ra[pp]] = blk
    return blk


@njit(cache=True, fastmath=True, parallel=True, nogil=True)
def _bootstrap_rank_mi_f32(
    bits: np.ndarray,
    y_codes: np.ndarray,
    n_classes: int,
    idx: np.ndarray,
    lens: np.ndarray,
    binpos: np.ndarray,
    counts_t: np.ndarray,
    cum: np.ndarray,
    n_bins: int,
    tile_width: int = 16,
):
    """``(mi (B, k), ok (k,))`` for a float32 matrix given as its raw ``uint32`` bits ``(n, k)``; ``ok`` is False (and the MI column 0) for a column with a non-finite value.

    A thread takes ``_TILE`` neighbouring columns, transposes them into contiguous buffers (reading one column of a wide row-major matrix touches a cache line per row), and radix-sorts the
    order-preserving float bits of each. A column with few repeated values walks its sorted rows once for all replicates (:func:`_walk_sorted`); a column with many repeats takes the counting
    sort of the draws by dense rank (:func:`_replicate_mis`)."""
    n, k = bits.shape
    n_rep = idx.shape[0]
    out = np.zeros((n_rep, k), dtype=np.float64)  # Intentional float64: bootstrap rank-MI output statistic (compared across replicates)
    ok = np.zeros(k, dtype=np.bool_)
    max_ties = int(_TIE_FRACTION_MAX * n)
    n_tiles = (k + tile_width - 1) // tile_width
    for tile in prange(n_tiles):
        j0 = tile * tile_width
        width = min(tile_width, k - j0)
        tb = np.empty((width, n), dtype=np.uint32)
        for i in range(n):
            for t in range(width):
                tb[t, i] = bits[i, j0 + t]
        keys = np.empty(n, dtype=np.uint32)
        va = np.empty(n, dtype=np.uint32)
        vb = np.empty(n, dtype=np.uint32)
        ra = np.empty(n, dtype=np.int32)
        rb = np.empty(n, dtype=np.int32)
        rk = np.empty(n, dtype=np.int32)
        for t in range(width):
            if not _float32_sort_keys(tb[t], keys):
                continue
            ok[j0 + t] = True
            _radix_sort_pairs(keys, va, ra, vb, rb)
            distinct = 1
            for pp in range(1, n):
                if va[pp] != va[pp - 1]:
                    distinct += 1
            if n - distinct <= max_ties:
                _walk_sorted(ra, va, y_codes, counts_t, idx, cum, n_classes, out, j0 + t)
            else:
                blk = _rank_blocks(va, ra, rk)
                _replicate_mis(rk, blk + 1, y_codes, n_classes, idx, lens, binpos, n_bins, out, j0 + t)
    return out, ok


@njit(cache=True, fastmath=True, parallel=True, nogil=True)
def dense_ranks_f32(bits: np.ndarray, tile_width: int = 16) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """``(rk (k, n) int32, n_levels (k,), ok (k,))``: the dense rank of every row of each column of the float32 matrix given as raw ``uint32`` bits ``(n, k)`` (the ranks
    ``_bootstrap_rank_mi_f32`` feeds its counting sort), the number of distinct values and whether the column is finite (a non-finite column keeps ``ok`` False)."""
    n, k = bits.shape
    rk_all = np.zeros((k, n), dtype=np.int32)
    n_levels = np.zeros(k, dtype=np.int64)
    ok = np.zeros(k, dtype=np.bool_)
    n_tiles = (k + tile_width - 1) // tile_width
    for tile in prange(n_tiles):
        j0 = tile * tile_width
        width = min(tile_width, k - j0)
        tb = np.empty((width, n), dtype=np.uint32)
        for i in range(n):
            for t in range(width):
                tb[t, i] = bits[i, j0 + t]
        keys = np.empty(n, dtype=np.uint32)
        va = np.empty(n, dtype=np.uint32)
        vb = np.empty(n, dtype=np.uint32)
        ra = np.empty(n, dtype=np.int32)
        rb = np.empty(n, dtype=np.int32)
        for t in range(width):
            if not _float32_sort_keys(tb[t], keys):
                continue
            ok[j0 + t] = True
            _radix_sort_pairs(keys, va, ra, vb, rb)
            n_levels[j0 + t] = _rank_blocks(va, ra, rk_all[j0 + t]) + 1
    return rk_all, n_levels, ok


_NAN_SAFE_FASTMATH = {"nsz", "arcp", "contract", "afn", "reassoc"}  # no nnan/ninf: this kernel returns or tests NaN/inf


@njit(cache=True, fastmath=_NAN_SAFE_FASTMATH, parallel=True, nogil=True)
def _bootstrap_rank_mi_generic(arr: np.ndarray, y_codes: np.ndarray, n_classes: int, idx: np.ndarray, lens: np.ndarray, binpos: np.ndarray, n_bins: int):
    """:func:`_bootstrap_rank_mi_f32` for any float dtype: the dense ranks come from a stable argsort of the column, every column takes the counting sort of the draws."""
    n, k = arr.shape
    n_rep = idx.shape[0]
    out = np.zeros((n_rep, k), dtype=np.float64)  # Intentional float64: bootstrap rank-MI output statistic (compared across replicates)
    ok = np.zeros(k, dtype=np.bool_)
    for j in prange(k):
        col = np.empty(n, dtype=arr.dtype)
        finite = True
        for i in range(n):
            v = arr[i, j]
            if not np.isfinite(v):
                finite = False
                break
            col[i] = v
        if not finite:
            continue
        ok[j] = True
        order = np.argsort(col, kind="mergesort")
        rk = np.empty(n, dtype=np.int32)
        blk = 0
        for p in range(n):
            if p > 0 and col[order[p]] != col[order[p - 1]]:
                blk += 1
            rk[order[p]] = blk
        _replicate_mis(rk, blk + 1, y_codes, n_classes, idx, lens, binpos, n_bins, out, j)
    return out, ok


#: Bytes of resample tables built at once (see ``bootstrap_rank_mi``).
_RESAMPLE_TABLE_BYTES = 512 * 1024 * 1024

_PREP_CACHE_LOCK = threading.Lock()
_PREP_CACHE: dict = {}  # the latest resample tables, with the resample list they were built from


def _release_prep_cache() -> int:
    """Drop the cached resample tables (registered for release under memory pressure); returns the bytes freed."""
    with _PREP_CACHE_LOCK:
        hit = _PREP_CACHE.get("latest")
        freed = sum(int(v.nbytes) for v in hit["prep"].values() if hasattr(v, "nbytes")) if hit else 0
        _PREP_CACHE.clear()
    return freed


register_cache_releaser(_release_prep_cache)


def _resample_tables(rep_rows: "list[np.ndarray]", y_arr: np.ndarray, n: int, n_bins: int, with_walk_tables: bool) -> dict:
    """The tables of a set of resamples that every column block shares: label codes, resample lengths, the padded index matrix, the bin position of each draw and, for the float32 walk, the per-row multiplicities,
    and cumulative bin sizes."""
    y_codes = (y_arr.astype(np.int64) - int(y_arr.min())).astype(np.int64)
    n_classes = int(y_codes.max()) + 1
    n_rep = len(rep_rows)
    lens = np.array([len(r) for r in rep_rows], dtype=np.int64)
    m_max = int(lens.max())
    idx = np.zeros((n_rep, m_max), dtype=np.int32)
    binpos = np.zeros((n_rep, m_max), dtype=np.int16)
    for b, rows in enumerate(rep_rows):
        m = len(rows)
        idx[b, :m] = rows
        base, rem = divmod(m, n_bins)
        binpos[b, :m] = np.repeat(np.arange(n_bins, dtype=np.int16), [base + (1 if t < rem else 0) for t in range(n_bins)])
    prep = {"y_codes": y_codes, "n_classes": n_classes, "lens": lens, "idx": idx, "binpos": binpos}
    if with_walk_tables:
        counts_t = np.empty((n, n_rep), dtype=np.int32)
        for b, rows in enumerate(rep_rows):
            counts_t[:, b] = np.bincount(rows, minlength=n)
        cum = np.zeros((n_rep, n_bins), dtype=np.int64)
        for b, rows in enumerate(rep_rows):
            base, rem = divmod(len(rows), n_bins)
            cum[b] = np.cumsum([base + (1 if t < rem else 0) for t in range(n_bins)])
        prep.update({"counts_t": counts_t, "cum": cum})
    return prep


#: Host bytes one numba thread holds per row while it sorts a column (the tile copy, keys, the radix buffers and the rank vector).
_SORT_BYTES_PER_ROW = 32


@contextmanager
def _memory_capped_threads(n_rows: int):
    """numba threads limited for the block so the per-thread sort buffers fit the edge memory budget (``_adaptive_nbins._cap_jobs_by_memory``): eight threads at 10 million
    rows held about 2.2 GB of buffers at once. The columns are independent, so the result does not depend on the thread count."""
    import numba

    from ._adaptive_nbins import _cap_jobs_by_memory

    before = numba.get_num_threads()
    capped = _cap_jobs_by_memory(before, int(n_rows), _SORT_BYTES_PER_ROW)
    if capped < before:
        numba.set_num_threads(capped)
    try:
        yield
    finally:
        if capped < before:
            numba.set_num_threads(before)


def _tied_on_device(arr: np.ndarray, prep: dict, n_bins: int, n_rep: int) -> "tuple[np.ndarray, np.ndarray, np.ndarray] | None":
    """``(mi, done, ok)``: the columns of the float32 ``arr`` with repeated values and a level count the device table holds, scored by the device counting sort
    (``_bootstrap_rank_mi_tied_gpu``) from host dense ranks computed block by block beside it; ``done`` marks them, ``ok`` the finite columns. ``None`` when no column
    qualifies or the device fails."""
    from ._bootstrap_rank_mi_tied_gpu import tied_replicate_mi_stream

    def _ranks(bits_block: np.ndarray):
        """Host dense ranks of one block of columns."""
        with parallel_kernel_entry(), _memory_capped_threads(int(bits_block.shape[0])):
            return dense_ranks_f32(bits_block, _tile_for(int(bits_block.shape[1]), int(bits_block.shape[0])))

    return tied_replicate_mi_stream(np.ascontiguousarray(arr).view(np.uint32), prep, n_bins, _ranks, source=arr)


def _host_walk_f32(cols: np.ndarray, prep: dict, n: int, n_bins: int) -> "tuple[np.ndarray, np.ndarray]":
    """``(mi, ok)`` of the float32 columns ``cols`` by the host sorted walk over the resample tables ``prep``."""
    counts_t, cum = prep["counts_t"], prep["cum"]
    with parallel_kernel_entry(), _memory_capped_threads(n):
        mi, ok = _bootstrap_rank_mi_f32(
            np.ascontiguousarray(cols).view(np.uint32), prep["y_codes"], prep["n_classes"], prep["idx"], prep["lens"], prep["binpos"], counts_t, cum, n_bins, _tile_for(int(cols.shape[1]), n)
        )
    return mi, np.asarray(ok)


def _distinct_then_tied(arr: np.ndarray, prep: dict, n: int, n_bins: int, n_rep: int) -> "tuple[np.ndarray, np.ndarray] | None":
    """``(mi, ok)`` of the float32 ``arr``: the fully distinct columns are scored by the device walk first (it ranks them itself), then the columns it leaves by the device counting sort for
    tied values, and what that does not take by the host walk. Ranking every column on the host to find the tied ones cost as much as the walk when none is tied (0.9 s for 500 columns of
    30000 rows). ``None`` when the device walk does not apply or faulted (the caller's other routes run)."""
    from ._bootstrap_rank_mi_gpu import distinct_walk_gpu
    from ._bootstrap_rank_mi_tied_gpu import use_device_tied

    first = distinct_walk_gpu(arr, prep, n_bins)
    if first is None:
        return None
    mi_dev, done = first
    if done.all():
        return mi_dev, done
    rest = np.flatnonzero(~done)
    sub = select_columns(arr, rest)
    mi_sub = ok_sub = None
    tied = _tied_on_device(sub, prep, n_bins, n_rep) if use_device_tied(n, operands=(sub,)) else None
    if tied is not None:
        mi_sub, done_t, ok_sub = tied
        left = np.flatnonzero(ok_sub & ~done_t)
        if left.size:
            mi_l, ok_l = _host_walk_f32(select_columns(sub, left), prep, n, n_bins)
            mi_sub[:, left] = mi_l
            ok_sub[left] = ok_l
    else:
        mi_sub, ok_sub = _host_walk_f32(sub, prep, n, n_bins)
    mi_dev[:, rest] = mi_sub
    done[rest] = ok_sub
    return mi_dev, done


def bootstrap_rank_mi(arr: np.ndarray, y: np.ndarray, rep_rows: "list[np.ndarray]", n_bins: int, try_tied_device: bool = True) -> "tuple[np.ndarray, np.ndarray]":
    """Rank-binned plug-in MI of every column of ``arr`` ``(n, k)`` against the class labels ``y`` on every resample in ``rep_rows`` (row-index vectors with repeats, in draw order).

    Returns ``(mi (len(rep_rows), k), ok (k,))``: the MI equals ``_mi_classif_batch(arr[idx], y[idx], nbins=n_bins)`` for each resample ``idx`` and each column with ``ok`` True. A column with a
    non-finite value is not scored (``ok`` False, MI 0): the batch MI masks such a column to its finite rows.
    """
    n = arr.shape[0]
    y_arr = np.asarray(y).ravel()
    n_rep = len(rep_rows)
    # The resample tables of all resamples at once are about (8 n + 10 m) bytes per resample: 1.6 GB for 10 resamples of 10 million rows. Every resample's MI is
    # independent of the others, so above the budget the resamples are scored a block at a time and the rows stacked (the same values).
    per_rep = 8 * n + 10 * max((len(r) for r in rep_rows), default=0)
    block = max(1, _RESAMPLE_TABLE_BYTES // max(1, per_rep))
    if n_rep > block:
        parts = [bootstrap_rank_mi(arr, y, rep_rows[r0 : r0 + block], n_bins, try_tied_device) for r0 in range(0, n_rep, block)]
        return np.concatenate([p_[0] for p_ in parts], axis=0), parts[0][1]
    # The resample-side tables depend on the resamples and the labels, not on the columns: a caller that scores many column blocks against the same resamples (the same list object) shares them.
    from mlframe.utils.disk_cache import hash_array_content

    cache_key = (n, n_rep, int(n_bins), str(arr.dtype), hash_array_content(np.ascontiguousarray(y_arr)))
    # One lock over the whole get-or-build-or-replace: threads asking for the same tables build them once instead of twice, and none sees a half-replaced entry.
    with _PREP_CACHE_LOCK:
        hit = _PREP_CACHE.get("latest")
        if hit is not None and hit["key"] == cache_key and hit["reps"] is rep_rows:
            prep = hit["prep"]
        else:
            prep = _resample_tables(rep_rows, y_arr, n, n_bins, arr.dtype == np.float32)
            _PREP_CACHE.clear()  # evict-ok: only the latest resample tables are kept; a miss rebuilds them
            _PREP_CACHE["latest"] = {"key": cache_key, "reps": rep_rows, "prep": prep}
    y_codes, n_classes, lens, idx, binpos = prep["y_codes"], prep["n_classes"], prep["lens"], prep["idx"], prep["binpos"]
    walked_first = False
    if try_tied_device and arr.dtype == np.float32 and arr.shape[1] > 0:
        from ._bootstrap_rank_mi_gpu import use_device_walk

        if use_device_walk(n, operands=(arr,)):
            walked_first = True
            got = _distinct_then_tied(arr, prep, n, int(n_bins), n_rep)
            if got is not None:
                return got
    if try_tied_device and arr.dtype == np.float32 and arr.shape[1] > 0:
        from ._bootstrap_rank_mi_tied_gpu import use_device_tied

        if use_device_tied(n, operands=(arr,)):
            tied = _tied_on_device(arr, prep, int(n_bins), n_rep)
            if tied is not None:
                mi_t, done_t, ok_t = tied
                rest = np.flatnonzero(ok_t & ~done_t)
                if rest.size:
                    mi_r, ok_r = bootstrap_rank_mi(select_columns(arr, rest), y, rep_rows, n_bins, try_tied_device=False)
                    mi_t[:, rest] = mi_r
                    ok_t[rest] = ok_r
                return mi_t, ok_t
    y_codes, n_classes, lens, idx, binpos = prep["y_codes"], prep["n_classes"], prep["lens"], prep["idx"], prep["binpos"]
    if arr.dtype == np.float32:
        from ._bootstrap_rank_mi_gpu import distinct_walk_gpu, use_device_walk

        if not walked_first and use_device_walk(n, operands=(arr,)):
            on_device = distinct_walk_gpu(arr, prep, int(n_bins))  # the fully distinct finite columns; the others stay on the host walk below
            if on_device is not None:
                mi_dev, done = on_device
                if done.all():
                    return mi_dev, done
                rest = np.flatnonzero(~done)
                counts_t, cum = prep["counts_t"], prep["cum"]
                with parallel_kernel_entry(), _memory_capped_threads(n):
                    mi_rest, ok_rest = _bootstrap_rank_mi_f32(select_columns(arr, rest).view(np.uint32), y_codes, n_classes, idx, lens, binpos, counts_t, cum, int(n_bins), _tile_for(int(rest.size), n))
                mi_dev[:, rest] = mi_rest
                done[rest] = np.asarray(ok_rest)
                return mi_dev, done
    if arr.dtype == np.float32:
        counts_t, cum = prep["counts_t"], prep["cum"]
        with parallel_kernel_entry(), _memory_capped_threads(n):
            mi, ok = _bootstrap_rank_mi_f32(np.ascontiguousarray(arr).view(np.uint32), y_codes, n_classes, idx, lens, binpos, counts_t, cum, int(n_bins), _tile_for(int(arr.shape[1]), n))
    else:
        with parallel_kernel_entry():
            mi, ok = _bootstrap_rank_mi_generic(np.ascontiguousarray(arr), y_codes, n_classes, idx, lens, binpos, int(n_bins))
    return mi, np.asarray(ok)
