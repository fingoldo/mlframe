"""Prevalence gate of one pair in ``score_prospective_pairs``: the tail-concentration relaxation of the first sweep, the cached int64 column codes and the per-pair prevalence verdict.

Carved out of ``_step_pairs_rank`` (which re-exports every name here) to keep that module under the line budget.
"""

from __future__ import annotations

import itertools
import logging
import operator
from collections.abc import Mapping
from typing import Any, Optional, cast

import numpy as np
from numba import njit

from .._fe_family_timing import fe_timed

from mlframe.utils.env_flags import env_int
from mlframe.utils.log_throttle import log_throttle
from .._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger("mlframe.feature_selection.filters.mrmr")


# Share of the free host RAM one prescan block may hold (its operand rows and the usability kernel's working copies).


def _prescan_budget_bytes(n_rows: int, dtype: Any) -> tuple[int, int]:
    """``(budget, per_row)``: the bytes one usability-scan block may upload and the bytes of one operand row of ``n_rows`` values.

    The budget is the free RAM less its margin, and when cupy is present the free VRAM less the cushion the dispatcher keeps,
    the dispatcher's own admission test (its footprint is the operand matrix at its dtype plus the double outputs)."""
    from .._orthogonal_univariate_fe._streamed_gpu_mi import _host_free_bytes

    n = max(1, int(n_rows))
    from .._device_budget import fit_bytes

    budget = fit_bytes(_host_free_bytes())
    try:
        import cupy as cp

        from .._fe_gpu_vram import _cushion_bytes

        free_vram, total_vram = cp.cuda.runtime.memGetInfo()
        budget = min(budget, fit_bytes(max(0, int(free_vram) - _cushion_bytes(int(total_vram)))))
    except Exception as exc:  # no cupy or no device: the host budget governs
        logger.debug("prescan block sizing uses the host budget only: %s", type(exc).__name__)
    return int(budget), n * np.dtype(dtype).itemsize


def _host_free_bytes_safe() -> int:
    """Free host RAM in bytes (0 when it cannot be read)."""
    try:
        from .._orthogonal_univariate_fe._streamed_gpu_mi import _host_free_bytes

        return int(_host_free_bytes())
    except Exception as exc:  # unreadable host memory: no budget, so the smallest path runs
        log_throttle(
            logger, "host_free_bytes_unreadable", logging.WARNING,
            "host free memory unreadable (%s), budgeting zero bytes so the smallest path runs", type(exc).__name__,
        )
        return 0


@oom_resilient
def _resident_cand(codes):
    """Upload an ALREADY-BINNED host int64 candidate column ONCE and return the RESIDENT cupy codes, routed through the content-keyed resident cache so the SAME
    content the gate / earlier scorers already uploaded HITS that copy (no re-upload at the ``cmi_cand_x`` / ``card_cand_x`` / ``permnull_cand_x`` sites). Returns
    the host ``codes`` unchanged on any cupy fault / when residency is off (the device sites then upload it)."""
    try:
        from .._fe_resident_operands import resident_code_operand
        return resident_code_operand(np.asarray(codes).ravel(), "cmi_cand_x")
    except Exception as e:
        reraise_oom(e)
        logger.debug("_resident_cand: resident-operand cache upload failed, returning the host codes unchanged: %s", e)
        return codes


from .._fe_usability_signal import (  # shared leaf helpers (numpy-only, no cycle)
    _crit_np_dtype,
    pair_is_tail_concentrated_rankaware as _pair_is_tail_concentrated_rankaware,
)


class _PairKeyList(list):
    """A list of 2-tuple pair keys that also carries them as an ``(n, 2)`` int64 array in ``arr``, so a scan over the list does not parse the tuples again (0.08 s per 500000 pairs)."""

    __slots__ = ("arr",)


def _pair_array_of(pks) -> np.ndarray:
    """The ``(len(pks), 2)`` int64 array of the 2-tuple pair keys ``pks``: the carried array of a :class:`_PairKeyList` of the same length, else parsed from the tuples."""
    arr = getattr(pks, "arr", None)
    if arr is not None and arr.shape == (len(pks), 2):
        return cast(np.ndarray, arr)
    return np.fromiter(itertools.chain.from_iterable(pks), dtype=np.int64, count=2 * len(pks)).reshape(-1, 2)


class _ValueOrderedPairs(Mapping):
    """The items of a dict in the order ``sort_dict_by_value`` gives them, held as a key list and a value list: what the pair scans read (iteration, ``keys()``, ``values()``, ``items()``, in that
    order) without the new dict of every item (0.42 of 0.48 s at 500000 tuple keys: each insert hashes its tuple again). A lookup builds the dict on first use. A snapshot, like the dict it replaces."""

    __slots__ = ("_index", "_keys", "_vals")

    def __init__(self, keys: list, vals: list) -> None:
        self._keys = keys
        self._vals = vals
        self._index: "dict | None" = None

    def __iter__(self) -> Any:
        """The keys in value order."""
        return iter(self._keys)

    def __len__(self) -> int:
        """The number of items."""
        return len(self._keys)

    def __getitem__(self, key: Any) -> Any:
        """The value of ``key`` (the lookup dict is built on the first call)."""
        if self._index is None:
            self._index = dict(zip(self._keys, self._vals))
        return self._index[key]

    def keys(self) -> list:  # type: ignore[override]
        """The keys in value order."""
        return self._keys

    def values(self) -> list:  # type: ignore[override]
        """The values in order."""
        return self._vals

    def items(self) -> Any:  # type: ignore[override]
        """``(key, value)`` pairs in value order."""
        return zip(self._keys, self._vals)


def value_ordered_view(dct: dict, sort_dict_by_value: Any) -> Any:
    """``sort_dict_by_value(dct)`` as a :class:`_ValueOrderedPairs` when it is pyutilz's sort and the values take its array order (floats, no NaN, at least its array threshold of items): the same
    stable argsort of the values as a double array, so the same order; any other sort or dict gets the sort's own dict. All-``float`` values are rebuilt from that array (the same floats)."""
    try:
        from pyutilz.core.pythonlib import objects as _objects
    except ImportError:  # pragma: no cover - pyutilz is a dependency
        return sort_dict_by_value(dct)
    if sort_dict_by_value is not _objects.sort_dict_by_value or len(dct) < max(2, int(getattr(_objects, "_SORT_BY_VALUE_ARRAY_MIN_ITEMS", 1 << 62))):
        return sort_dict_by_value(dct)
    vals = list(dct.values())
    types = set(map(type, vals))
    if not all(issubclass(t, (float, np.floating)) for t in types):
        return sort_dict_by_value(dct)  # the sort's own rule for other values
    # Intentional float64: the values are Python floats (doubles); a narrower array would merge distinct values and change the order
    arr = np.fromiter(vals, dtype=np.float64, count=len(vals))
    if np.isnan(arr).any():
        return sort_dict_by_value(dct)
    order = np.argsort(arr, kind="stable")
    keys = list(operator.itemgetter(*order.tolist())(list(dct)))
    ordered_vals = arr[order].tolist() if types == {float} else list(operator.itemgetter(*order.tolist())(vals))
    return _ValueOrderedPairs(keys, ordered_vals)


def pair_key_table(sorted_pairs: Any) -> "tuple[list, np.ndarray, Optional[np.ndarray]] | None":
    """``(keys, arr, vals)`` of the 2-tuple keys of ``sorted_pairs`` in its order: the keys, them as an ``(n, 2)`` int64 array and their values as ``np.array`` of the values (``None`` when ``sorted_pairs`` is
    not a mapping); ``None`` when there is no 2-tuple key. Built once per pair scoring and read by the prescan and the eligible-pair filter, which parsed the same 500000 keys each (0.2 s apiece)."""
    keys = list(sorted_pairs)
    if not keys:
        return None
    lens = np.fromiter(map(len, keys), dtype=np.int64, count=len(keys))
    is_pair = lens == 2
    n_pairs = int(np.count_nonzero(is_pair))
    if n_pairs == 0:
        return None
    values = sorted_pairs.values() if hasattr(sorted_pairs, "values") else None
    if n_pairs != len(keys):
        # the 2-tuples and their values taken in one C pass by a mask (a list index per pair was 0.50 s for 500000 pairs); the same values in key order, so the same array dtype
        mask = is_pair.tolist()
        keys = list(itertools.compress(keys, mask))
        vals = np.array(list(itertools.compress(values, mask))) if values is not None else None
    else:
        vals = np.array(list(values)) if values is not None else None
    arr = np.fromiter(itertools.chain.from_iterable(keys), dtype=np.int64, count=2 * len(keys)).reshape(-1, 2)  # np.array over 400k tuples was 0.41 s
    return keys, arr, vals


@fe_timed("stage:pair_prescan_keys")
def _collect_prescan_pair_keys(cached_MIs, sorted_pairs, sort_dict_by_value, numeric_vars_to_consider, cached_operand, n_rows, max_prescan, pair_table=None) -> list:
    """Return the pair keys to usability-scan, highest joint MI first, skipping pairs whose operands are missing or not ``n_rows`` long.

    ``max_prescan`` caps how many candidate pairs are visited (0 means no cap), so the scan stays bounded on a wide pool. ``pair_table``: :func:`pair_key_table` of ``sorted_pairs`` when the caller has it.
    """
    if pair_table is not None and sorted_pairs is not None:
        _keys_fwd, _arr_fwd, _ = pair_table
        return _prescan_keys_from(_keys_fwd[::-1], _arr_fwd[::-1], numeric_vars_to_consider, cached_operand, n_rows, max_prescan)
    if sorted_pairs is not None:
        _sorted_pairs_local = sorted_pairs
    elif sort_dict_by_value is not None:
        _sorted_pairs_local = sort_dict_by_value(cached_MIs)
    else:
        from pyutilz.pythonlib import sort_dict_by_value as _sort_dict_by_value_fallback
        _sorted_pairs_local = _sort_dict_by_value_fallback(cached_MIs)
    # array form of the per-pair walk (one pass over 373501 pairs was seconds of Python at 500000 x 1000): the 2-tuples among the numeric operands, in reversed order, the first ``max_prescan`` of
    # them are visited, and of those the ones whose two operands are usable (each operand is looked up once) are kept
    table = pair_key_table(list(reversed(_sorted_pairs_local.keys())) if hasattr(_sorted_pairs_local, "keys") else list(reversed(list(_sorted_pairs_local))))
    if table is None:
        return []
    return _prescan_keys_from(table[0], table[1], numeric_vars_to_consider, cached_operand, n_rows, max_prescan)


def _prescan_keys_from(keys2, arr, numeric_vars_to_consider, cached_operand, n_rows, max_prescan) -> list:
    """The body of :func:`_collect_prescan_pair_keys` over the 2-tuple keys ``keys2`` in scan order and their ``(n, 2)`` int64 array ``arr``."""
    nums = sorted(int(v) for v in numeric_vars_to_consider)
    if not nums:
        return []
    top = max(nums) + 1
    lut = np.zeros(top, dtype=bool)
    lut[nums] = True
    inside = np.asarray((arr >= 0).all(axis=1) & (arr < top).all(axis=1))
    safe = np.where(inside[:, None], arr, 0)
    visited = np.flatnonzero(inside & lut[safe[:, 0]] & lut[safe[:, 1]])
    if max_prescan > 0:
        visited = visited[: int(max_prescan)]
    usable: dict = {}  # operand index -> whether its column exists and is ``n_rows`` long; each operand is looked up once, not once per pair (376k extractions at 600 columns)

    def _usable(idx: int) -> bool:
        """Whether operand ``idx`` can be scanned (looked up on first use)."""
        ok = usable.get(idx)
        if ok is None:
            op = cached_operand(idx)
            ok = usable[idx] = op is not None and op.shape[0] == n_rows
        return bool(ok)

    good = {int(o) for o in np.unique(arr[visited])} if visited.size else set()
    if len(good) > 8:
        # The operand values are built on first use (a lazy engineered column replays its recipe: 11 s for the operands of a 500000 x 1000 pool, one after the other); they are independent, so the
        # first touch runs on the edge-jobs pool and the checks below find them in the memo.
        from concurrent.futures import ThreadPoolExecutor

        from .._adaptive_nbins import _resolve_edge_jobs

        _jobs = _resolve_edge_jobs(None, len(good))
        if _jobs > 1:
            with ThreadPoolExecutor(max_workers=_jobs) as _pool:
                list(_pool.map(_usable, sorted(good)))
    good = {o for o in good if _usable(o)}
    if not good:
        return []
    good_lut = np.zeros(max(good) + 1, dtype=bool)
    good_lut[sorted(good)] = True
    vis = arr[visited]
    ok = (vis.max(axis=1) < good_lut.size) if vis.size else np.zeros(0, dtype=bool)
    vis = np.where(ok[:, None], vis, 0)
    keep = visited[ok & good_lut[vis[:, 0]] & good_lut[vis[:, 1]]]  # a pair is kept when both operands are usable (the per-pair set lookups were 0.34 s)
    taken = np.zeros(len(keys2), dtype=bool)
    taken[keep] = True  # ``keep`` is ascending, so the mask takes the same keys in the same order in one C pass
    out = _PairKeyList(itertools.compress(keys2, taken.tolist()))
    out.arr = arr[keep]
    return out


@njit(cache=True, nogil=True)
def _first_seen_numbers_njit(flat: np.ndarray, max_id: int) -> np.ndarray:
    """The number of each operand id of ``flat``: the order of its first appearance (one pass over a table of ``max_id + 1`` slots, where ``np.unique(return_index=True)`` sorted 2 m values)."""
    table = np.full(max_id + 1, -1, dtype=np.int64)
    out = np.empty(flat.size, dtype=np.int64)
    nxt = 0
    for i in range(flat.size):
        v = flat[i]
        if table[v] < 0:
            table[v] = nxt
            nxt += 1
        out[i] = table[v]
    return out


@njit(cache=True, nogil=True)
def _stable_counting_order_njit(key: np.ndarray, n_keys: int) -> np.ndarray:
    """``np.argsort(key, kind="stable")`` for keys in ``0..n_keys-1``: a counting sort, positions of one key kept in order."""
    start = np.zeros(n_keys + 1, dtype=np.int64)
    for i in range(key.size):
        start[key[i] + 1] += 1
    for k in range(n_keys):
        start[k + 1] += start[k]
    out = np.empty(key.size, dtype=np.int64)
    for i in range(key.size):
        k = key[i]
        out[start[k]] = i
        start[k] += 1
    return out


#: Largest operand id the table-based numbering takes (an id above it keeps the sort-based numbering).
_FIRST_SEEN_TABLE_MAX_ID = 1 << 26


@fe_timed("stage:pair_scan_best_corrs")
def _pair_groups_by_chunk(scan_pks, chunk: int, flat: "np.ndarray | None" = None) -> dict:
    """The positions of ``scan_pks`` grouped by the pair of operand chunks they touch: operands are numbered in order of first appearance and ``chunk`` consecutive numbers make one chunk, so a group's operands fit one upload.
    ``flat`` is the caller's ``(2 * pairs,)`` operand array of ``scan_pks`` when it has one (not rebuilt from the tuples)."""
    if not len(scan_pks):
        return {}
    if flat is None:
        flat = np.fromiter(itertools.chain.from_iterable(scan_pks), dtype=np.int64, count=2 * len(scan_pks))
    flat = np.ascontiguousarray(flat, dtype=np.int64).ravel()
    lo_id, hi_id = int(flat.min()), int(flat.max())
    if lo_id >= 0 and hi_id <= _FIRST_SEEN_TABLE_MAX_ID:
        numbers = _first_seen_numbers_njit(flat, hi_id)  # the sort-based numbering below in one pass (1 million pairs: 0.78 s of np.unique)
    else:
        uniq, first = np.unique(flat, return_index=True)
        rank = np.empty(uniq.size, dtype=np.int64)
        rank[np.argsort(first, kind="stable")] = np.arange(uniq.size)  # the number of an operand: the order of its first appearance in the scan
        numbers = rank[np.searchsorted(uniq, flat)]
    num = numbers.reshape(-1, 2) // chunk
    lo, hi = num.min(axis=1), num.max(axis=1)
    width = int(hi.max()) + 1
    key = lo * width + hi
    if width * width <= max(1 << 22, 4 * key.size):
        by_key = _stable_counting_order_njit(key, width * width)  # the positions of one group stay in scan order
    else:
        by_key = np.argsort(key, kind="stable")  # the positions of one group stay in scan order
    cuts = np.flatnonzero(np.diff(key[by_key])) + 1
    pieces = np.split(by_key, cuts)
    heads = sorted(range(len(pieces)), key=lambda j: int(pieces[j][0]))  # the groups in the order their first pair appears
    return {(int(lo[pieces[j][0]]), int(hi[pieces[j][0]])): pieces[j].tolist() for j in heads}


def _scan_best_corrs(scan_pks, ya_pre, cached_operand, extra_stride=1):
    """The best-form linear |corr| against the continuous target of every pair of ``scan_pks`` (in scan order), scored in memory-sized blocks; with ``extra_stride > 1`` on every ``extra_stride``-th row of the
    scan's own subsample (a coarse estimate)."""
    from .._fe_usability_signal import _corr_stride
    from ..batch_pair_usability_corr_gpu import ALL_PAIR_FORM_IDS, dispatch_batch_pair_usability_corr

    # Match usability_form_corrs's OWN internal _subsample_for_corr stride exactly - it subsamples (y, x0, x1) TOGETHER to _ABS_PEARSON_MAX_ROWS before ever computing
    # a form; skipping this here would silently run the batched call on the FULL row count instead (wrong answer AND far slower - the whole point of the cap). Also
    # cast to _crit_np_dtype() (f32 by default) BEFORE batching - usability_form_corrs casts its own y/x0/x1 internally, so a caller passing raw f64 here would
    # compute every form at STRICTLY HIGHER precision than the reference (a real, if small, ~1e-9 divergence from comparing f32-then-f64-accumulated vs pure-f64
    # arithmetic - found via direct A/B against usability_form_corrs, not assumed).
    _stride_pre = _corr_stride(ya_pre.shape[0])
    _dtype_pre = _crit_np_dtype()
    _y_batch = np.asarray(ya_pre[::_stride_pre] if _stride_pre > 1 else ya_pre, dtype=_dtype_pre)
    if extra_stride > 1:
        _y_batch = np.ascontiguousarray(_y_batch[::extra_stride])

    _strided_fetch = getattr(cached_operand, "strided", None)

    def _op_rows_of(idx: int) -> np.ndarray:
        """One operand's row, subsampled with the y rows (read at the subsample's own rows only when the operand is not memoised: a 500000-row column of a strided frame cost 8 ms to gather, 30000 of its rows 0.5 ms)."""
        if _strided_fetch is not None and _stride_pre > 1:
            _row = _strided_fetch(idx, _stride_pre)
            if _row is None:
                return cast(np.ndarray, cached_operand(idx))  # unresolvable operand: the caller's own None handling
            return cast(np.ndarray, _row[::extra_stride] if extra_stride > 1 else _row)
        _op_full = cached_operand(idx)
        _row = _op_full[::_stride_pre] if _stride_pre > 1 else _op_full
        return cast(np.ndarray, _row[::extra_stride] if extra_stride > 1 else _row)

    # Every scanned pair is scored. The pairs are grouped by the chunks of operands they touch, so a group's operand matrix (at most ``rows_per_block`` rows) is uploaded once and scores all of its
    # pairs in ONE call; with the pairs taken in scan order in blocks of ``budget / (2 rows)`` pairs, a budget below two operand rows (the card nearly full after the earlier stages) meant one pair
    # per call: 188191 calls at 600 columns. The winner is the largest value and, among equal values, the earliest pair in scan order: the pair one call over all pairs would return.
    # the operands of every pair as one (pairs, 2) array: the per-pair Python of the grouping below (a set of all operands, a dict and two index lists per group) was most of this scan's host time
    _ab = _pair_array_of(scan_pks)
    _flat_ab = _ab.ravel()
    _ids_tabled = _flat_ab.size > 0 and int(_flat_ab.min()) >= 0 and int(_flat_ab.max()) <= _FIRST_SEEN_TABLE_MAX_ID
    # a count of distinct ids from a presence table, not the sort of np.unique (1 million operand slots)
    _n_scan_operands = int(np.count_nonzero(np.bincount(_flat_ab))) if _ids_tabled else int(np.unique(_ab).size)
    _budget_pre, _row_pre = _prescan_budget_bytes(_y_batch.shape[0], _dtype_pre)
    _rows_per_block = max(2, int(_budget_pre // max(1, _row_pre)))
    # imported for both uses below: ``fit_bytes`` is also read when the block is large but the rows of all operands exceed the device budget (it was imported only in the small-block branch,
    # and that case raised UnboundLocalError, which the caller turned into a silently skipped prevalence relaxation)
    from .._device_budget import fit_bytes, fit_items

    if _rows_per_block < 64 and _n_scan_operands > _rows_per_block:
        from .._orthogonal_univariate_fe._streamed_gpu_mi import _host_free_bytes

        # the device share is nearly used up: group by the host share and let the dispatcher admit or decline the device for each group
        _host_rows = fit_items(_host_free_bytes(), _row_pre)  # slack-ok: host-memory block; this function's sorts are numpy on operand ids
        _rows_per_block = max(_rows_per_block, _host_rows)
    _chunk = max(1, min(_n_scan_operands, _rows_per_block // 2))
    _groups = _pair_groups_by_chunk(scan_pks, _chunk, _ab.ravel())
    _row_cache: dict = {}
    _cache_rows = _n_scan_operands * _row_pre <= max(_budget_pre, 0) or _n_scan_operands * _row_pre <= fit_bytes(_host_free_bytes_safe())

    def _row_of(idx: int) -> np.ndarray:
        """The subsampled operand row of ``idx`` in the scan dtype (kept for later groups when the rows of all operands fit the budget)."""
        row = _row_cache.get(idx)
        if row is None:
            row = np.asarray(_op_rows_of(idx), dtype=_dtype_pre)
            if _cache_rows:
                _row_cache[idx] = row
        return row

    _corr = np.full(len(scan_pks), -1.0)
    for _key in sorted(_groups):
        _pos_arr = np.asarray(_groups[_key], dtype=np.int64)
        _blk_ab = _ab[_pos_arr]
        # the block's operands in the order of their first appearance over (pair 0 operand 0, pair 0 operand 1, pair 1 operand 0, ...), the row order the per-pair walk built
        if _ids_tabled:
            # first-appearance numbering in one pass over a table (np.unique with return_index sorted every operand slot of the block: 0.28 s at 500000 pairs)
            _blk_flat = np.ascontiguousarray(_blk_ab).ravel()
            _num = _first_seen_numbers_njit(_blk_flat, int(_blk_flat.max()))
            _ops_in_order = np.empty(int(_num.max()) + 1, dtype=np.int64)
            _ops_in_order[_num] = _blk_flat
            _local = _num.reshape(-1, 2)
        else:
            _uniq, _first = np.unique(_blk_ab, return_index=True)
            _by_first = np.argsort(_first, kind="stable")
            _row_num = np.empty(_uniq.size, dtype=np.int64)
            _row_num[_by_first] = np.arange(_uniq.size)
            _local = _row_num[np.searchsorted(_uniq, _blk_ab)]
            _ops_in_order = _uniq[_by_first]
        _blk_rows = [_row_of(int(_i)) for _i in _ops_in_order.tolist()]
        _pair_form_corrs, _ = dispatch_batch_pair_usability_corr(
            _y_batch, np.vstack(_blk_rows), np.ascontiguousarray(_local[:, 0]), np.ascontiguousarray(_local[:, 1]), form_ids=ALL_PAIR_FORM_IDS,
        )
        _corr[_pos_arr] = _pair_form_corrs.max(axis=1)
    return _corr


def _dominant_pair_by_linear_corr_exact(scan_pks, ya_pre, cached_operand):
    """The pair with the highest linear |corr| against the continuous target over EVERY pair of ``scan_pks`` (the earliest in scan order among equal values); ``None`` when no pair scores. The reference of
    :func:`_dominant_pair_by_linear_corr`."""
    if not scan_pks:
        return None
    return scan_pks[int(np.argmax(_scan_best_corrs(scan_pks, ya_pre, cached_operand)))]


#: Rows of the coarse pass of the dominant-pair scan, the margin below the best coarse |corr| within which a pair is rescanned exactly, the pool size from which the coarse pass pays, and the share of the
#: pairs above which the margin keeps too many to be worth it (the exact scan then runs on all).
_COARSE_ROWS = 4000
_COARSE_MARGIN = 0.25
_COARSE_MIN_PAIRS = 20000
_COARSE_MAX_SHARE = 0.2
#: The coarse estimate is trusted only when its own noise is small: the 99.9th percentile of the coarse |corr| over all pairs (about 0.05 for Gaussian columns at ``_COARSE_ROWS`` rows; heavy-tailed columns put a few
#: outlier rows into the subsample and lift it to 0.4) must stay below this value, else the exact scan runs on all pairs.
_COARSE_NOISE_MAX = 0.12


@fe_timed("stage:pair_coarse_keep")
def coarse_pair_form_keep(y_batch: np.ndarray, operand_matrix: np.ndarray, pair_a: Any, pair_b: Any, min_corr: float) -> Optional[np.ndarray]:
    """A boolean mask of the pairs that can still reach ``min_corr`` in their best pair form on all rows, from a coarse pass over about ``_COARSE_ROWS`` rows, or ``None`` (every pair stays) when the pass does not pay
    or cannot be trusted: a small pool, too few rows, coarse values too noisy (heavy-tailed columns) or a margin that keeps more than ``_COARSE_MAX_SHARE`` of the pairs.

    A pair is dropped when its coarse best-form |corr| is below ``min_corr - _COARSE_MARGIN``; the noise of the coarse estimate is a few hundredths for light-tailed columns (the 99.9th percentile of the coarse values over
    all pairs is checked against ``_COARSE_NOISE_MAX``), so a pair at or above ``min_corr`` is kept with a wide safety margin."""
    from ..batch_pair_usability_corr_gpu import ALL_PAIR_FORM_IDS, dispatch_batch_pair_usability_corr

    n_pairs = int(pair_a.shape[0])
    rows = int(y_batch.shape[0])
    stride = rows // _COARSE_ROWS
    if n_pairs < _COARSE_MIN_PAIRS or stride < 2:
        return None
    corrs, _ = dispatch_batch_pair_usability_corr(
        np.ascontiguousarray(y_batch[::stride]), np.ascontiguousarray(operand_matrix[:, ::stride]), pair_a, pair_b, form_ids=ALL_PAIR_FORM_IDS
    )
    coarse = np.asarray(corrs).max(axis=1)
    noise = float(np.quantile(coarse, 0.999))
    if noise > _COARSE_NOISE_MAX:
        log_throttle(logger, "usability_coarse_noisy", logging.INFO, "usability verdicts: coarse |corr| too noisy (99.9th percentile %.3f > %.2f); all %d pairs scored on all rows", noise, _COARSE_NOISE_MAX, n_pairs)
        return None
    keep = coarse >= float(min_corr) - _COARSE_MARGIN
    if int(keep.sum()) > _COARSE_MAX_SHARE * n_pairs:
        log_throttle(logger, "usability_coarse_no_gain", logging.INFO, "usability verdicts: the margin keeps %d of %d pairs; all pairs scored on all rows", int(keep.sum()), n_pairs)
        return None
    log_throttle(logger, "usability_coarse_used", logging.INFO, "usability verdicts: coarse pass over %d pairs (stride %d, noise %.3f), %d scored on all rows", n_pairs, stride, noise, int(keep.sum()))
    return np.asarray(keep)


def _dominant_pair_by_linear_corr(scan_pks, ya_pre, cached_operand):
    """The pair with the highest linear |corr| against the continuous target; ``None`` when no pair scores.

    The exact scan (:func:`_dominant_pair_by_linear_corr_exact`) costs a pass of the batched usability kernel over all pairs (17 s of the 100000 x 1000 fit). On a wide pool most pairs are noise and the dominant one
    stands far above them, so a coarse pass over about ``_COARSE_ROWS`` rows keeps the pairs within ``_COARSE_MARGIN`` of the best coarse value (twice the noise of such an estimate several times over) and the
    exact scan runs on those alone; when the coarse values are noisy (heavy-tailed columns), when the margin keeps more than ``_COARSE_MAX_SHARE`` of the pairs (a pool without a clear leader) or when the pool is small, the exact scan runs on all pairs. The winner is the one of the
    exact scan whenever it is among the kept pairs."""
    from .._fe_usability_signal import _corr_stride

    n_pairs = len(scan_pks)
    rows = int(ya_pre.shape[0]) // _corr_stride(int(ya_pre.shape[0]))
    coarse_stride = rows // _COARSE_ROWS
    if n_pairs < _COARSE_MIN_PAIRS or coarse_stride < 2:
        return _dominant_pair_by_linear_corr_exact(scan_pks, ya_pre, cached_operand)
    coarse = _scan_best_corrs(scan_pks, ya_pre, cached_operand, extra_stride=coarse_stride)
    noise = float(np.quantile(coarse, 0.999))
    if noise > _COARSE_NOISE_MAX:  # heavy tails: the coarse values are not an estimate of the full-row ones
        log_throttle(logger, "dominant_pair_coarse_noisy", logging.INFO, "dominant-pair scan: coarse |corr| too noisy (99.9th percentile %.3f > %.2f); exact scan of all %d pairs", noise, _COARSE_NOISE_MAX, n_pairs)
        return _dominant_pair_by_linear_corr_exact(scan_pks, ya_pre, cached_operand)
    kept = np.flatnonzero(coarse >= float(coarse.max()) - _COARSE_MARGIN)
    if kept.size > _COARSE_MAX_SHARE * n_pairs:
        log_throttle(logger, "dominant_pair_coarse_no_leader", logging.INFO, "dominant-pair scan: the margin keeps %d of %d pairs (best coarse %.3f); exact scan of all pairs", int(kept.size), n_pairs, float(coarse.max()))
        return _dominant_pair_by_linear_corr_exact(scan_pks, ya_pre, cached_operand)
    log_throttle(logger, "dominant_pair_coarse_used", logging.INFO, "dominant-pair scan: coarse pass over %d pairs (stride %d, noise %.3f, best %.3f), exact rescan of %d", n_pairs, coarse_stride, noise, float(coarse.max()), int(kept.size))
    sub = [scan_pks[int(i)] for i in kept]
    return _dominant_pair_by_linear_corr_exact(sub, ya_pre, cached_operand)


@fe_timed("stage:pair_relax_prescan")
def _maybe_relax_prevalence_for_tail_concentrated_pool(
    *, self, cached_MIs, numeric_vars_to_consider, data, num_fs_steps, verbose,
    fe_min_pair_mi_prevalence, cached_operand, sorted_pairs=None, sort_dict_by_value=None, pair_table=None,
):
    """TAIL-CONCENTRATION FIRST-SWEEP PREVALENCE RELAXATION. A co-signal half whose pair joint MI is only marginally above its (high) marginal sum - the F2 (c,d)
    ``mul(log(c),sin(d))`` half, ratio ~1.24/1.20 < the strict 1.05 bar - FAILS the strict pair-MI prevalence gate and never enters the FIRST FE sweep's prospective
    pool; today it builds ONLY in the adaptive-threshold RETRY, which fires solely when the first sweep yields ZERO features and then REPLACES (not merges) the
    pass. When a TAIL-CONCENTRATED pair is present (e.g. the outlier a/b half), the usability winner-promotion below makes the first sweep emit that half, so the
    retry is skipped and the co-signal half never builds in the SAME sweep - leaving C2 additive-fusion (which fuses two disjoint-token engineered halves) nothing
    to fuse.
    FIX: when usability admission is on AND a RANK-AWARE tail-concentrated pair exists in this pool (linear
    |corr(continuous y)| high AND genuinely pairwise AND its RANK association COLLAPSED - the outlier
    signature, FALSE for balanced canonical / the 4 passing profiles where rank and linear AGREE), rebind ``fe_min_pair_mi_prevalence`` to the SAME relaxed value
    the adaptive retry uses (``max(1.001, bar * fe_adaptive_relax_factor)``). The rest of the caller is then byte-identical to a retry call with that value, so BOTH
    the promoted tail half AND the co-signal half enter one sweep's pool and both build for fusion. No tail-concentrated pair -> the bar is untouched
    (byte-identical). The maxT floor + every downstream FE gate still apply. Best-effort: any failure keeps the strict bar (returns the input unchanged). Returns
    the (possibly relaxed) ``fe_min_pair_mi_prevalence``."""
    try:
        if not (bool(getattr(self, "fe_pair_usability_admission_enable", True)) and int(num_fs_steps) == 0):
            return fe_min_pair_mi_prevalence
        _yc_pre = getattr(self, "_fe_prewarp_y_continuous_", None)
        if _yc_pre is None or len(_yc_pre) != data.shape[0]:
            return fe_min_pair_mi_prevalence
        _ya_pre = np.asarray(_yc_pre, dtype=_crit_np_dtype()).reshape(-1)
        _min_corr_pre = float(getattr(self, "fe_pair_usability_admission_min_corr", 0.6))
        _margin_pre = float(getattr(self, "fe_pair_usability_admission_pairness_margin", 1.05))
        _rank_frac_pre = float(getattr(self, "fe_pair_usability_admission_rank_frac", 0.7))
        _max_prescan = int(getattr(self, "fe_pair_usability_prescan_max_pairs", None) or 0)  # 0 = scan every pair, in memory-sized blocks
        # DOMINANT-PAIR GATE (specificity): fire ONLY if the pool's dominant pair - the one with
        # the highest linear |corr(continuous y)| - is rank-collapsed. A small divisor operand makes
        # SPURIOUS forms (e.g. d/b ~ 1/b, which tracks an a**2/b target while d is noise) look tail-
        # concentrated on lower-|corr| pairs; those must NOT trigger the relaxation and disrupt cases
        # the existing path already fuses. The GENUINE tail-concentrated half is the dominant-|corr|
        # pair (a**2/b tracks y at |corr| ~0.99), so gating on the max-|corr| pair keeps the relaxation
        # specific: it fires for with_outliers (dominant (a,b) rank-collapsed) but NOT for a balanced /
        # naturally-heavy-tailed user case where the dominant ratio tracks y in rank too (rank ~ linear).
        _pool_tail_concentrated = False
        _dom_p0, _dom_p1, _dom_cp, _dom_pk = None, None, -1.0, None
        # BATCHED: the pre-fix version called _usability_form_corrs once per scanned pair in a serial Python loop - measured 4.2-4.9x SLOWER at prescan-representative
        # scale (2k-30k pairs) than collecting the pool first and dispatching ONE batched call (batch_pair_usability_corr_gpu's njit(parallel=True) backend, prange over
        # the flattened (pair, form) index - see bench_batch_pair_usability_corr_gpu.py). Bit-identical: same per-pair two-pass reduction, same 5 pair-forms, same
        # np.argmax first-on-tie semantics as the original loop's strict `>` comparison (numpy argmax also returns the FIRST occurrence of the max).
        # dispatch_batch_pair_usability_corr's un-forced default is the warp-coalesced CUDA kernel when CUDA is available (measured 3.96-4.52x faster than CPU; see that
        # module's docstring), and it honors the MLFRAME_DISABLE_GPU / CUDA_VISIBLE_DEVICES opt-out. Scan candidates in DESCENDING joint-MI order (a principled importance
        # proxy for "how likely is this the pool's dominant pair"), not raw cached_MIs insertion order (batch-precompute chunks, then legacy-sweep entries, then any
        # GBM/gradient-seeded additions - an accident of WHEN a pair was computed, not how relevant it is). For a pool wider than fe_pair_usability_prescan_max_pairs the
        # old insertion-order scan could silently miss the actual
        # highest-|corr| dominant pair if it happened to be computed late, weakening the "fires only for the
        # pool's genuinely dominant pair" specificity this function's docstring claims. sort_dict_by_value's default is ASCENDING, so the highest-MI pairs are at the END.
        _scan_pks = _collect_prescan_pair_keys(
            cached_MIs, sorted_pairs, sort_dict_by_value, numeric_vars_to_consider, cached_operand, _ya_pre.shape[0], _max_prescan, pair_table=pair_table
        )
        if _scan_pks:
            _dom_pk = _dominant_pair_by_linear_corr(_scan_pks, _ya_pre, cached_operand)
            if _dom_pk is not None:
                _dom_p0 = cached_operand(_dom_pk[0])
                _dom_p1 = cached_operand(_dom_pk[1])
        if _dom_p0 is not None and _dom_p1 is not None and _pair_is_tail_concentrated_rankaware(
            _ya_pre, _dom_p0, _dom_p1,
            min_corr=_min_corr_pre, pairness_margin=_margin_pre, max_rank_frac=_rank_frac_pre,
        ):
            _pool_tail_concentrated = True
        if _pool_tail_concentrated:
            _relax = float(getattr(self, "fe_adaptive_relax_factor", 0.9))
            _relaxed_bar = max(1.001, float(fe_min_pair_mi_prevalence) * _relax)
            if _relaxed_bar < float(fe_min_pair_mi_prevalence):
                if verbose >= 2:
                    logger.info(
                        "Tail-concentrated pair detected in the pool; relaxing first-sweep pair-MI "
                        "prevalence %.3f -> %.3f so the co-signal half builds in the SAME sweep for C2 fusion.",
                        float(fe_min_pair_mi_prevalence), _relaxed_bar,
                    )
                return _relaxed_bar
        return fe_min_pair_mi_prevalence
    except Exception as e:  # nosec B110 - optional/best-effort path, rationale documented
        # visible: a failure here changes which pairs are admitted (the relaxation is skipped), so it must not pass at debug level
        log_throttle(
            logger, "relaxed_prevalence_failed", logging.WARNING, "relaxed prevalence-bar computation failed (%s: %s); the strict bar is kept", type(e).__name__, e,
        )
        return fe_min_pair_mi_prevalence  # any failure keeps the strict prevalence bar (byte-identical)


def _get_col_codes_i64(data, col_idx: int, cache: "dict | None") -> np.ndarray:
    """Contiguous int64 codes for one column of ``data``, memoized per column index when ``cache`` is given. ``data[:, col_idx]`` on a row-major 2D array is never
    contiguous (column stride skips every other column), so ``np.ascontiguousarray`` on it is a REAL copy every call, not the near-free no-op it is on an
    already-contiguous 1-D array. A small set of bootstrap/anchor columns gets paired against many different partner columns across the prevalence-gate pre-pass
    (found live, wellbore-50k cProfile:
    41902 ``ascontiguousarray`` calls / 22.7s tottime here, confirmed by microbench that a column-slice copy costs ~1ms vs ~0.4us for an already-contiguous array) -
    caching collapses the repeats onto one copy per distinct column actually touched within the pre-pass."""
    if cache is None:
        return np.ascontiguousarray(data[:, int(col_idx)], dtype=np.int64)
    cached = cache.get(col_idx)
    if cached is None:
        cached = np.ascontiguousarray(data[:, int(col_idx)], dtype=np.int64)
        cache[col_idx] = cached
    return cached


def _resolve_pair_prevalence_gate(
    raw_vars_pair, pair_mi, ind_elems_mi_sum, *,
    self, data, classes_y, _pair_resident, _pair_mm_bias, _pair_maxt_floor,
    _synergy_added_idx, fe_min_pair_mi_prevalence, _synergy_prev_resolved, _prevalence_debias_auto,
    _col_codes_cache=None, single_mis=(0.0, 0.0), conditional_gate=None, relax_verdicts=None,
):
    """Pure (no side effects on ``vars_usage_counter`` / ``prospective_pairs`` / the rejection ledger) resolution of the prevalence + order-2 maxT gate state for ONE
    pair - factored out of the main loop (explicit kwargs, no closure capture, matching this module's own stated design) so the usability-admission pre-pass (which
    needs to know, for every pair, whether it will reach the usability gate) and the main loop itself always agree bit-for-bit, computed once each, never twice:
    neither this function's inputs nor its output depend on anything that changes DURING the main loop (``vars_usage_counter`` is write-only from this function's
    perspective), so evaluating it once, ahead of time, and caching the result is exactly equivalent to evaluating it inline per pair.

    SYNERGY pairs (>=1 bootstrap-added operand) must clear a STRICTER uplift bar than selected-selected
    pairs: their operands are unselected (usually noise), and adding one as a 2nd joint dimension inflates
    the finite-sample joint MI by ~5-15% bias, which would clear the lenient 1.05 gate and inject a spurious feature (observed regressing F-MONO). Genuine synergy
    has joint MI far above the marginal sum, so the stricter bar keeps it.

    ASYMMETRIC-SYNERGY RELAXATION (2026-06-24, DOMINANT-CAPTURE fix for the F2 ``mul(log(c),sin(d))`` half). The strict 1.5 synergy bar exists to suppress the
    finite-sample JOINT-MI bias inflation that lets a TWO-NOISE-operand synergy pair clear the lenient 1.05 gate. But it also blocks a GENUINE asymmetric synergy
    half: the F2 (c,d) pair has exactly ONE bootstrap operand (c), whose own MARGINAL MI is ~0 (E[sin(d)]~=0 zeroes MI(c;y)), yet log(c) carries real CONDITIONAL
    signal jointly with d. Its joint ratio (~1.13) clears 1.05 but fails 1.5, so the clean c/d half is never built and C2 has nothing to fuse. Relax to the REGULAR
    1.05 bar ONLY for an asymmetric pair (exactly one bootstrap operand) whose bootstrap operand's CONDITIONAL signal given the partner is GENUINE - a leak-safe
    held-out test, NOT a marginal-only heuristic. A marginal-only gate cannot separate the real (c,d) half from a noise cross-mix
    like canonical's (c,e): BOTH have a ~0-marginal bootstrap operand. The discriminator is CMI(boot; y |
    partner) vs its conditional-permutation null: genuine synergy clears the null by a wide margin (F2
    (c,d): CMI 0.020 vs floor 0.004, excess 0.018) while a noise operand sits ON the null (canonical (c,e):
    CMI 0.004 vs floor 0.004, excess 0.003). Require the CMI to clear the null AND its excess over the null mean to be at least the null FLOOR magnitude (a
    chance-fluctuation scale) - (c,d) excess 0.018 >= floor 0.004 PASSES, (c,e) excess 0.003 < floor 0.004 FAILS. Best-effort: any error leaves the strict 1.5 bar
    in place (no relaxation), so canonical is never loosened on failure."""
    _mm_pair_bias = _pair_mm_bias.get(tuple(sorted(raw_vars_pair)), 0.0)
    _pair_mi_floor_cmp = pair_mi - _mm_pair_bias
    _is_synergy_pair = bool(_synergy_added_idx) and (raw_vars_pair[0] in _synergy_added_idx or raw_vars_pair[1] in _synergy_added_idx)
    _prev_thresh = fe_min_pair_mi_prevalence
    if _is_synergy_pair:
        _prev_thresh = max(fe_min_pair_mi_prevalence, _synergy_prev_resolved)
        _idx0, _idx1 = raw_vars_pair[0], raw_vars_pair[1]
        _b0 = _idx0 in _synergy_added_idx
        _b1 = _idx1 in _synergy_added_idx
        if _b0 != _b1 and relax_verdicts is not None and raw_vars_pair in relax_verdicts:
            if relax_verdicts[raw_vars_pair]:  # decided by the batched pre-pass (same CMI, same null, same seed)
                _prev_thresh = fe_min_pair_mi_prevalence
        elif _b0 != _b1:  # exactly one bootstrap operand -> asymmetric
            _boot_idx = _idx0 if _b0 else _idx1
            _partner_idx = _idx1 if _b0 else _idx0
            try:
                from .._fe_cmi_redundancy_gate import _conditional_perm_null
                from .._mi_greedy_cmi_fe import _cmi_from_binned
                _bcodes = _get_col_codes_i64(data, _boot_idx, _col_codes_cache)
                _pcodes = _get_col_codes_i64(data, _partner_idx, _col_codes_cache)
                _yc = np.ascontiguousarray(classes_y, dtype=np.int64)
                # SCORING SUBSAMPLE. This bootstrap-prevalence relaxation runs an observed CMI + a within-stratum permutation null on the FULL 1M pair codes - one of the top
                # _conditional_perm_null callers (~2.4s at 1M). The prevalence-relax verdict is a wide-margin CMI/floor DECISION, selection-equivalent under a large strided
                # subsample: cap the candidate, partner, and y TOGETHER (aligned rows) above MLFRAME_PAIR_NULL_MAX_ROWS (default 250k, 0=full-n) so the observed CMI + null decide
                # on one consistent slice.
                _pn_max = env_int("MLFRAME_PAIR_NULL_MAX_ROWS", 250000, minimum=0)
                _pn_n = int(_bcodes.shape[0])
                if _pn_max > 0 and _pn_n > _pn_max:
                    _pn_st = int(_pn_n // _pn_max)
                    if _pn_st > 1:
                        _bcodes = np.ascontiguousarray(_bcodes[::_pn_st])
                        _pcodes = np.ascontiguousarray(_pcodes[::_pn_st])
                        _yc = np.ascontiguousarray(_yc[::_pn_st])
                # RESIDENT bootstrap-operand candidate (scored x) -> no re-upload; partner stays host z.
                _bcand = _resident_cand(_bcodes) if _pair_resident else _bcodes
                # kx/kz from the HOST code columns (numpy .max, no device sync): _bcand's resident codes share _bcodes' cardinality, so passing it skips the device int(dx.max())
                # read in _cmi_from_binned_cupy (the observed CMI's dominant per-pair scalar sync).
                _kx = (int(_bcodes.max()) + 1) if _bcodes.size else 1
                _kz = (int(_pcodes.max()) + 1) if _pcodes.size else 1
                _cmi_obs = float(_cmi_from_binned(_bcand, _yc, _pcodes, kx=_kx, kz=_kz))
                _cfloor, _cnull_mean = _conditional_perm_null(
                    _bcand, _yc, _pcodes,
                    seed=int(getattr(self, "random_seed", 0) or 0) + 6271 * int(_boot_idx) + int(_partner_idx),
                )
                if _cmi_obs > _cfloor and (_cmi_obs - _cnull_mean) >= _cfloor:
                    _prev_thresh = fe_min_pair_mi_prevalence
            except Exception as e:  # nosec B110 - optional/best-effort path, rationale documented
                logger.debug("permutation-null prevalence check failed, keeping the strict 1.5 bar: %s", e)
    # ORDER-2 maxT floor (computed once above) applied IN ADDITION to the per-pair prevalence gate: the pair's JOINT MI must clear the pool's permutation-null max as
    # well, rejecting best-of-p chance-max noise pairs the per-pair prevalence bar misses. No-op when floor==0.0. ``_pair_mi_floor_cmp`` is the MM-debiased joint MI
    # (IRON RULE, see above). GUARDED "auto": compare the MM-DEBIASED pair MI against the same ratio bar - tightens the gate by the per-pair finite-sample bias, never
    # loosens. Default (explicit float) uses the raw pair_mi -> byte-identical.
    _obs_for_prevalence = _pair_mi_floor_cmp if _prevalence_debias_auto else pair_mi
    _passes_prevalence = _obs_for_prevalence > ind_elems_mi_sum * _prev_thresh
    _passes_maxt = _pair_mi_floor_cmp >= _pair_maxt_floor
    # The floor is the chance-max of a pair's joint MI over the pool. When one operand clears it on its own (a selected composite), every partner clears it too, so the joint MI is no evidence for
    # the PAIR: the weaker operand must stand out, as the best of all the candidate partners, in the information it carries beyond the stronger one.
    if _passes_prevalence and _passes_maxt and conditional_gate is not None and _pair_maxt_floor > 0.0 and max(single_mis) >= _pair_maxt_floor:
        _strong, _weak = (0, 1) if single_mis[0] >= single_mis[1] else (1, 0)
        try:
            _passes_maxt = conditional_gate.clears(raw_vars_pair[_weak], raw_vars_pair[_strong])
        except Exception as e:  # nosec B110 - optional/best-effort path, rationale documented
            logger.debug("family-wise partner test failed, keeping the floor verdict: %s", e)
    return _passes_prevalence, _passes_maxt, _is_synergy_pair, _prev_thresh, _pair_mi_floor_cmp
