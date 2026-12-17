"""One definition of an integer column for the integer-structure FE sweeps (pairwise modular, integer lattice), and one list of them per frame.

An integer column is an integer dtype, a float column whose values are all whole numbers, or a float column measured with a little noise: its values cluster at integers
(mean distance to the nearest integer at most ``NEAR_INT_MEAN_DIST``; a continuous column spreads evenly, mean 0.25) and take at least two distinct rounded values. The sweeps work
on the ROUNDED values (``to_int64``), never on truncated ones.

The eligibility test reads every column once, which costs seconds on a million-row frame, and both sweeps run in the same fit. ``eligible_integer_columns`` therefore
remembers its answer per frame (a small LRU keyed by the frame identity, shape, column names and a fingerprint of 64 evenly spaced rows), so the second sweep gets the list
for free. The decision for a noisy column is made on at most ``NEAR_INT_DECISION_ROWS`` evenly spaced rows: it classifies the column, it does not select among candidates.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Any, Optional, Sequence, cast

import numpy as np

from ._kernel_types import has_ctype

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover - numba is a hard dependency; the fallback keeps the module importable
    from mlframe._numba_fallback import njit, prange

logger = logging.getLogger(__name__)

NEAR_INT_MEAN_DIST = 0.12
NEAR_INT_MIN_ROWS = 50
NEAR_INT_DECISION_ROWS = 20_000
_EXACT_PROBE_ROWS = 2_000  # a float column with a fractional value among its first rows is not exactly integer; the full pass runs only for the survivors
_CACHE_SIZE = 4

__all__ = ["NEAR_INT_MEAN_DIST", "eligible_integer_columns", "is_integer_col", "is_integer_like_col", "to_int64"]


def is_integer_col(x: np.ndarray) -> bool:
    """True iff x is integer-typed OR exactly-integer-valued float (no fractional part), finite."""
    a = np.asarray(x)
    if np.issubdtype(a.dtype, np.integer):
        return True
    if not np.issubdtype(a.dtype, np.floating):
        return False
    head = a[:_EXACT_PROBE_ROWS]
    head = head[np.isfinite(head)]
    if head.size and not np.all(head == np.floor(head)):
        return False  # decided on the first rows; the common non-integer float column costs a probe, not a full pass
    finite = a[np.isfinite(a)]
    return bool(finite.size > 0 and np.all(finite == np.floor(finite)))


def is_integer_like_col(x: np.ndarray) -> bool:
    """True iff ``is_integer_col`` or the float values sit within noise of integers (see the module docstring) and take at least two distinct rounded values."""
    if is_integer_col(x):
        return True
    a = np.asarray(x)
    if not np.issubdtype(a.dtype, np.floating):
        return False
    if a.shape[0] > NEAR_INT_DECISION_ROWS:
        a = a[:: int(np.ceil(a.shape[0] / NEAR_INT_DECISION_ROWS))]
    finite = a[np.isfinite(a)]
    if finite.size < NEAR_INT_MIN_ROWS:
        return False
    rounded = np.rint(finite)
    return bool(float(np.mean(np.abs(finite - rounded))) <= NEAR_INT_MEAN_DIST and rounded.max() > rounded.min())


@njit(parallel=True, cache=True, nogil=True)
def _integer_like_verdicts_njit(M, cols, head_rows, step, min_rows, mean_dist, out):  # pragma: no cover - njit
    """``is_integer_like_col(M[:, cols[t]])`` into ``out[t]`` for a float matrix, one column per thread: the head probe and the full exactness pass of ``is_integer_col``, then the
    mean distance to the nearest integer and the spread of the rounded values over every ``step``-th row (accumulated in double)."""
    n = M.shape[0]
    for t in prange(cols.size):
        j = cols[t]
        exact = True
        for i in range(min(head_rows, n)):
            v = M[i, j]
            if np.isfinite(v) and v != np.floor(v):
                exact = False
                break
        if exact:
            seen = False
            for i in range(n):
                v = M[i, j]
                if np.isfinite(v):
                    seen = True
                    if v != np.floor(v):
                        exact = False
                        break
            if exact and seen:
                out[t] = True
                continue
        cnt = 0
        dist = 0.0
        lo = np.inf
        hi = -np.inf
        for i in range(0, n, step):
            v = M[i, j]
            if np.isfinite(v):
                r = np.rint(v)
                dist += abs(v - r)
                cnt += 1
                lo = min(lo, r)
                hi = max(hi, r)
        out[t] = cnt >= min_rows and dist / cnt <= mean_dist and hi > lo


def _integer_like_verdicts(M: np.ndarray, cols: "Sequence[int]") -> "list[bool]":
    """``[is_integer_like_col(M[:, j]) for j in cols]`` for a float32 / double matrix in one parallel pass (0.3 ms of numpy calls per column before, 1000 columns per sweep)."""
    n = M.shape[0]
    step = int(np.ceil(n / NEAR_INT_DECISION_ROWS)) if n > NEAR_INT_DECISION_ROWS else 1
    out = np.zeros(len(cols), dtype=np.bool_)
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    with parallel_kernel_entry():
        _integer_like_verdicts_njit(M, np.asarray(cols, dtype=np.int64), _EXACT_PROBE_ROWS, step, NEAR_INT_MIN_ROWS, NEAR_INT_MEAN_DIST, out)
    return [bool(v) for v in out.tolist()]


def to_int64(x: Any) -> np.ndarray:
    """The column as int64 codes: floats are ROUNDED to the nearest integer (a noisy integer column), not truncated; exact integers are unchanged."""
    a = np.asarray(x)
    if np.issubdtype(a.dtype, np.floating):
        with np.errstate(invalid="ignore"):  # NaN / inf rows become INT64_MIN; the replay functions mask them to NaN afterwards
            return cast(np.ndarray, np.rint(a).astype(np.int64))
    return cast(np.ndarray, a.astype(np.int64))


# keyed by the frame's CONTENT fingerprint (not id(X), which a new frame can reuse), guarded by a lock: the get-or-compute-or-evict sequence is one critical section
_cache: "OrderedDict[tuple, dict]" = OrderedDict()
_cache_lock = threading.Lock()


def _fingerprint(X: Any, columns: Sequence[str]) -> bytes:
    """A cheap fingerprint of the frame's values: 64 evenly spaced rows of every column, hashed."""
    n = len(X)
    idx = np.linspace(0, n - 1, num=min(n, 64)).astype(np.int64) if n else np.zeros(0, dtype=np.int64)
    h = 0
    for c in columns:
        h = hash((h, np.asarray(X[c])[idx].tobytes()))
    return h.to_bytes(8, "little", signed=True)


_SUM_ROW_CHUNKS = 32  # row ranges of a row-major matrix summed in parallel, each into its own partial sums


@njit(cache=True, nogil=True, parallel=True)
def _word_sums_by_column_njit(W: np.ndarray, out: np.ndarray) -> None:
    """``out[j]`` = the wrap-around uint64 sum of column ``j`` of the unsigned word matrix ``W`` (column-major: one column per thread, read contiguously)."""
    n, k = W.shape
    for j in prange(k):
        s = np.uint64(0)
        for i in range(n):
            s += np.uint64(W[i, j])
        out[j] = s


@njit(cache=True, nogil=True, parallel=True)
def _word_sums_by_row_chunks_njit(W: np.ndarray, out: np.ndarray) -> None:
    """:func:`_word_sums_by_column_njit` for a row-major ``W``: row ranges in parallel into partial sums, each row read in order, then the partials added (exact modulo 2**64)."""
    n, k = W.shape
    step = max(1, (n + _SUM_ROW_CHUNKS - 1) // _SUM_ROW_CHUNKS)
    part = np.zeros((_SUM_ROW_CHUNKS, k), dtype=np.uint64)
    for c in prange(_SUM_ROW_CHUNKS):
        for i in range(c * step, min(n, (c + 1) * step)):
            for j in range(k):
                part[c, j] += np.uint64(W[i, j])
    for j in range(k):
        s = np.uint64(0)
        for c in range(_SUM_ROW_CHUNKS):
            s += part[c, j]
        out[j] = s


def _matrix_column_checksums(M: np.ndarray) -> "list[int]":
    """:func:`_column_checksum` of every column of the 2-D numeric matrix ``M`` (kind ``iufb``, item size 1/2/4/8), in one parallel pass over its memory without a copy."""
    W = M.view(f"u{M.dtype.itemsize}")
    out = np.empty(M.shape[1], dtype=np.uint64)
    if W.flags.c_contiguous and not W.flags.f_contiguous:
        _word_sums_by_row_chunks_njit(W, out)
    else:
        _word_sums_by_column_njit(W if W.flags.f_contiguous else np.asfortranarray(W), out)
    return [int(v) for v in out.tolist()]


def _matrix_fingerprint(M: np.ndarray) -> bytes:
    """:func:`_fingerprint` of the frame whose single numeric block is ``M`` (the same integer: the same 64 rows of every column, hashed in the same order), from one row gather."""
    n = M.shape[0]
    idx = np.linspace(0, n - 1, num=min(n, 64)).astype(np.int64) if n else np.zeros(0, dtype=np.int64)
    G = np.asfortranarray(M[idx])
    h = 0
    for j in range(G.shape[1]):
        h = hash((h, G[:, j].tobytes()))
    return h.to_bytes(8, "little", signed=True)


def _column_checksum(a: np.ndarray) -> int:
    """A wrap-around sum of the column's value words (one pass over the memory, no copy for a contiguous array): it changes when any value changes, whatever the 64 sampled rows of the frame fingerprint say."""
    a = np.ascontiguousarray(a)
    if a.dtype.itemsize not in (1, 2, 4, 8) or a.dtype.kind not in "iufb":
        return hash(a.tobytes()) if a.dtype.kind != "O" else hash(tuple(a.tolist()))
    return int(np.add.reduce(a.view(f"u{a.dtype.itemsize}"), dtype=np.uint64))


def eligible_integer_columns(X: Any, cols: Optional[Sequence[str]] = None) -> list[str]:
    """The columns of ``X`` (restricted to ``cols`` when given, order kept) that are integer columns by ``is_integer_like_col``.

    The answer is remembered per frame, so the second integer-structure sweep of a fit reads it instead of scanning the columns again.
    """
    columns = list(X.columns)
    wanted = columns if cols is None else [c for c in cols if c in X.columns]
    from ._mrmr_fingerprints import _single_block_matrix

    M = _single_block_matrix(X)  # one numeric block: the checksums and the fingerprint read it in place of one pandas column lookup per column
    if M is not None and M.dtype.itemsize not in (1, 2, 4, 8):
        M = None
    key = (len(X), tuple(columns), _fingerprint(X, columns) if M is None else _matrix_fingerprint(M))
    sums = None
    if M is not None:
        pos = {c: j for j, c in enumerate(columns)}
        all_sums = _matrix_column_checksums(M)
        sums = {c: all_sums[pos[c]] for c in wanted}
    with _cache_lock:
        known = _cache.get(key)
        if known is None:
            known = {}
            _cache[key] = known
            while len(_cache) > _CACHE_SIZE:
                _cache.popitem(last=False)  # evict-ok: a miss only recomputes the per-column answers, nothing is pending in an evicted entry
        else:
            _cache.move_to_end(key)
        batch: "dict[str, bool]" = {}
        if sums is not None and M is not None and has_ctype(M.dtype):
            missing = [c for c in wanted if known.get(c) is None or known[c][0] != sums[c]]
            if missing:
                batch = dict(zip(missing, _integer_like_verdicts(M, [pos[c] for c in missing])))
        result = []
        for c in wanted:
            # the frame fingerprint samples 64 rows, so a frame that agrees there but differs elsewhere reaches this entry: the verdict is kept with the checksum of the whole column it was computed on
            if sums is None:
                values = np.asarray(X[c])
                checksum = _column_checksum(values)
            else:
                values = None
                checksum = sums[c]
            hit = known.get(c)
            if hit is None or hit[0] != checksum:
                verdict = batch[c] if c in batch else is_integer_like_col(np.asarray(X[c]) if values is None else values)
                hit = known[c] = (checksum, verdict)
            if hit[1]:
                result.append(c)
    return result
