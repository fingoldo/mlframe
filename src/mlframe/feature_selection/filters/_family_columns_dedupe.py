"""Distinct partitions of a family of integer-coded candidates.

The family-wise tests (null maximum over every candidate, Bonferroni sum over every candidate) depend on the SET of distinct partitions the code columns induce: a column that induces the same
partition of the rows as another one (monotone transforms of the same operands share their rank codes, a decreasing one reverses them) has the same MI under every label permutation, so it can
neither raise the null maximum nor add an independent chance to exceed the observed value. Dropping the repeats before the test gives the same null maximum and a Bonferroni sum over the
distinct events.
"""

from __future__ import annotations

import numpy as np
from numba import config as numba_config
from numba import njit, prange

from mlframe._numba_parallel_guard import parallel_kernel_entry

__all__ = ["unique_columns"]


@njit(cache=True, parallel=True, nogil=True)
def _partition_hashes(cols: np.ndarray, n_codes: int) -> np.ndarray:
    """FNV-1a hash of the first-appearance relabelling of every row of ``cols`` ``(K, n)`` (rows with the same partition get the same hash)."""
    k, n = cols.shape
    out = np.empty(k, dtype=np.uint64)
    for j in prange(k):
        label = np.full(n_codes, -1, dtype=np.int64)
        nxt = 0
        h = np.uint64(14695981039346656037)
        for i in range(n):
            c = cols[j, i]
            if label[c] < 0:
                label[c] = nxt
                nxt += 1
            h = (h ^ np.uint64(label[c])) * np.uint64(1099511628211)
        out[j] = h
    return out


@njit(cache=True, parallel=True, nogil=True)
def _same_partition_as_representative(cols: np.ndarray, rep: np.ndarray, n_codes: int) -> bool:
    """True when row ``j`` induces the same partition as row ``rep[j]`` for every ``j`` (guards against a hash collision): the codes of the two rows map to each other one to one."""
    k, n = cols.shape
    bad = np.zeros(k, dtype=np.bool_)
    for j in prange(k):
        r = rep[j]
        if r == j:
            continue
        fwd = np.full(n_codes, -1, dtype=np.int64)
        back = np.full(n_codes, -1, dtype=np.int64)
        for i in range(n):
            a = cols[j, i]
            b = cols[r, i]
            if fwd[a] < 0 and back[b] < 0:
                fwd[a] = b
                back[b] = a
            elif fwd[a] != b or back[b] != a:
                bad[j] = True
                break
    return not bad.any()


_FNV_OFFSET = np.uint64(14695981039346656037)
_FNV_PRIME = np.uint64(1099511628211)


def _partition_hashes_numpy(cols: np.ndarray, n_codes: int) -> np.ndarray:
    """Byte-identical to :func:`_partition_hashes`, vectorised across the K rows (one numpy step per sample, not per element).

    Used when numba is disabled (``NUMBA_DISABLE_JIT=1``), where the njit body would run as a pure-Python element loop. The first-appearance
    relabelling is kept per row in a ``(K, n_codes)`` table; each step looks up every row's label for its current code at once.
    """
    k, n = cols.shape
    rows = np.arange(k)
    label = np.full((k, n_codes), -1, dtype=np.int64)
    nxt = np.zeros(k, dtype=np.int64)
    h = np.full(k, _FNV_OFFSET, dtype=np.uint64)
    for i in range(n):
        c = cols[:, i].astype(np.int64)
        cur = label[rows, c]
        new = cur < 0
        if new.any():
            nr = rows[new]
            label[nr, c[new]] = nxt[nr]
            nxt[nr] += 1
            cur = label[rows, c]
        h = (h ^ cur.astype(np.uint64)) * _FNV_PRIME
    return h


def _same_partition_numpy(cols: np.ndarray, rep: np.ndarray) -> bool:
    """Byte-identical verdict to :func:`_same_partition_as_representative`, vectorised per row.

    Row ``j`` and its representative induce the same partition iff the code pairs ``(cols[j, i], cols[rep[j], i])`` form a bijection, i.e. the
    number of distinct pairs equals the number of distinct codes on each side.
    """
    k, _ = cols.shape
    for j in range(k):
        r = int(rep[j])
        if r == j:
            continue
        a = cols[j].astype(np.int64)
        b = cols[r].astype(np.int64)
        n_pairs = np.unique(a * (int(b.max()) + 1) + b).size
        if n_pairs != np.unique(a).size or n_pairs != np.unique(b).size:
            return False
    return True


def _partition_hashes_dispatch(cols: np.ndarray, n_codes: int) -> np.ndarray:
    """The njit hash, or the vectorised numpy one when numba is disabled (both return the same uint64 values)."""
    if numba_config.DISABLE_JIT:
        return _partition_hashes_numpy(cols, n_codes)
    return _partition_hashes(cols, n_codes)


def _same_partition_dispatch(cols: np.ndarray, rep: np.ndarray, n_codes: int) -> bool:
    """The njit verdict, or the vectorised numpy one when numba is disabled (both return the same bool)."""
    if numba_config.DISABLE_JIT:
        return _same_partition_numpy(cols, rep)
    return _same_partition_as_representative(cols, rep, n_codes)


def unique_columns(cols: np.ndarray) -> "tuple[np.ndarray, np.ndarray] | None":
    """``(keep, inverse)``: ``keep`` holds the first row of each group of rows inducing the same partition (in order of first appearance), ``inverse[j]`` is the position in ``keep`` of row ``j``'s group.

    ``None`` when every row has its own partition, a hash collision makes the grouping unsafe, or ``cols`` holds a negative code (codes must be non-negative)."""
    k = int(cols.shape[0])
    if k < 2:
        return None
    cols = np.ascontiguousarray(cols)
    if cols.size == 0 or int(cols.min()) < 0:
        return None  # numba does no bounds check: a negative (missing-sentinel) code would alias the last code slot, so no grouping is attempted
    n_codes = int(cols.max()) + 1
    with parallel_kernel_entry():
        hv = _partition_hashes_dispatch(cols, n_codes)
    order = np.argsort(hv, kind="stable")
    hs = hv[order]
    new_group = np.empty(k, dtype=np.bool_)
    new_group[0] = True
    new_group[1:] = hs[1:] != hs[:-1]
    if bool(new_group.all()):
        return None
    group_of_sorted = np.cumsum(new_group) - 1
    first_row_of_group = order[new_group]  # stable sort: the first row (lowest index) of each hash group
    rep = np.empty(k, dtype=np.int64)
    rep[order] = first_row_of_group[group_of_sorted]
    with parallel_kernel_entry():
        same = _same_partition_dispatch(cols, rep, n_codes)
    if not same:
        return None
    keep = np.flatnonzero(rep == np.arange(k))
    slot = np.full(k, -1, dtype=np.int64)
    slot[keep] = np.arange(keep.shape[0])
    return keep, slot[rep]
