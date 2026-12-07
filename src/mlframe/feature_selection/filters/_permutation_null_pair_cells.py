"""Distinct joint-code counts per pair (the pair-table size the pair floors scale by) and the code-range validation of the pair and triple floors' inputs.

Split out of ``_permutation_null`` (which re-exports every name) so that module stays within the size budget; nothing here depends on it.
"""

from __future__ import annotations

from typing import cast

import numba
import numpy as np
from numba import prange

from mlframe._numba_parallel_guard import parallel_kernel_entry
from mlframe.feature_selection.filters._lazy_host_codes import shape_of

from ._column_gather import gather_columns_cm


@numba.njit(cache=True, nogil=True)
def _pairwise_occupied_joint_k_njit(factors_data, pair_a, pair_b, nbins):
    """njit twin of :func:`_pairwise_occupied_joint_k`: counts the SAME distinct joint
    codes ``a*nbins_b + b`` per pair via a flat boolean ``seen`` buffer of length
    ``nbins_a*nbins_b`` instead of a Python ``set``. BIT-IDENTICAL by construction (it
    enumerates the identical code per row and counts first-occurrences). ~90-240x faster
    than the interpreter set-per-pair loop (bench bench_pairwise_occupied_joint_k.py)."""
    n = factors_data.shape[0]
    n_pairs = pair_a.shape[0]
    out = np.empty(n_pairs, dtype=np.int64)
    for p in range(n_pairs):
        a = pair_a[p]
        b = pair_b[p]
        nb_a = nbins[a]
        nb_b = nbins[b]
        seen = np.zeros(nb_a * nb_b, dtype=np.uint8)
        cnt = 0
        for i in range(n):
            code = factors_data[i, a] * nb_b + factors_data[i, b]
            if seen[code] == 0:
                seen[code] = 1
                cnt += 1
        out[p] = cnt
    return out


@numba.njit(cache=True, nogil=True, parallel=True)
def _occupied_joint_k_cm_njit(columns_cm, slot_a, slot_b, nb_a, nb_b):
    """Occupied joint-bin count of every pair, ``prange``-parallel over pairs, from the pair columns stored column-major (``columns_cm[slot]`` is one contiguous column).

    The same distinct-code count as :func:`_pairwise_occupied_joint_k_njit` (bit-identical: integer counts), made fast by two exact changes: the two columns of a pair are read as
    contiguous rows instead of a stride-``n_columns`` walk through the row-major matrix, and the scan of a pair stops the moment every cell of its ``nb_a * nb_b`` table is occupied
    (a pair of dense columns fills its table within a few thousand rows of the 100000)."""
    n = columns_cm.shape[1]
    n_pairs = slot_a.shape[0]
    out = np.empty(n_pairs, dtype=np.int64)
    for p in prange(n_pairs):
        col_a = columns_cm[slot_a[p]]
        col_b = columns_cm[slot_b[p]]
        width = nb_b[p]
        cells = nb_a[p] * width
        seen = np.zeros(cells, dtype=np.uint8)
        cnt = 0
        for i in range(n):
            code = np.int64(col_a[i]) * width + np.int64(col_b[i])
            if seen[code] == 0:
                seen[code] = 1
                cnt += 1
                if cnt == cells:
                    break
        out[p] = cnt
    return out


@numba.njit(cache=True, nogil=True, parallel=True)
def _occupied_joint_k_cm_twophase_njit(columns_cm, slot_a, slot_b, nb_a, nb_b):
    """:func:`_occupied_joint_k_cm_njit` with branch-free marking loops: a row is marked in the ``seen`` table by a store (no test of the cell first), the first ``6 x cells`` rows in one loop (about the
    rows a dense table needs: ``cells x ln(cells)``), then the table is counted and the scan continues in chunks of ``cells`` rows, counting after each, until every cell is occupied or the rows end.

    The first version tested ``seen[code] == 0`` on every row, a branch the predictor cannot learn while the table fills: 2.4 ns a row single-threaded against 1.1 ns here (the same integer counts), 5.6 s
    for 499500 pairs of 20000 rows on 8 threads, and 2.1 times faster on the 500000-row pairs whose scan stops early."""
    n = columns_cm.shape[1]
    n_pairs = slot_a.shape[0]
    out = np.empty(n_pairs, dtype=np.int64)
    for p in prange(n_pairs):
        col_a = columns_cm[slot_a[p]]
        col_b = columns_cm[slot_b[p]]
        width = nb_b[p]
        cells = nb_a[p] * width
        seen = np.zeros(cells, dtype=np.uint8)
        first = min(n, max(2048, 6 * cells))
        for i in range(first):
            seen[np.int64(col_a[i]) * width + np.int64(col_b[i])] = 1
        cnt = np.int64(0)  # int64: under NUMBA_DISABLE_JIT a ``python int += np.uint8`` stays uint8 and wraps at 256 cells, where the compiled kernel widens
        for c in range(cells):
            cnt += np.int64(seen[c])
        i0 = first
        step = max(2048, cells)
        while cnt < cells and i0 < n:
            i1 = min(n, i0 + step)
            for i in range(i0, i1):
                seen[np.int64(col_a[i]) * width + np.int64(col_b[i])] = 1
            cnt = np.int64(0)
            for c in range(cells):
                cnt += np.int64(seen[c])
            i0 = i1
        out[p] = cnt
    return out


def _pairwise_occupied_joint_k_host(
    factors_data: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    nbins: np.ndarray,
) -> np.ndarray:
    """Per-pair OCCUPIED joint-bin count of ``(x_a, x_b)`` - the cardinality the
    plug-in joint MI:func:`batch_pair_mi_prange` actually sees.

    Permutation-INVARIANT (depends only on the X-columns, never on y), so it is
    precomputed ONCE and reused across all shuffles. Returns an ``int64`` array of
    length ``len(pair_a)``; entry ``k`` is ``#{distinct (a*nbins_b + b) codes}`` for
    pair ``k``. Used to subtract the per-pair Miller-Madow MI bias term consistently
    from BOTH the floor's per-shuffle joint MIs AND the gate's observed ``pair_mi``.

    Delegates to the njit boolean-seen kernel (bit-identical distinct-count, ~90-240x
    over the prior Python set-per-pair loop). Only the index/bin arrays are normalised
    to int64; ``factors_data`` keeps its native (typically int32) dtype so a wide
    screening matrix is NOT int64-copied (RAM rule) - numba indexes it directly."""
    pa = np.ascontiguousarray(pair_a, dtype=np.int64)
    pb = np.ascontiguousarray(pair_b, dtype=np.int64)
    nb = np.ascontiguousarray(nbins, dtype=np.int64)
    if pa.size == 0:
        return np.empty(0, dtype=np.int64)
    used, inverse = np.unique(np.concatenate([pa, pb]), return_inverse=True)
    columns_cm = gather_columns_cm(
        np.asarray(factors_data), used, dtype=np.asarray(factors_data).dtype
    )  # only the columns the pairs touch, one contiguous row each, gathered on every core
    n_pairs = int(pa.shape[0])
    with parallel_kernel_entry():
        return np.asarray(_occupied_joint_k_cm_twophase_njit(columns_cm, inverse[:n_pairs].astype(np.int64), inverse[n_pairs:].astype(np.int64), nb[pa], nb[pb]))


def _pairwise_occupied_joint_k(factors_data: np.ndarray, pair_a: np.ndarray, pair_b: np.ndarray, nbins: np.ndarray) -> np.ndarray:
    """:func:`_pairwise_occupied_joint_k_host`, from the device when the kernel-tuning entry ``occupied_joint_k_backend`` chooses it for this many rows x pairs and the rows are at most 200000 (the same integer counts; the host kernel stops a pair as soon as its table is full, which the device does not, so 500000-row pairs stay on the host: 0.81 s against 1.54 s for 50000 pairs)."""
    try:
        from ._occupied_joint_k_gpu import occupied_joint_k_device, occupied_joint_k_device_chosen

        if int(np.shape(pair_a)[0]) and int(factors_data.shape[0]) <= 200_000 and occupied_joint_k_device_chosen(int(factors_data.shape[0]) * int(np.shape(pair_a)[0])):
            got = occupied_joint_k_device(factors_data, pair_a, pair_b, nbins)
            if got is not None:
                return cast(np.ndarray, got)
    except ImportError:  # no device module: the host count
        pass
    return _pairwise_occupied_joint_k_host(factors_data, pair_a, pair_b, nbins)


@numba.njit(cache=True, nogil=True, parallel=True)
def _column_min_max_njit(data, cols, n_blocks):
    """Minimum and maximum of the columns ``cols`` of ``data`` in one pass over contiguous blocks of rows (``prange`` over the blocks; the partial results are folded at the end)."""
    n = data.shape[0]
    m = cols.shape[0]
    lo_b = np.empty((n_blocks, m), dtype=np.int64)
    hi_b = np.empty((n_blocks, m), dtype=np.int64)
    step = (n + n_blocks - 1) // n_blocks
    for b in prange(n_blocks):
        r0 = b * step
        r1 = min(n, r0 + step)
        for j in range(m):
            lo_b[b, j] = 9223372036854775807
            hi_b[b, j] = -9223372036854775807
        for i in range(r0, r1):
            for j in range(m):
                v = np.int64(data[i, cols[j]])
                if v < lo_b[b, j]:
                    lo_b[b, j] = v
                if v > hi_b[b, j]:
                    hi_b[b, j] = v
    lo = lo_b[0].copy()
    hi = hi_b[0].copy()
    for b in range(1, n_blocks):
        for j in range(m):
            if lo_b[b, j] < lo[j]:
                lo[j] = lo_b[b, j]
            if hi_b[b, j] > hi[j]:
                hi[j] = hi_b[b, j]
    return lo, hi


def column_code_bounds(data: np.ndarray, columns: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """``(lowest, highest)`` code of each of the sorted unique ``columns`` of ``data``, in one parallel pass over blocks of rows."""
    arr = data if isinstance(data, np.ndarray) and data.dtype.kind in "iu" else np.asarray(data)
    n_blocks = int(max(1, min(64, arr.shape[0] // 2048)))
    with parallel_kernel_entry():
        lo, hi = _column_min_max_njit(arr, np.ascontiguousarray(columns, dtype=np.int64), n_blocks)
    return lo, hi


def _validate_code_ranges(data: np.ndarray, nbins: np.ndarray, columns: np.ndarray) -> None:
    """Reject a used column holding a code outside ``[0, nbins[col])``: the joint-count kernels index their tables by the codes without bounds checks.

    One parallel pass over blocks of rows finds the minimum and maximum of every used column (a numpy reduction per strided column was 104 ms for 108 columns of 100000 rows, a block-wise numpy
    reduction 57 to 65 ms: int8 reductions along an axis are slow)."""
    if data.shape[0] == 0:
        return
    used = np.unique(columns).astype(np.int64)
    lo, hi = column_code_bounds(data, used)
    bad = np.flatnonzero((lo < 0) | (hi >= np.asarray(nbins, dtype=np.int64)[used]))
    if bad.size:
        c, low, high = int(used[bad[0]]), int(lo[bad[0]]), int(hi[bad[0]])
        raise ValueError(
            f"column {c} holds codes in [{low}, {high}] outside [0, {int(nbins[c])}) of its nbins entry: the joint-count kernel indexes its table by them"
        )


def _validate_pair_columns(factors_data, nbins, pair_a, pair_b) -> None:
    """Reject pair index and code-range shapes the njit occupied-joint-K kernel would index out of bounds."""
    data = np.asarray(factors_data)
    if data.ndim != 2:
        raise ValueError(f"factors_data must be a 2-D (rows, columns) array, got shape {data.shape}")
    p = int(data.shape[1])
    nb = np.asarray(nbins)
    if nb.ndim != 1 or nb.shape[0] != p:
        raise ValueError(f"nbins must be a 1-D vector with one entry per column of factors_data ({p}), got shape {nb.shape}")
    pa, pb = np.asarray(pair_a), np.asarray(pair_b)
    if pa.shape != pb.shape or pa.ndim != 1:
        raise ValueError(f"pair_a and pair_b must be 1-D and the same length, got {pa.shape} and {pb.shape}")
    if pa.size and (int(min(pa.min(), pb.min())) < 0 or int(max(pa.max(), pb.max())) >= p):
        raise ValueError(f"pair indices must lie in [0, {p}), got range [{int(min(pa.min(), pb.min()))}, {int(max(pa.max(), pb.max()))}]")
    _validate_code_ranges(data, nb, np.concatenate([pa, pb]))


def _validate_triple_floor_inputs(factors_data, nbins, triple_a, triple_b, triple_c, classes_y, freqs_y) -> None:
    """Reject triple-pool shapes and codes the njit 3-way joint-MI kernel would index out of bounds (it segfaults instead of raising)."""
    _validate_pair_floor_inputs(factors_data, nbins, triple_a, triple_b, classes_y, freqs_y)
    ta, tc = np.asarray(triple_a), np.asarray(triple_c)
    if tc.shape != ta.shape:
        raise ValueError(f"triple_a, triple_b and triple_c must be 1-D and the same length, got {ta.shape} and {tc.shape}")
    _validate_pair_columns(factors_data, nbins, tc, tc)


def _validate_pair_floor_inputs(factors_data, nbins, pair_a, pair_b, classes_y, freqs_y) -> None:
    """Reject input shapes the njit joint-MI kernel would index out of bounds (it segfaults instead of raising).

    The kernel indexes contingency tables directly by these codes, so a per-ROW ``classes_y`` of length n, a per-COLUMN ``nbins`` vector,
    in-range pair indices and target codes inside ``freqs_y``'s class count are preconditions, not conveniences.
    """
    data = np.asarray(factors_data)
    if data.ndim != 2:
        raise ValueError(f"factors_data must be a 2-D (rows, columns) array, got shape {data.shape}")
    n, p = int(data.shape[0]), int(data.shape[1])
    nb = np.asarray(nbins)
    if nb.ndim != 1 or nb.shape[0] != p:
        raise ValueError(f"nbins must be a 1-D vector with one entry per column of factors_data ({p}), got shape {nb.shape}")
    y = np.asarray(classes_y)
    if y.ndim != 1 or y.shape[0] != n:
        raise ValueError(f"classes_y must hold one target code per row ({n}), got shape {y.shape}; pass the per-row codes, not the list of distinct classes")
    pa, pb = np.asarray(pair_a), np.asarray(pair_b)
    if pa.shape != pb.shape or pa.ndim != 1:
        raise ValueError(f"pair_a and pair_b must be 1-D and the same length, got {pa.shape} and {pb.shape}")
    if pa.size and (int(min(pa.min(), pb.min())) < 0 or int(max(pa.max(), pb.max())) >= p):
        raise ValueError(f"pair indices must lie in [0, {p}), got range [{int(min(pa.min(), pb.min()))}, {int(max(pa.max(), pb.max()))}]")
    k_y = int(shape_of(freqs_y)[0])
    if y.size and (int(y.min()) < 0 or int(y.max()) >= k_y):
        raise ValueError(f"classes_y codes must lie in [0, {k_y}) to match freqs_y, got range [{int(y.min())}, {int(y.max())}]")
    _validate_code_ranges(data, nb, np.concatenate([pa, pb]))
