"""Device twin of the host preparation of the honest null: the stable sort order of every continuous column and the tie flags of the sorted rows.

The host takes ``_presort_columns`` (a stable argsort per column, 2.2 to 2.6 s for 250 columns x 100000 rows) and ``_tie_flags`` (0.3 s). ``cupy.argsort`` along the rows of a column-major copy gives the SAME permutation, ties included (the sort is stable; checked on columns
with heavy ties and on a constant column), and the tie flag of sorted position ``i`` is one comparison of two gathered values. Columns go through in blocks that stay within what the memory pool can still hand out, and the pool's unused cache is returned afterwards, so the temporaries
(an int64 argsort next to the float copy) cannot starve a later stage.

Applies to finite columns only (the host path stays for anything else); a device fault returns ``None`` and the caller sorts on the host.
"""

from __future__ import annotations

import logging
import os

from typing import Any

import numpy as np
from mlframe._finite import all_finite
from mlframe.feature_selection.filters._device_sort_safe import device_argsort, device_sort  # thrust aborts the process on a short pool
from ._fe_gpu_vram import pool_column_block
from mlframe.utils.log_throttle import log_throttle
from ._gpu_resident_select_kernels import _transpose_to_cm
from ._oom_retry import oom_resilient, reraise_oom
from ._fast_host_ops import take_columns

logger = logging.getLogger(__name__)

#: Elements (columns x rows) from which the device sort is the default choice. The device sort alone wins from about 200 000 elements on the GTX 1050 Ti (against the
#: eight-thread host presort, upload and both reads included, identical outputs: 100000 rows x 4 / 16 / 40 columns 5 / 19 / 54 ms against 18 / 72 / 220 ms; 30000 x 8 / 40: 4 / 19
#: against 6 / 40 ms; 3000 x 40 equal), but the order and the tie flags come back to the host (5 bytes a cell) and the acceptance kernel uploads the order again: lowering the
#: floor to that crossover added 2.1 MB of device-to-host traffic to a 30000-row strict fit and broke its residency budget. The floor stays until the order is kept on the device.
DEVICE_MIN_ELEMENTS = 5_000_000
#: Device bytes one column row holds at the peak: the float copy, the int64 argsort, the sorted copy and the flags.
_BYTES_PER_COLUMN_ROW = 28


def _presort_column_block(cp, n_rows: int) -> int:
    """Columns per launch within what the memory pool can still hand out (at least 4)."""
    return _presort_column_block_bytes(cp, n_rows, _BYTES_PER_COLUMN_ROW)


def use_device_presort(n_rows: int, n_cols: int) -> bool:
    """Whether the sort runs on the device: ``MLFRAME_HONEST_PRESORT_DEVICE=0|1`` forces a path, else from ``DEVICE_MIN_ELEMENTS`` elements."""
    forced = os.environ.get("MLFRAME_HONEST_PRESORT_DEVICE", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    return int(n_rows) * int(n_cols) >= DEVICE_MIN_ELEMENTS


_KEYS_BYTES_PER_COLUMN_ROW = 56  # float copy, ordered bits, the 64-bit key, its sorted copy and the sort's temporary, the order and the flags


def _presort_by_keys(cp, raw_cont: np.ndarray, device_order: bool = False) -> "tuple[Any, Any] | None":
    """The order and tie flags of :func:`presort_and_ties_gpu` from ONE 1-D sort of composite keys per block of columns (the sort of a long vector runs one ``argsort`` per column otherwise): the key is
    ``column | ordered bits of the float32 value | row``, so the sorted keys list each column's rows in value order and, among equal values, in row order (the stable argsort's order; -0.0 is mapped to +0.0 so the two
    tie), the row is read from the low bits and a tie is two adjacent keys with the same ``column | value`` prefix. ``None`` for double-precision columns and shapes whose key needs more than 64 bits.
    ``device_order``: the order and the tie flags stay on the device (cupy ``(columns, n)`` int32 and uint8 arrays) for a device consumer.
    """
    n, k = int(raw_cont.shape[0]), int(raw_cont.shape[1])
    if raw_cont.dtype != np.float32:  # Intentional float64: only float32 columns fit a 64-bit composite key
        return None
    row_bits = max(1, int(n - 1).bit_length())
    d_order = cp.empty((k, n), dtype=cp.int32) if device_order else None  # taken before the block sizing reads the room it leaves
    block = max(1, _presort_column_block_bytes(cp, n, _KEYS_BYTES_PER_COLUMN_ROW))
    col_bits = max(1, int(min(block, k) - 1).bit_length())
    if col_bits + 32 + row_bits > 64:
        return None
    order = d_order if d_order is not None else np.empty((k, n), dtype=np.int32)
    tie = cp.zeros((k, n), dtype=cp.uint8) if device_order else np.zeros((k, n), dtype=np.uint8)  # a device order goes with device tie flags: the acceptance reads both there
    row_mask = np.uint64((1 << row_bits) - 1)
    rows = cp.arange(n, dtype=cp.uint64)[None, :]
    for c0 in range(0, k, block):
        c1 = min(k, c0 + block)
        kc = c1 - c0
        cm = _transpose_to_cm(cp.asarray(take_columns(raw_cont, slice(c0, c1))))  # (kc, n) float32, one row per column
        bits = (cm + np.float32(0.0)).view(cp.uint32)  # -0.0 becomes +0.0
        ordered = bits ^ ((bits >> 31) * np.uint32(0xFFFFFFFF) | np.uint32(0x80000000))  # unsigned order of the float order
        key = (cp.arange(kc, dtype=cp.uint64)[:, None] << np.uint64(32 + row_bits)) | (ordered.astype(cp.uint64) << np.uint64(row_bits)) | rows
        del cm, bits, ordered
        sk = device_sort(key.ravel(), in_place=True)
        del key
        block_order = (sk & row_mask).astype(cp.int32).reshape(kc, n)
        if device_order:
            order[c0:c1] = block_order
        else:
            order[c0:c1] = cp.asnumpy(block_order)
        del block_order
        prefix = sk >> np.uint64(row_bits)
        flags = cp.zeros(kc * n, dtype=cp.uint8)
        flags[:-1] = prefix[:-1] == prefix[1:]  # the column is part of the prefix, so a column's last row never ties with the next column's first
        tie[c0:c1] = flags.reshape(kc, n) if device_order else cp.asnumpy(flags.reshape(kc, n))
        del sk, prefix, flags
    return order, tie


_TWO_SORT_BYTES_PER_COLUMN_ROW = 96  # ordered keys 8, element ids 8, column ids 2, second order 8, final order 8, sorted keys 8, flags, and the sorts' own temporaries


def _presort_by_two_sorts(cp, raw_cont: np.ndarray) -> "tuple[np.ndarray, np.ndarray] | None":
    """The order and tie flags of :func:`presort_and_ties_gpu` for a block of columns of ANY float width in two stable 1-D sorts instead of one sort per column (a double-precision column does not fit the 64-bit
    composite key of :func:`_presort_by_keys`: its ordered value alone is 64 bits).

    The first sort orders every element of the ``(columns, n)`` block by its ordered value (stable, so equal values keep element order = column, then row); the second, stable, orders those
    elements by their column, which gathers each column's elements in value order with ties in row order, the permutation of the stable per-column sort. A tie is two neighbours of the same column with
    the same ordered value (-0.0 is mapped to +0.0 first). ``None`` for dtypes other than float32 / double-precision and for more than 65535 columns in a block.
    """
    n, k = int(raw_cont.shape[0]), int(raw_cont.shape[1])
    if raw_cont.dtype not in (np.float32, np.float64):  # Intentional float64: the widths the ordered-bits trick below covers
        return None
    wide = raw_cont.dtype == np.float64  # Intentional float64: the 64-bit ordered key
    uint_t, shift, sign = (cp.uint64, 63, np.uint64(0x8000000000000000)) if wide else (cp.uint32, 31, np.uint32(0x80000000))
    full = uint_t(np.iinfo(np.uint64 if wide else np.uint32).max)
    block = max(1, min(65535, _presort_column_block_bytes(cp, n, _TWO_SORT_BYTES_PER_COLUMN_ROW)))
    order = np.empty((k, n), dtype=np.int32)
    tie = np.zeros((k, n), dtype=np.uint8)
    for c0 in range(0, k, block):
        c1 = min(k, c0 + block)
        kc = c1 - c0
        cm = _transpose_to_cm(cp.asarray(take_columns(raw_cont, slice(c0, c1))))  # (kc, n), one row per column
        bits = (cm + raw_cont.dtype.type(0.0)).view(uint_t)  # -0.0 becomes +0.0
        ordered = (bits ^ ((bits >> uint_t(shift)) * full | sign)).ravel()  # unsigned order of the float order
        del cm, bits
        first = device_argsort(ordered)  # stable: equal values keep the element order (column, row)
        col_of = (first // n).astype(cp.uint16)
        second = device_argsort(col_of)  # stable: each column's elements, still in value order, ties in row order
        del col_of
        final = first[second]
        del first, second
        order[c0:c1] = cp.asnumpy((final % n).astype(cp.int32).reshape(kc, n))
        sv = ordered[final]
        col_sorted = final // n
        flags = cp.zeros(kc * n, dtype=cp.uint8)
        flags[:-1] = (sv[:-1] == sv[1:]) & (col_sorted[:-1] == col_sorted[1:])
        tie[c0:c1] = cp.asnumpy(flags.reshape(kc, n))
        del ordered, final, sv, col_sorted, flags
    return order, tie


_EXACT_GROUPS_BYTES_PER_COLUMN_ROW = _TWO_SORT_BYTES_PER_COLUMN_ROW + 8  # the two-sort peak next to the double-precision copy of the block


def _keys_sort_block(cp, cm, rows, row_bits: int, device_order: bool = False) -> "tuple[Any, Any]":
    """``(order (kc, n) int32, tie (kc, n) uint8)`` of the float32 block ``cm`` ``(kc, n)`` on the device from ONE sort of composite keys (the body of the block loop of :func:`_presort_by_keys`);
    ``device_order``: the order and the tie flags are left on the device."""
    kc, n = int(cm.shape[0]), int(cm.shape[1])
    bits = (cm + np.float32(0.0)).view(cp.uint32)  # -0.0 becomes +0.0
    ordered = bits ^ ((bits >> 31) * np.uint32(0xFFFFFFFF) | np.uint32(0x80000000))
    key = (cp.arange(kc, dtype=cp.uint64)[:, None] << np.uint64(32 + row_bits)) | (ordered.astype(cp.uint64) << np.uint64(row_bits)) | rows
    del bits, ordered
    sk = device_sort(key.ravel(), in_place=True)
    del key
    order = (sk & np.uint64((1 << row_bits) - 1)).astype(cp.int32).reshape(kc, n)
    if not device_order:
        order = cp.asnumpy(order)
    prefix = sk >> np.uint64(row_bits)
    flags = cp.zeros(kc * n, dtype=cp.uint8)
    flags[:-1] = prefix[:-1] == prefix[1:]  # the column is part of the prefix, so a column's last row never ties with the next column's first
    return order, (flags.reshape(kc, n) if device_order else cp.asnumpy(flags.reshape(kc, n)))


def _two_sorts_block(cp, cm, device_order: bool = False) -> "tuple[Any, Any]":
    """``(order, tie)`` of the float32 or double-precision block ``cm`` ``(kc, n)`` on the device in two stable 1-D sorts (the body of the block loop of :func:`_presort_by_two_sorts`); ``device_order``: the
    order and the tie flags are left on the device."""
    kc, n = int(cm.shape[0]), int(cm.shape[1])
    wide = cm.dtype == np.float64  # Intentional float64: the 64-bit ordered key
    uint_t, shift, sign = (cp.uint64, 63, np.uint64(0x8000000000000000)) if wide else (cp.uint32, 31, np.uint32(0x80000000))
    full = uint_t(np.iinfo(np.uint64 if wide else np.uint32).max)
    bits = (cm + cm.dtype.type(0.0)).view(uint_t)  # -0.0 becomes +0.0
    ordered = (bits ^ ((bits >> uint_t(shift)) * full | sign)).ravel()
    del bits
    first = device_argsort(ordered)  # stable: equal values keep the element order (column, row)
    col_of = (first // n).astype(cp.uint16)
    second = device_argsort(col_of)  # stable: each column's elements, still in value order, ties in row order
    del col_of
    final = first[second]
    del first, second
    order = (final % n).astype(cp.int32).reshape(kc, n)
    if not device_order:
        order = cp.asnumpy(order)
    sv = ordered[final]
    col_sorted = final // n
    flags = cp.zeros(kc * n, dtype=cp.uint8)
    flags[:-1] = (sv[:-1] == sv[1:]) & (col_sorted[:-1] == col_sorted[1:])
    return order, (flags.reshape(kc, n) if device_order else cp.asnumpy(flags.reshape(kc, n)))


def _presort_by_exact_groups(cp, raw_cont: np.ndarray, device_order: bool = False) -> "tuple[Any, Any] | None":
    """The order and tie flags of :func:`presort_and_ties_gpu` for a double-precision block whose columns are mostly float32 in value: the columns that survive the round trip through float32 unchanged go
    through the one-sort composite-key path on 4-byte values, the others (a median-filled column, a column computed in double) through two sorts on 8-byte values.

    A float32 value widened to double is exact and the widening is monotone, so the stable sort order and the ties of the float32 column are those of its double copy, and an FE frame holds almost
    only such columns (the raw ones, the lazy engineered ones, the target) next to a handful of others: one such column made every sort of the block run on double-precision keys (233 ms against 98 ms for
    24 columns x 500000 rows). ``None`` for any other dtype. ``device_order``: the order and the tie flags stay on the device (see :func:`_presort_by_keys`)."""
    n, k = int(raw_cont.shape[0]), int(raw_cont.shape[1])
    if raw_cont.dtype != np.float64:  # Intentional float64: only a double-precision block has columns to narrow
        return None
    row_bits = max(1, int(n - 1).bit_length())
    d_order = cp.empty((k, n), dtype=cp.int32) if device_order else None  # taken before the block sizing reads the room it leaves
    block = max(1, min(65535, _presort_column_block_bytes(cp, n, _EXACT_GROUPS_BYTES_PER_COLUMN_ROW)))
    order = d_order if d_order is not None else np.empty((k, n), dtype=np.int32)
    tie = cp.zeros((k, n), dtype=cp.uint8) if device_order else np.zeros((k, n), dtype=np.uint8)
    rows = cp.arange(n, dtype=cp.uint64)[None, :]
    for c0 in range(0, k, block):
        c1 = min(k, c0 + block)
        cm = _transpose_to_cm(cp.asarray(take_columns(raw_cont, slice(c0, c1))))  # (kc, n) double precision, one row per column
        exact = cp.asnumpy((cm.astype(cp.float32).astype(cp.float64) == cm).all(axis=1))  # Intentional float64: the comparison is against the widened copy
        for group, narrow in ((np.flatnonzero(exact), True), (np.flatnonzero(~exact), False)):
            if group.size == 0:
                continue
            sub = cm[cp.asarray(group)]
            if narrow and max(1, int(group.size - 1).bit_length()) + 32 + row_bits <= 64:
                got_order, got_tie = _keys_sort_block(cp, sub.astype(cp.float32), rows, row_bits, device_order=device_order)
            else:
                got_order, got_tie = _two_sorts_block(cp, sub, device_order=device_order)
            at = cp.asarray(c0 + group) if device_order else c0 + group
            order[at] = got_order
            tie[at] = got_tie
            del sub
        del cm
    return order, tie


def _presort_column_block_bytes(cp, n_rows: int, bytes_per_column_row: int) -> int:
    """Columns per launch within what the memory pool can still hand out, for ``bytes_per_column_row`` bytes a column row."""
    return pool_column_block(cp, n_rows, bytes_per_column_row=bytes_per_column_row, min_block=4, fallback=8, what="device presort", slack=4.0)


@oom_resilient
def presort_and_ties_gpu(raw_cont: np.ndarray, device_order: bool = False) -> "tuple[Any, Any] | None":
    """``(order (columns, n) int32, tie (columns, n) uint8)`` of the columns of ``raw_cont`` ``(n, columns)`` as ``_presort_columns`` and ``_tie_flags`` give them, or ``None`` when the device path does not apply or fails.
    ``device_order``: the composite-key sort (float32 columns) leaves the order on the device as a cupy array, for the device acceptance scan that reads it next (the copy to the host and back
    was 4.9 GB each way in a 100000 x 10000 fit) and the tie flags with it (the acceptance makes its valid-cut words and tied runs from them on the device); the other routes return both on the host."""
    n, k = int(raw_cont.shape[0]), int(raw_cont.shape[1])
    if k == 0 or n < 2:
        return None
    if raw_cont.dtype not in (np.float32, np.float64) or not all_finite(raw_cont):  # Intentional float64: the dtypes the block sort accepts
        log_throttle(logger, "_honest_null_presort_gpu.not_finite", logging.WARNING, "device presort skipped: the columns are not all finite float32 / double-precision (dtype %s); sorting on the host", raw_cont.dtype)
        return None
    try:
        import cupy as cp
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "_honest_null_presort_gpu.cupy_unavailable", logging.WARNING, "device presort unavailable (%s: %s); sorting on the host", type(exc).__name__, exc)
        return None
    try:
        got = _presort_by_exact_groups(cp, raw_cont, device_order=device_order)
        if got is None:
            got = _presort_by_keys(cp, raw_cont, device_order=device_order)
        if got is None:
            got = _presort_by_two_sorts(cp, raw_cont)  # double-precision columns (a column with NaN is median-filled in double): two sorts a block instead of one per column
        if got is not None:
            cp.get_default_memory_pool().free_all_blocks()
            return got
    except Exception as exc:  # best-effort: the per-column device sort below gives the same order
        logger.info("device presort by composite keys failed (%s: %s); sorting per column", type(exc).__name__, exc)
    order = np.empty((k, n), dtype=np.int32)
    tie = np.zeros((k, n), dtype=np.uint8)
    try:
        block = _presort_column_block(cp, n)
        c0 = 0
        while c0 < k:
            c1 = min(k, c0 + block)
            cols = idx = sv = tie_dev = None
            try:
                cols = _transpose_to_cm(cp.asarray(take_columns(raw_cont, slice(c0, c1))))  # one contiguous row per column, transposed on the device
                idx = device_argsort(cols, axis=1)
                sv = cp.take_along_axis(cols, idx, axis=1)
                tie_dev = cp.zeros((c1 - c0, n), dtype=cp.uint8)
                tie_dev[:, : n - 1] = (sv[:, :-1] == sv[:, 1:]).astype(cp.uint8)
                order[c0:c1] = cp.asnumpy(idx.astype(cp.int32))
                tie[c0:c1] = cp.asnumpy(tie_dev)
            except cp.cuda.memory.OutOfMemoryError:
                # concurrent FE stages draw from the same capped pool, so the room measured when the block was sized can be gone when it is allocated: the block is halved and retried
                # before the whole sort is given up to the host
                cols = idx = sv = tie_dev = None  # the failed block's buffers go back to the pool before the retry
                if block <= 4:
                    raise
                block = max(4, block // 2)
                logger.info("device presort: out of memory on %d columns; retrying with blocks of %d", c1 - c0, block)
                continue
            c0 = c1
        cp.get_default_memory_pool().free_all_blocks()
    except Exception as exc:
        reraise_oom(exc)
        logger.warning("device presort of the honest-null columns failed (%s: %s); sorting on the host", type(exc).__name__, exc)
        try:
            import cupy as _cp

            if isinstance(exc, _cp.cuda.memory.OutOfMemoryError):
                from ._fe_gpu_vram import note_gpu_oom

                note_gpu_oom()  # the block-halving retry above gave up (block already at its floor); arm the shared cooldown for other call sites.
        except Exception:  # nosec B110 - best-effort cooldown note, never let it mask the original failure
            logger.debug("GPU out-of-memory cooldown note failed", exc_info=True)
        return None
    return order, tie


__all__ = ["presort_and_ties_gpu", "use_device_presort"]
