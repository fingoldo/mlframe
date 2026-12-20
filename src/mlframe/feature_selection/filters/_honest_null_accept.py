"""Stages of ``honest_null_columns_device``."""

from __future__ import annotations

# --- imports (managed) ---
import logging
from typing import Any

import numpy as np

from mlframe.utils.log_throttle import log_throttle
from pyutilz.performance.gpu_hw_launch import block_size_for
from mlframe._numba_parallel_guard import parallel_kernel_entry
from mlframe.feature_selection.filters._honest_null_device import XLOGX_TABLE_SIZE
from mlframe.feature_selection.filters._honest_null_device import _accepted
from mlframe.feature_selection.filters._honest_null_device import _entropy
from mlframe.feature_selection.filters._honest_null_device import _get_kernel
from mlframe.feature_selection.filters._honest_null_device import _get_kernel_k2
from mlframe.feature_selection.filters._honest_null_device import _pack_bits_cached
from mlframe.feature_selection.filters._honest_null_device import _tie_flags
from mlframe.feature_selection.filters._mdlp_honest_njit import _presort_columns
from time import perf_counter

from ._fe_family_timing import record_fe_family_wall
# --- end imports ---

logger = logging.getLogger(__name__)


def _int_to_host(cp, dev, bound: int) -> np.ndarray:
    """``cp.asnumpy(dev)`` for an integer device array whose values lie in ``[0, bound]``, copied as int16 when ``bound`` fits and widened back on the host."""
    if int(bound) <= 32767 and dev.dtype.kind in "iu" and dev.dtype.itemsize > 2:
        return np.asarray(cp.asnumpy(dev.astype(cp.int16))).astype(dev.dtype)
    return np.asarray(cp.asnumpy(dev))


def _use_bitset_accept() -> bool:
    """Whether the binary-target acceptance runs as the sorted-space bitset scan with the provable prune (``_honest_null_accept_bits``): ``MLFRAME_HONEST_ROOT_SPLIT=accept`` (default) or ``k5`` / ``k4`` / ``k2`` for the per-step kernels."""
    import os

    return os.environ.get("MLFRAME_HONEST_ROOT_SPLIT", "accept").strip().lower() == "accept"


#: Rows up to which the float32 split scores of the root-split kernels rank the cuts as the double-precision ones do: the error of one score is about 1e-7 x n nats (measured: 0.006 at 5e4, 0.063 at 5e5, 0.51 at 5e6,
#: 10 at 5e7 rows) against the 0.5-nat window of the two-pass kernel, and two scores are compared, so 2e6 rows (0.2 per score) keeps the difference inside the window.
FLOAT_SCAN_MAX_ROWS = 2_000_000


def _bitset_accept(cp, order, tie, y_raw_perm, n, n_perm, kc, min_split_size, alpha, h_full, tab_full, d_gain, d_ncand, d_idx) -> bool:
    """The bitset acceptance scan into the three output vectors, the weighted-cell outputs on columns with tied values too (``weighted_ties``); ``False`` (nothing written) when it does not apply
    or the device refuses, so the per-step kernel runs."""
    try:
        from mlframe.feature_selection.filters._honest_null_accept_bits import root_split_accept_gpu

        applied = bool(root_split_accept_gpu(cp, order, tie, y_raw_perm, n, n_perm, kc, min_split_size, alpha, h_full, cp.asarray(tab_full), d_gain, d_ncand, d_idx, weighted_ties=True))
    except Exception as exc:
        logger.warning("bitset honest-null acceptance failed (%s: %s); using the per-step kernel", type(exc).__name__, exc)
        return False
    if not applied:
        log_throttle(logger, "honest_null_bitset_accept_declined", logging.INFO, "honest null: the bitset acceptance scan does not apply (n=%d, permutations=%d); the per-step kernel runs", n, n_perm)
    return applied


def _root_split_kernel(cp):
    """``(kernel, full_table)`` of the binary-target root-split kernel, chosen by ``MLFRAME_HONEST_ROOT_SPLIT``: ``k5`` (default: one float pass, exact gain once at the best cut, selection-equivalent to v2), ``k4`` (one exact pass over a full
    ``x ln x`` table, outputs equal to v2) or ``k2`` (the two-pass original). ``full_table`` says the kernel reads a table over every count."""
    import os

    mode = os.environ.get("MLFRAME_HONEST_ROOT_SPLIT", "k5").strip().lower()  # "accept" (the default of the caller) falls through to k5 when the bitset scan declines
    if mode == "k2" or os.environ.get("MLFRAME_HONEST_ROOT_SPLIT_K4", "") == "0":
        return _get_kernel_k2(cp), False
    from mlframe.feature_selection.filters._honest_null_k4 import get_kernel_k4, get_kernel_k5

    if mode == "k4":
        return get_kernel_k4(cp), True
    return get_kernel_k5(cp), False


def _order_and_ties(raw_cont, device_order: bool = False):
    """``(order, tie)`` of the continuous columns: the stable sort order and the tie flags of the sorted rows, on the device for large finite blocks (the same permutation as the host's stable sort, ties included), else on the host.
    ``device_order``: the order may stay on the device (a cupy array) when the device sorted it."""
    from mlframe.feature_selection.filters._honest_null_presort_gpu import presort_and_ties_gpu, use_device_presort

    if use_device_presort(int(raw_cont.shape[0]), int(raw_cont.shape[1])):
        got = presort_and_ties_gpu(raw_cont, device_order=device_order)
        if got is not None:
            return got
    with parallel_kernel_entry():  # the sort and the tie flags are prange kernels, reached from the column-block pool
        order = _presort_columns(raw_cont)
        return order, _tie_flags(raw_cont, order)


def _weighted_tied_verdicts(accepted_c, order, tie, y_raw_perm, n_classes_total, min_split_size, alpha, analytic_min_n, analytic_min_cell) -> None:
    """Replace, in place, the device verdicts of the columns with tied values by the weighted-cell root verdicts.

    The device kernels score every sorted row boundary outside a tie run with the labels of the two rows next to it, which is the weighted-cell search only when every cell is one row. A tied cell's
    boundary is a class boundary when the cell's largest label differs from the next cell's smallest, which the row labels in tie order do not give, so those columns are decided on the host."""
    from ._numba_utils_mdlp_weighted import weighted_root_accepts

    tied = np.flatnonzero(np.asarray(tie).any(axis=1)).astype(np.int64)
    if tied.size == 0:
        return
    from ._honest_null_weighted_gpu import DEVICE_MIN_STEPS, weighted_root_accepts_device

    args = (np.ascontiguousarray(order), np.ascontiguousarray(tie), np.ascontiguousarray(y_raw_perm), tied, int(n_classes_total), int(min_split_size), float(alpha), int(analytic_min_n), float(analytic_min_cell))
    verdicts = None
    if int(tied.size) * int(y_raw_perm.shape[0]) * int(order.shape[1]) >= DEVICE_MIN_STEPS:
        # one device thread per (permutation, column): a float32 column of 100000 normal draws has ties, so on such a frame every column comes here, and the host pass ran for minutes
        verdicts = weighted_root_accepts_device(*args)
    if verdicts is None:
        log_throttle(logger, "honest_null_tied_root_on_host", logging.INFO, "honest null: %d of %d continuous columns have tied values; their root split is decided on the host weighted cells", tied.size, accepted_c.shape[1])
        with parallel_kernel_entry():
            verdicts = weighted_root_accepts(*args)
    accepted_c[:, tied] = verdicts


def host_order(cp: Any, order: Any) -> np.ndarray:
    """The sort order (or the tie flags) on the host: ``order`` itself, or the copy of a device array."""
    return order if isinstance(order, np.ndarray) else cp.asnumpy(order)


def host_order_rows(cp: Any, order: Any, slots: np.ndarray) -> np.ndarray:
    """The sort order on the host with only the rows ``slots`` filled (the columns a host pass reads), the others left unset; ``order`` itself when it is already on the host.

    The host redo of the accepted pairs reads the order of the few accepted columns: copying the whole device order back was 49 MB a block of 123 columns at 100000 rows."""
    if isinstance(order, np.ndarray):
        return order
    out = np.empty(tuple(order.shape), dtype=np.int32)
    slots = np.unique(np.asarray(slots, dtype=np.int64))
    if slots.size:
        out[slots] = cp.asnumpy(order[cp.asarray(slots)])
    return out


def _continuous_accept_block(kc, raw_cont, y_raw_perm, n_classes_total, n, xlogx_table, cp, n_perm, min_split_size, alpha, accepted_c, order, tie, overlap_host_work=None, analytic_min_n=0, analytic_min_cell=0.0):
    """Stage of ``honest_null_columns_device``. ``overlap_host_work``: a host callable run once the accept kernels are launched and before the blocking read of their results, so the host prepares the
    next device pass while the device scans (the launches are asynchronous; the read is the wait). It runs exactly once, here or, with no continuous column, not at all (the caller then runs it).
    """
    if kc:
        _t0 = perf_counter()
        if n_classes_total == 2:
            # the packed label bits of the permutations are a host job the accept kernels need next; they are packed on a side thread while the device sorts the columns (the result is kept by
            # ``_pack_bits_cached``, which the kernels then read as a hit)
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pack_bits") as pool:
                packing = pool.submit(_pack_bits_cached, y_raw_perm)
                order, tie = _order_and_ties(raw_cont, device_order=_use_bitset_accept())  # the bitset scan reads the order on the device: it stays there
                packing.result()
        else:
            order, tie = _order_and_ties(raw_cont)
        record_fe_family_wall("stage:honest_order_and_ties", perf_counter() - _t0)
        _t0 = perf_counter()
        counts = np.bincount(np.asarray(y_raw_perm[0], dtype=np.int64), minlength=n_classes_total)
        h_full = _entropy(counts, n)
        tab = xlogx_table(XLOGX_TABLE_SIZE)
        d_gain = cp.empty(n_perm * kc, dtype=cp.float64)  # Intentional float64: statistic vector (best split gains, compared with the host's)
        d_ncand = cp.empty(n_perm * kc, dtype=cp.int32)
        d_idx = cp.empty(n_perm * kc, dtype=cp.int32)
        ties_weighted = False  # set when the scan already gives the weighted-cell verdicts of the columns with tied values
        if n_classes_total == 2 and _use_bitset_accept() and _bitset_accept(cp, order, tie, y_raw_perm, n, n_perm, kc, min_split_size, alpha, h_full, xlogx_table(n), d_gain, d_ncand, d_idx):
            ties_weighted = True  # the labels inside every tied run were sorted before the bitset scan (sort_tied_runs): no second pass over the tied columns
        elif n_classes_total == 2:
            order, tie = host_order(cp, order), host_order(cp, tie)  # the kernels below and the tied-column verdicts read the order and the tie flags on the host
            ybits = _pack_bits_cached(y_raw_perm)
            root_kernel, _full_table = _root_split_kernel(cp)
            if n > FLOAT_SCAN_MAX_ROWS:
                log_throttle(logger, "honest_null_float_scan_rows", logging.WARNING, "honest null: %d rows exceed the %d at which the float32 split scores are safe (the error of one score is about 1e-7 x n nats, 0.5 nats at 5e6 rows: the cut it picks may differ from the double-precision one)", n, FLOAT_SCAN_MAX_ROWS)
            threads = block_size_for(root_kernel, work_items=n_perm * kc)
            root_kernel(
                ((n_perm * kc + threads - 1) // threads,),
                (threads,),
                (
                    cp.asarray(order),
                    cp.asarray(tie),
                    cp.asarray(np.ascontiguousarray(ybits.T).view(np.uint8)),  # (words, permutations): a warp of consecutive permutations reads consecutive words
                    cp.asarray(xlogx_table(n) if _full_table else tab),
                    cp.asarray(counts.astype(np.int64)),
                    np.int32(n),
                    np.int32(n_perm),
                    np.int32(kc),
                    np.int32(min_split_size),
                    # Intentional float64: full-sample statistic handed to the device null kernel (must match the host gain)
                    np.float64(h_full),
                    np.int32(ybits.shape[1]),
                    d_gain,
                    d_ncand,
                    d_idx,
                ),
            )
        else:
            multi_kernel = _get_kernel(cp)
            threads = block_size_for(multi_kernel, work_items=n_perm * kc)
            multi_kernel(
                ((n_perm * kc + threads - 1) // threads,),
                (threads,),
                (
                    cp.asarray(order),
                    cp.asarray(tie),
                    cp.asarray(np.ascontiguousarray(np.asarray(y_raw_perm, dtype=np.int8).T)),  # (rows, permutations): coalesced across a warp
                    cp.asarray(tab),
                    cp.asarray(counts.astype(np.int64)),
                    np.int32(n_classes_total),
                    np.int32(n),
                    np.int32(n_perm),
                    np.int32(kc),
                    np.int32(min_split_size),
                    # Intentional float64: full-sample statistic handed to the device null kernel (must match the host gain)
                    np.float64(h_full),
                    d_gain,
                    d_ncand,
                    d_idx,
                ),
            )
        if overlap_host_work is not None:
            overlap_host_work()
        gain = np.ascontiguousarray(cp.asnumpy(d_gain).reshape(kc, n_perm).T)  # the blocking read: waits for the accept kernel
        record_fe_family_wall("stage:honest_accept_kernel_and_wait", perf_counter() - _t0)
        _t0 = perf_counter()
        # The candidate counts and split positions are at most ``n``: below 32768 rows they cross to the host as int16 and are widened there, which gives the same arrays.
        ncand = np.ascontiguousarray(_int_to_host(cp, d_ncand, n).reshape(kc, n_perm).T)
        bidx = np.ascontiguousarray(_int_to_host(cp, d_idx, n).reshape(kc, n_perm).T)
        if h_full > 0.0:
            with parallel_kernel_entry():
                accepted_c = _accepted(gain, ncand, bidx, n, n_classes_total, float(alpha))
            if not ties_weighted:
                _weighted_tied_verdicts(accepted_c, order, tie, y_raw_perm, n_classes_total, min_split_size, alpha, analytic_min_n, analytic_min_cell)
        record_fe_family_wall("stage:honest_accepted_host", perf_counter() - _t0)
    return accepted_c, order, tie
