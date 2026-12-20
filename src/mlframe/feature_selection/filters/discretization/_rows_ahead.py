"""The host copy of a column block made on the stacking worker in page-locked memory and sent to the device there, so the device edge search reads it without an upload of its own.

A pageable upload of a 64 MB block above about 2 MB waits until the GPU queue ahead of it has drained (``mlframe.utils.cupy_pinned``): the 60 blocks of a 100000 x 10000 fit spent 1.0 s in
``cp.asarray`` on the binning thread with the card meanwhile finishing the previous block. Here the stacking worker, idle while the binning thread waits for the card, copies the columns into a
pinned buffer, sends it on a stream of its own (the copy overlaps the previous block's kernels) and registers the device copy with the frame store (``register_rows_mirror``), whose
``device_block_rows`` of the block's columns then return it.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)


def rows_ahead_wanted(binning: Any, cache_dir: Any, dt: Any, y: Any) -> bool:
    """Whether the categorisation's edges may run on the device for float32 blocks: the quantile partition with a row-count rule, or the MDLP search with a target (the gates of
    ``partition_edges_device`` / ``mdlp_edges_device`` other than the block size, which :func:`rows_ahead_chosen` asks)."""
    if binning is None or binning.is_fixed or cache_dir is not None or np.dtype(dt) != np.float32:
        return False
    if binning.edge_method == "partition":
        return bool(binning.scheme == "quantile")  # the device builds the quantile partition only
    return binning.edge_method == "mdlp" and y is not None  # the device MDLP search (not the validated variant)


def rows_ahead_chosen(binning: Any, n: int, k: int) -> bool:
    """Whether the device edge search takes an ``n`` x ``k`` block (its own backend choice)."""
    if binning.edge_method == "partition":
        from ._partition_edges_gpu import partition_edges_device_chosen

        return bool(partition_edges_device_chosen(int(n) * int(k)))
    from ._mdlp_edges_gpu import mdlp_edges_device_chosen

    return bool(mdlp_edges_device_chosen(int(n) * int(k)))


def rows_ahead_plan(binning: Any, cache_dir: Any, dt: Any, y: Any) -> "tuple[bool, Any]":
    """``(wanted, allocator)``: whether the categorisation sends its stacked blocks to the device ahead (:func:`rows_ahead_wanted`), and the calling thread's allocator for those copies."""
    wanted = rows_ahead_wanted(binning, cache_dir, dt, y)
    return wanted, (caller_allocator() if wanted else None)


def caller_allocator() -> Any:
    """The device allocator of the calling thread (a stage slot's pool inside a stage), for the stacking worker to allocate the copy from; ``None`` without cupy."""
    try:
        import cupy as cp

        return cp.cuda.get_allocator()
    except Exception as exc:  # no cupy: no device copy is made
        log_throttle(logger, "rows_ahead_no_allocator", logging.WARNING, "rows ahead: no device allocator (%s: %s); the blocks are copied on the host only", type(exc).__name__, exc)
        return None


def stacked_rows_on_device(columns: "list[np.ndarray]", allocator: Any = None) -> "Optional[np.ndarray]":
    """The ``(k, n)`` rows of the equal-length float ``columns`` in a page-locked buffer, their device copy (from ``allocator``, the binning thread's) sent and registered with the frame
    store; ``None`` when no pinned buffer is to be had (the caller stacks the columns itself and the edge search uploads as before)."""
    from .._fast_host_ops import rows_of_columns
    from .._fe_frame_device_store import register_rows_mirror

    k, n = len(columns), int(columns[0].shape[0])
    dt = np.result_type(*columns)
    try:
        import cupy as cp

        from mlframe.utils.cupy_pinned import empty_pinned

        host = empty_pinned((k, n), dt)
    except Exception as exc:  # no cupy / no device / the memory cannot be locked: the plain copy
        log_throttle(logger, "rows_ahead_no_pinned_buffer", logging.WARNING, "rows ahead: no pinned buffer (%s: %s); the edge search uploads the block itself", type(exc).__name__, exc)
        return None
    rows = rows_of_columns(columns, out=host)
    try:
        stream = cp.cuda.Stream(non_blocking=True)
        if allocator is not None:
            with cp.cuda.using_allocator(allocator):
                dev = cp.empty((k, n), dtype=dt)
        else:
            dev = cp.empty((k, n), dtype=dt)
        dev.set(rows, stream=stream)  # page-locked source: an asynchronous copy on this stream, beside the binning thread's kernels
        # not waited for here: the worker stacks the next block while the copy runs (5 to 10 ms of 67 MB a block at 100000 x 10000), and the reader's stream waits for the event
        ready = stream.record()
    except Exception as exc:  # no device room: the edge search uploads the block itself
        log_throttle(logger, "rows_ahead_device_copy_failed", logging.WARNING, "rows ahead: device copy failed (%s: %s); the edge search uploads the block itself", type(exc).__name__, exc)
        return rows
    register_rows_mirror(rows, dev, ready)
    return rows


__all__ = ["caller_allocator", "rows_ahead_chosen", "rows_ahead_plan", "rows_ahead_wanted", "stacked_rows_on_device"]
