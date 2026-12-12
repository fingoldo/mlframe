"""Device sort of a cupy array through ``torch.sort`` (CUB radix / segmented sort), written into cupy memory.

cupy sorts through thrust, whose host call holds the GIL for the whole sort (a spinning Python thread made 20 to 70 % of its free-running progress during a 64M-element sort) and runs three to four times
slower than the CUB sort behind ``torch.sort`` on the shapes the feature engineering sorts (measured, float32 stable sort with indices: (64, 100000) 15.6 ms against 45.5 ms for ``cupy.sort`` and 67.5 ms for
``cupy.argsort``; (1000, 15000) 34 ms against 104 / 149 ms; (8, 1000000) 15.6 ms against 59 / 77 ms).

The input is read in place (``__cuda_array_interface__``), the results are written into arrays of cupy's pool (the stage pool limits and ``sort_room`` keep accounting for them), and the sort is queued on
cupy's current stream, so it is ordered with the rest of the caller's work with no synchronisation. Only the sort's scratch space comes from torch's caching allocator; it is released after a call when it
holds more than ``_CACHE_KEEP_BYTES``. ``stable=True`` gives the order of equal values of ``cupy.argsort``. Whether this path is used is the kernel-tuning cache's answer (``_sort_backend_ktc``).
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

#: torch's caching allocator keeps the scratch of its sorts; past this many reserved bytes the cache is released after a sort so it never stands beside a cupy pool with a hard limit.
_CACHE_KEEP_BYTES = 64 << 20
#: dtypes ``torch.sort`` takes on the device with the order of ``cupy.sort`` (unsigned 64-bit and 16-bit keys are not sortable there).
# Intentional float64: dtype names torch sorts on the device (dispatch list)
_DTYPES = ("float32", "float64", "int8", "int16", "int32", "int64", "uint8")
_STATE: "dict[str, Any]" = {}
_STATE_LOCK = threading.Lock()


def _torch() -> Any:
    """The ``torch`` module when it can sort on the current device, else ``None`` (decided once)."""
    with _STATE_LOCK:
        if "torch" not in _STATE:
            mod = None
            try:
                import torch

                if torch.cuda.is_available():
                    mod = torch
            except Exception as exc:  # no torch, or a build without the device: cupy sorts
                logger.debug("torch sort backend unavailable (%s: %s)", type(exc).__name__, exc)
            _STATE["torch"] = mod
        return _STATE["torch"]


def _stream_of_thread(torch: Any) -> Any:
    """The torch stream the sorts of the calling thread run on (one per thread, made once): torch's scratch space is tied to its stream, and the legacy default stream the caller may be on is shared by every
    thread, so the sort runs on a stream of its own and is ordered with the caller by events."""
    with _STATE_LOCK:
        local = _STATE.setdefault("local", threading.local())
    stream = getattr(local, "stream", None)
    if stream is None:
        stream = local.stream = torch.cuda.Stream()
    return stream


def torch_sort_available() -> bool:
    """Whether :func:`torch_sorted` can run in this process."""
    return _torch() is not None


def torch_sorted(cp: Any, a: Any, axis: int, argsort: bool) -> Any:
    """``cupy.argsort(a, axis)`` (``argsort``) or ``cupy.sort(a, axis)`` of the cupy array ``a`` computed by ``torch.sort``; ``None`` when this path does not take ``a`` (the caller sorts with cupy).

    A failure inside torch (out of memory in its scratch space, a dtype it refuses) also answers ``None`` after releasing torch's cache, so the cupy sort still runs.
    """
    torch = _torch()
    if torch is None or getattr(a, "ndim", 0) == 0 or a.size == 0 or str(a.dtype) not in _DTYPES:
        return None
    # ``torch.sort(stable=True)`` keeps equal values in input order only along the last axis of a C-contiguous array (measured: an axis-0 sort of a (16, 5000) integer or float matrix with ties came back in
    # another order than numpy's stable argsort, which cupy matches); every other layout stays with cupy so the two backends give the same order.
    if int(axis) % int(a.ndim) != int(a.ndim) - 1 or not a.flags.c_contiguous:
        return None
    try:
        ax = int(a.ndim) - 1
        idx = cp.empty(a.shape, dtype=cp.int64)
        vals = cp.empty(a.shape, dtype=a.dtype)
        mine = _stream_of_thread(torch)
        caller = cp.cuda.get_current_stream()
        ready = cp.cuda.Event()
        ready.record(caller)
        done = torch.cuda.Event()
        with torch.cuda.device(int(a.device.id)), torch.cuda.stream(mine):
            cp.cuda.runtime.streamWaitEvent(int(mine.cuda_stream), int(ready.ptr))  # the inputs are ready on the caller's stream
            torch.sort(torch.as_tensor(a, device="cuda"), dim=ax, stable=True, out=(torch.as_tensor(vals, device="cuda"), torch.as_tensor(idx, device="cuda")))
            done.record(mine)
        cp.cuda.runtime.streamWaitEvent(int(caller.ptr), int(done.cuda_event), 0)  # what the caller queues next waits for the sort
        if torch.cuda.memory_reserved() > _CACHE_KEEP_BYTES:
            torch.cuda.empty_cache()
        return idx if argsort else vals
    except Exception as exc:
        log_throttle(logger, "torch_sort.failed", logging.WARNING, "torch sort failed (%s: %s); cupy sorts", type(exc).__name__, exc)
        try:
            torch.cuda.empty_cache()
        except Exception as exc2:  # nothing to release
            logger.debug("torch cache release failed: %s", exc2)
        return None
