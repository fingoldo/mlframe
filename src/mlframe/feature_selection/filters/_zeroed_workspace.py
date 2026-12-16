"""Persistent zeroed device buffers of kernels that zero what they used before they finish, one per device, CUDA stream and name.

A kernel that counts into a global table (atomic adds of row splits) or counts arriving blocks needs the table zeroed before it starts: a memset per call. When the kernel
itself puts every word it touched back to zero (the last block of a tile reads its counts, then clears them), the table is zero between launches and one allocation, zeroed
once, serves every call. Launches on one stream run in order, so a buffer per stream is never used by two launches at once. The memory is a direct device allocation, not a
pool chunk: a stage's private pool hands its chunks back when it is collected, and these buffers outlive the stage.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

_BUFFERS: dict = {}
_LOCK = threading.Lock()


def zeroed_workspace(cp: Any, name: str, size: int, dtype: Any) -> Any:
    """A zeroed 1-D device array of ``dtype`` with at least ``size`` elements for the kernel family ``name`` on the current device and stream; the caller's kernel must
    leave every element it changes at zero again. A larger request replaces the buffer with a new zeroed one (freeing the old one waits for the device)."""
    dtype = np.dtype(dtype)
    key = (str(name), dtype.str, int(cp.cuda.Device().id), int(cp.cuda.get_current_stream().ptr))
    size = max(1, int(size))
    with _LOCK:
        buf = _BUFFERS.get(key)
        if buf is None or int(buf.shape[0]) < size:
            cap = max(size, 64, 2 * int(buf.shape[0]) if buf is not None else 0)
            mem = cp.cuda.Memory(cap * dtype.itemsize)
            buf = cp.ndarray((cap,), dtype=dtype, memptr=cp.cuda.MemoryPointer(mem, 0))
            buf.fill(0)
            _BUFFERS[key] = buf
        return buf


__all__ = ["zeroed_workspace"]
