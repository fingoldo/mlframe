"""Split a staged ``(k, n)`` device block into ``k`` device arrays that each own their allocation, in one scatter launch through a table of their addresses.

The column stores (``_fe_frame_device_store``, ``_fe_resident_operands``) upload a group of columns as one block and keep each column as its own allocation, so an evicted column frees its memory
alone. The copy per row was one ``cupy_copy`` launch per column (2119 + 1006 in a 100000 x 1000 fit); the scatter is one launch and one small address upload per group.
``MLFRAME_FE_FRAME_STORE_SCATTER=0`` restores the copy per row.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

_SCATTER_SRC = r"""
extern "C" __global__ void scatter_rows_{T}(const {T}* __restrict__ src, const unsigned long long* __restrict__ dst, const long long n, const int k) {
    // a 2-D grid: rows on y (strided past 65535), elements of a row on x; no division per element (a 64-bit one is emulated)
    for (int r = blockIdx.y; r < k; r += gridDim.y) {
        {T}* __restrict__ out = reinterpret_cast<{T}*>(dst[r]);
        const {T}* __restrict__ in = src + (long long)r * n;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) out[i] = in[i];
    }
}
"""
_SCATTER_TYPES = {1: "unsigned char", 2: "unsigned short", 4: "unsigned int", 8: "unsigned long long"}
_SCATTER: dict = {}
_SCATTER_LOCK = threading.Lock()


def kernel(cp: Any, real: Any) -> Any:
    """The compiled row-scatter kernel for elements of the width of dtype ``real`` (the bits are copied, so one kernel per width serves every dtype of that width)."""
    itemsize = int(np.dtype(real).itemsize)
    key = (int(cp.cuda.Device().id), itemsize)
    with _SCATTER_LOCK:  # concurrent stage threads ask for the same width: one build
        fn = _SCATTER.get(key)
        if fn is None:
            t = _SCATTER_TYPES[int(itemsize)]
            name = "scatter_rows_" + t.replace(" ", "_")
            fn = cp.RawModule(code=_SCATTER_SRC.replace("scatter_rows_{T}", name).replace("{T}", t)).get_function(name)
            _SCATTER[key] = fn
    return fn


def _split_scatter_on() -> bool:
    """Whether a staged group is split into its columns by one scatter launch (default) or by one copy launch per column (``MLFRAME_FE_FRAME_STORE_SCATTER=0``, the reference)."""
    import os

    return os.environ.get("MLFRAME_FE_FRAME_STORE_SCATTER", "1").strip().lower() not in ("0", "false", "off", "no")


def split_rows(cp: Any, block: Any) -> list:
    """The rows of the C-contiguous ``(k, n)`` staging ``block`` as ``k`` separate device arrays, each with an allocation of its own (an evicted column frees its memory alone).
    One row is the block itself (no copy); more rows go out in ONE scatter launch through a table of their addresses, where a copy per row was ``k`` launches (2119 in a 100000 x 1000 fit)."""
    k = int(block.shape[0])
    if k == 1:
        return [block.reshape(-1)]
    if not _split_scatter_on() or int(block.dtype.itemsize) not in _SCATTER_TYPES or not block.flags.c_contiguous:
        return [block[r].copy() for r in range(k)]
    n = int(block.shape[1])
    rows = [cp.empty(n, dtype=block.dtype) for _ in range(k)]
    if n == 0:
        return rows
    table = cp.asarray(np.fromiter((int(r.data.ptr) for r in rows), dtype=np.uint64, count=k))
    threads = 256
    per_row = max(1, min((n + threads - 1) // threads, max(1, 8192 // max(1, k))))  # about 8192 blocks in all: enough to fill the card, each thread a few strides of its row
    kernel(cp, block.dtype)((per_row, min(k, 65535)), (threads,), (block, table, np.int64(n), np.int32(k)))  # launch-ok: rows on y, a row's elements on x
    del table  # the launch is ordered on the stream before any reuse of this memory
    return rows
