"""The min and the max of chosen columns of a row-major integer code matrix on the device, in one launch, read in place.

Win axis: the pair-admission pass took the code bounds of its blocks with a gather of the columns it uses, a min and a max over the gathered copy, a stack and a cast (four
launches and a copy of the columns per pass). Here the grid is column tiles of 32 x row chunks: a warp reads 32 chosen columns of one row, each block writes its chunk's
partial bounds, and the last block of a tile to finish (an arrival counter per tile) folds the chunks and writes the int64 bounds. The counter is reset by that last block, so
it is zero again when the launch ends (``zeroed_workspace``: one counter table per CUDA stream, zeroed once). The bounds are integers, exact in any order.

Profile (GTX 1050 Ti, 65 C, 1746 MHz; 130 sorted random columns of a 100000 x 1000 int8 matrix): 1.13 ms on the card, occupancy 0.98, IPC 0.52, DRAM read 84 GB/s of
the card's 112; load efficiency 12% because 130 scattered columns touch nearly every 32-byte sector of each 1000-byte row (the gather it replaces read the same sectors).
Wall with the host read: 1385 us against 5794 us for the gather chain, 642 us against 2367 us at 20 columns.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from ._zeroed_workspace import zeroed_workspace

_THREADS_X = 32
_THREADS_Y = 8
_MIN_ROWS_PER_CHUNK = 1024
_BLOCKS_PER_SM = 8

_SRC = r"""
extern "C" __global__ void __launch_bounds__(256)
column_bounds(const {CODE}* __restrict__ m, const long long n, const long long ld, const int* __restrict__ idx, const int u,
              const long long rows_per_chunk, long long* __restrict__ part, unsigned int* __restrict__ counter, long long* __restrict__ out)
{
    __shared__ long long s_lo[8][32];
    __shared__ long long s_hi[8][32];
    __shared__ int s_last;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int t = blockIdx.x * 32 + tx;
    long long lo = 0x7fffffffffffffffLL, hi = -0x7fffffffffffffffLL - 1;
    if (t < u) {
        const long long c = idx[t];
        const long long r0 = (long long)blockIdx.y * rows_per_chunk;
        const long long r1 = min(n, r0 + rows_per_chunk);
        for (long long r = r0 + ty; r < r1; r += 8) {
            const long long v = (long long)m[r * ld + c];
            lo = min(lo, v);
            hi = max(hi, v);
        }
    }
    s_lo[ty][tx] = lo;
    s_hi[ty][tx] = hi;
    __syncthreads();
    if (ty == 0) {
        #pragma unroll
        for (int l = 1; l < 8; ++l) {
            lo = min(lo, s_lo[l][tx]);
            hi = max(hi, s_hi[l][tx]);
        }
        if (t < u) {
            part[(2LL * blockIdx.y) * u + t] = lo;
            part[(2LL * blockIdx.y + 1) * u + t] = hi;
        }
        __threadfence();
    }
    __syncthreads();
    if (tx == 0 && ty == 0) {
        const unsigned int arrived = atomicAdd(counter + blockIdx.x, 1u);
        s_last = (arrived == gridDim.y - 1);
    }
    __syncthreads();
    if (s_last && ty == 0) {
        if (t < u) {
            const volatile long long* p = part;
            for (int k = 0; k < (int)gridDim.y; ++k) {
                lo = min(lo, p[(2LL * k) * u + t]);
                hi = max(hi, p[(2LL * k + 1) * u + t]);
            }
            out[t] = lo;
            out[u + t] = hi;
        }
        if (tx == 0) counter[blockIdx.x] = 0u;
    }
}
"""

_CODE_TYPES = {
    np.dtype(np.int8): "signed char",
    np.dtype(np.uint8): "unsigned char",
    np.dtype(np.int16): "short",
    np.dtype(np.uint16): "unsigned short",
    np.dtype(np.int32): "int",
    np.dtype(np.int64): "long long",
}

_MODULES: dict = {}
_SM_COUNT: dict = {}
_LOCK = threading.Lock()


def kernel(cp: Any, real: Any) -> Any:
    """The ``column_bounds`` kernel for codes of dtype ``real`` (an integer code type; one module per code type); registry factory."""
    key = np.dtype(real)
    with _LOCK:
        fn = _MODULES.get(key)
        if fn is None:
            fn = _MODULES[key] = cp.RawModule(code=_SRC.replace("{CODE}", _CODE_TYPES[key])).get_function("column_bounds")
        return fn


def sm_count(cp: Any) -> int:
    """The multiprocessor count of the current device (read once a device; the grid sizes of the single-launch reductions are a few blocks an SM)."""
    dev = int(cp.cuda.Device().id)
    with _LOCK:
        got = _SM_COUNT.get(dev)
        if got is None:
            got = _SM_COUNT[dev] = int(cp.cuda.Device(dev).attributes["MultiProcessorCount"])
        return got


def column_bounds(cp: Any, m: Any, cols: "Any") -> "np.ndarray | None":
    """``(2, len(cols))`` int64 host array of the min (row 0) and the max (row 1) of the columns ``cols`` of the 2-D device integer matrix ``m`` (rows contiguous in
    memory, any row pitch), read in place in one launch; ``None`` when ``m`` is not such a matrix, ``cols`` is empty or ``m`` has no rows."""
    if not isinstance(m, cp.ndarray) or m.ndim != 2 or np.dtype(m.dtype) not in _CODE_TYPES:
        return None
    item = int(m.dtype.itemsize)
    if int(m.strides[1]) != item or int(m.strides[0]) % item != 0:
        return None
    n = int(m.shape[0])
    idx = np.asarray(cols, dtype=np.int32)
    u = int(idx.shape[0])
    if n == 0 or u == 0:
        return None
    tiles = (u + _THREADS_X - 1) // _THREADS_X
    target = _BLOCKS_PER_SM * sm_count(cp)
    chunks = max(1, min((target + tiles - 1) // tiles, (n + _MIN_ROWS_PER_CHUNK - 1) // _MIN_ROWS_PER_CHUNK))
    rows_per_chunk = (n + chunks - 1) // chunks
    chunks = (n + rows_per_chunk - 1) // rows_per_chunk
    part = cp.empty(2 * chunks * u, dtype=cp.int64)
    out = cp.empty((2, u), dtype=cp.int64)
    kernel(cp, m.dtype)(  # launch-ok: the 32 x 8 tile is the layout the kernel's shared arrays are written for
        (tiles, chunks),
        (_THREADS_X, _THREADS_Y),
        (m, np.int64(n), np.int64(int(m.strides[0]) // item), cp.asarray(idx), np.int32(u), np.int64(rows_per_chunk), part, zeroed_workspace(cp, "column_bounds_arrivals", tiles, np.uint32), out),
    )
    return np.asarray(cp.asnumpy(out))


__all__ = ["column_bounds", "kernel", "sm_count"]
