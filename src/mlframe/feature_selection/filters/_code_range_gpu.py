"""The smallest and the largest value of a device integer code array in one launch and one 16-byte read.

The batched-MI range guard (``_fe_batched_mi_guards._assert_codes_in_range``) took a min, a max and a stack (three launches) before its read. Here a grid-stride kernel folds the values a
thread reads, the lanes of a warp fold theirs with shuffles, and one ``atomicMin`` / ``atomicMax`` a warp lands in a two-word buffer seeded by a 16-byte upload (``minmax_i8`` of the analytic
gate, for every integer code type). The bounds are integers, exact in any order. A thread loads 16 bytes at a time (16 int8 codes) and reads the tail one by one.

GTX 1050 Ti, 100000x64 int8: 217 us against 250 us for ``cp.stack((a.min(), a.max())).get()``; load efficiency 100%, 78 GB/s, occupancy 0.80 (one byte a thread read at 257 us).
"""

from __future__ import annotations

import threading
from typing import Any, Optional

import numpy as np
from pyutilz.performance.gpu_hw_launch import block_size_for

from ._column_bounds_gpu import sm_count

_SRC = r"""
extern "C" __global__ void __launch_bounds__(256) code_range(const {CODE}* __restrict__ a, const long long total, long long* __restrict__ out) {
    long long lo = 0x7fffffffffffffffLL, hi = -0x7fffffffffffffffLL - 1;
    // 16 bytes a load (the array starts on an allocation boundary): VEC codes a thread an iteration, then the tail one by one
    const int VEC = 16 / (int)sizeof({CODE});
    const long long nvec = total / VEC;
    const uint4* __restrict__ a4 = (const uint4*)a;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nvec; i += stride) {
        const uint4 w = a4[i];
        const {CODE}* c = (const {CODE}*)&w;
        #pragma unroll
        for (int k = 0; k < 16 / (int)sizeof({CODE}); ++k) {
            const long long v = (long long)c[k];
            lo = min(lo, v);
            hi = max(hi, v);
        }
    }
    for (long long i = nvec * VEC + (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const long long v = (long long)a[i];
        lo = min(lo, v);
        hi = max(hi, v);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        lo = min(lo, __shfl_down_sync(0xffffffffu, lo, d));
        hi = max(hi, __shfl_down_sync(0xffffffffu, hi, d));
    }
    if ((threadIdx.x & 31) == 0) {
        atomicMin(out, lo);
        atomicMax(out + 1, hi);
    }
}
"""

_CODE_TYPES = {
    np.dtype(np.int8): "signed char",
    np.dtype(np.uint8): "unsigned char",
    np.dtype(np.int16): "short",
    np.dtype(np.uint16): "unsigned short",
    np.dtype(np.int32): "int",
    np.dtype(np.uint32): "unsigned int",
    np.dtype(np.int64): "long long",
}
_THREADS = 256
_BLOCKS_PER_SM = 8
_MODULES: dict = {}
_LOCK = threading.Lock()
_SEED = np.array([np.iinfo(np.int64).max, np.iinfo(np.int64).min], dtype=np.int64)


def kernel(cp: Any, real: Any) -> Any:
    """The ``code_range`` kernel for codes of dtype ``real`` (an integer code type; one module per type); registry factory."""
    key = np.dtype(real)
    with _LOCK:
        fn = _MODULES.get(key)
        if fn is None:
            fn = _MODULES[key] = cp.RawModule(code=_SRC.replace("{CODE}", _CODE_TYPES[key])).get_function("code_range")
        return fn


def code_range(cp: Any, a: Any) -> "Optional[tuple[int, int]]":
    """``(min, max)`` of the C-contiguous device integer array ``a`` from one launch and one read; ``None`` for another dtype, a non-contiguous or unaligned array or an empty one."""
    if not isinstance(a, cp.ndarray) or np.dtype(a.dtype) not in _CODE_TYPES or not a.flags.c_contiguous or int(a.data.ptr) % 16:
        return None  # the vector loads need a 16-byte aligned start (a view at an offset takes cupy's reductions)
    total = int(a.size)
    if total == 0:
        return None
    out = cp.asarray(_SEED)
    ker = kernel(cp, a.dtype)
    threads = block_size_for(ker, max_width=_THREADS)  # grid-stride with a warp fold: any warp multiple up to the launch bound
    blocks = max(1, min(-(-total // (threads * (16 // int(a.dtype.itemsize)))), _BLOCKS_PER_SM * sm_count(cp)))
    ker((blocks,), (threads,), (a, np.int64(total), out))
    lo, hi = (int(v) for v in out.get())
    return lo, hi


__all__ = ["code_range", "kernel"]
