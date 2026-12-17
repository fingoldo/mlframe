"""128-bit content key of a C-contiguous device array, computed on the card: only 16 bytes cross the bus.

The key is two wrapping 64-bit sums, over the array's words, of a splitmix64 finalizer applied to the word mixed with its position (one position constant per lane), plus the shape and the
dtype. The sums are exact integer arithmetic modulo 2**64, so the order the threads add in never changes the key. Equal content gives equal keys; two different contents share a key with
probability about 2**-128 per pair. Memos of results that are a pure function of a resident operand key on it (the noise gate result of a candidate chunk that a later FE step builds again).

The array is read as 64-bit words and a tail of fewer than 8 bytes, or byte by byte when its start is not 8-byte aligned (a view inside a larger buffer; such a view keys differently from an aligned copy of the same bytes, which only costs a memo miss); a non-contiguous view has no key (``None``), because hashing it would need a copy.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from mlframe.utils.log_throttle import log_throttle

from ._raw_module_cache import RawModuleCache

logger = logging.getLogger(__name__)

_THREADS = 256  # the shared reduction arrays are sized for it

_SRC = r"""
__device__ __forceinline__ unsigned long long mix64(unsigned long long z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// words[0:m] are the 8-byte words of the array, tail[0:t] its last t < 8 bytes (word position m + j); with m == 0 every byte is a word of its own (a view whose start is not 8-byte aligned)
extern "C" __global__ void content_hash(const unsigned long long* __restrict__ words, const long long m, const unsigned char* __restrict__ tail, const long long t,
                                        unsigned long long* __restrict__ out) {
    __shared__ unsigned long long s1[256], s2[256];
    unsigned long long h1 = 0ULL, h2 = 0ULL;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    for (long long i = gid; i < m; i += stride) {
        const unsigned long long w = words[i];
        const unsigned long long pos = (unsigned long long)i;
        h1 += mix64(w ^ (pos * 0x9E3779B97F4A7C15ULL));
        h2 += mix64(w + (pos + 1ULL) * 0xC2B2AE3D27D4EB4FULL);
    }
    for (long long j = gid; j < t; j += stride) {  // the bytes after the last whole word, outside the word loop so it carries no branch
        const unsigned long long w = (unsigned long long)tail[j];
        const unsigned long long pos = (unsigned long long)(m + j);
        h1 += mix64(w ^ (pos * 0x9E3779B97F4A7C15ULL));
        h2 += mix64(w + (pos + 1ULL) * 0xC2B2AE3D27D4EB4FULL);
    }
    s1[threadIdx.x] = h1;
    s2[threadIdx.x] = h2;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) { s1[threadIdx.x] += s1[threadIdx.x + s]; s2[threadIdx.x] += s2[threadIdx.x + s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { atomicAdd(&out[0], s1[0]); atomicAdd(&out[1], s2[0]); }
}
"""
_MODULE = RawModuleCache(_SRC)


def _grid(cp: Any, m: int) -> int:
    """Blocks for ``m`` words: enough to fill every SM a few times over, never more than the words need."""
    try:
        sms = int(cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["multiProcessorCount"])
    except Exception as exc:  # best-effort: an unreadable property gives a grid that still fills a small card
        log_throttle(logger, "resident_content_key.sm_count", logging.WARNING, "device content key: SM count unreadable (%s: %s); hashing with a grid for 8 SMs", type(exc).__name__, exc)
        sms = 8
    return max(1, min((m + _THREADS - 1) // _THREADS, sms * 8))


def device_content_key(cp: Any, arr: Any) -> Optional[tuple]:
    """``(shape, dtype, hash1, hash2)`` of the device array ``arr``, or ``None`` when it is not C-contiguous (a view with gaps)."""
    if not arr.flags.c_contiguous:
        return None
    nbytes = int(arr.nbytes)
    out = cp.zeros(2, dtype=cp.uint64)
    if nbytes:
        flat = arr.reshape(-1).view(cp.uint8)
        aligned = int(arr.data.ptr) % 8 == 0
        m = nbytes // 8 if aligned else 0
        words = flat[: m * 8].view(cp.uint64) if m else out  # a dummy pointer when there are no whole words
        tail = flat[m * 8 :] if m * 8 < nbytes else flat[:1]
        total = m + (nbytes - m * 8)
        _MODULE.get(cp).get_function("content_hash")(
            (_grid(cp, total),), (_THREADS,), (words, np.int64(m), tail, np.int64(nbytes - m * 8), out)
        )  # launch-ok: the shared reduction is sized for 256 threads
    h = cp.asnumpy(out)
    return (tuple(int(s) for s in arr.shape), str(arr.dtype), int(h[0]), int(h[1]))
