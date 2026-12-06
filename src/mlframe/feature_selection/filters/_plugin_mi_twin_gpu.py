"""GPU twin of ``_pairs_operand_floor._plugin_mi``: the plug-in mutual information of two integer code vectors, in one launch.

Kernel ``plugin_mi_block``: one block does the whole statistic. The rows are counted into a joint table held in shared memory (shared-memory integer
atomics, exact), the marginals are summed from the table, and every cell's term ``(c / n) * log(c * n / (px * py))`` is reduced with a tree in the block
accumulator. The block size is ``threads_for`` rounded down to a power of two. The joint table must fit the default 48 KB shared-memory budget, so
``n_x * n_y`` above 10000 cells returns ``None`` and the caller keeps the CPU path. Returns ``None`` without a usable CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading
from mlframe.utils.array_shape import length_of

_MAX_CELLS = 10000  # int32 joint table plus marginals within the 48 KB default shared-memory budget

_SRC = r"""
extern "C" __global__ void plugin_mi_block(const int* __restrict__ cx, const int* __restrict__ cy, const long long n, const int n_x, const int n_y,
        {ACC}* __restrict__ out)
{
    if (blockIdx.x != 0) return;
    extern __shared__ unsigned char smem[];
    const int tid = threadIdx.x, bd = blockDim.x;
    const int cells = n_x * n_y;
    int* joint = (int*)smem;
    int* px = joint + cells;
    int* py = px + n_x;
    {ACC}* red = ({ACC}*)(smem + ((size_t)(cells + n_x + n_y) * sizeof(int) + 7) / 8 * 8);
    for (int c = tid; c < cells; c += bd) joint[c] = 0;
    for (int a = tid; a < n_x; a += bd) px[a] = 0;
    for (int b = tid; b < n_y; b += bd) py[b] = 0;
    __syncthreads();
    for (long long i = tid; i < n; i += bd) atomicAdd(&joint[cx[i] * n_y + cy[i]], 1);
    __syncthreads();
    for (int a = tid; a < n_x; a += bd) {
        int s = 0;
        for (int b = 0; b < n_y; ++b) s += joint[a * n_y + b];
        px[a] = s;
    }
    for (int b = tid; b < n_y; b += bd) {
        int s = 0;
        for (int a = 0; a < n_x; ++a) s += joint[a * n_y + b];
        py[b] = s;
    }
    __syncthreads();
    const {ACC} total = ({ACC})n;
    {ACC} acc = ({ACC})0;
    for (int c = tid; c < cells; c += bd) {
        const int cnt = joint[c];
        if (cnt > 0) {
            const int a = c / n_y, b = c % n_y;
            acc += ((({ACC})cnt) / total) * log(((({ACC})cnt) * total) / (({ACC})px[a] * ({ACC})py[b]));
        }
    }
    red[tid] = acc;
    __syncthreads();
    for (int s = bd / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) out[0] = red[0];
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, acc: str) -> Any:
    """The block kernel, compiled once per accumulator type."""
    with _CACHE_LOCK:
        if acc not in _MODULES:
            _MODULES[acc] = cp.RawModule(code=_SRC.replace("{ACC}", acc), options=("--std=c++14",)).get_function("plugin_mi_block")
        return _MODULES[acc]


def _block_size(kern: Any, n: int) -> int:
    """``threads_for`` rounded down to a power of two, the tree reduction's requirement."""
    t = max(32, threads_for(kern, n))
    return 1 << (t.bit_length() - 1)


def plugin_mi_dev(codes_x: np.ndarray, codes_y: np.ndarray, n_x: int, n_y: int) -> "float | None":
    """Device twin of ``_plugin_mi``: the plug-in MI in nats, or ``None`` without a usable device or when the table exceeds the shared-memory budget."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    if n_x * n_y > _MAX_CELLS:
        return None
    n = int(length_of(codes_x))
    if n == 0:
        return 0.0
    import cupy as cp

    # Intentional float64: the statistic is compared at double precision against the host value, as the host sum is
    kern = _kernel(cp, "double")
    cx = cp.asarray(np.ascontiguousarray(codes_x, dtype=np.int32))
    cy = cp.asarray(np.ascontiguousarray(codes_y, dtype=np.int32))
    out = cp.zeros(1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    t = _block_size(kern, n)
    shared = ((n_x * n_y + n_x + n_y) * 4 + 7) // 8 * 8 + t * 8
    kern((1,), (t,), (cx, cy, cp.int64(n), cp.int32(n_x), cp.int32(n_y), out), shared_mem=shared)
    return float(out.get()[0])
