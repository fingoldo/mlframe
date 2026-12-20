"""Fused joint counts of the resident pooled-gain-floor permutation null: one launch builds every (candidate, shuffle) contingency table.

``pooled_gain_floor_perms_cupy`` used to build the flat cell index of every sample as cupy expressions: ``x_codes[:, None, :] + yp[None, :, :]`` as an int64 ``(cc, pb, n)`` array, a second int64
array with the (candidate, shuffle) base added, and then ``cupyx.scatter_add`` of ones into the counts: about 40 bytes of traffic per sample and three launches (nvprof of the warm fit,
100000 x 100: ``cupy_scatter_add`` 620 launches of 11 ms, the int64 add 620 launches of 6 ms, copies besides: 5 percent of the fit's GPU time). Here a block owns one (candidate, shuffle)
pair, its threads read the candidate's codes and the shuffle's codes in order (both coalesced, at their own widths), add them into the table and flush it to the ``(cc * pb, max_jc)`` int32
counts; the table lives in shared memory (``max_jc`` is the product of two bin counts, a few hundred cells in practice; a table over 48 KB is left to the caller's scatter-add path). Counts are integers, so the
result is identical to the scatter-add histogram whatever the order of the additions.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from pyutilz.performance.gpu_hw_launch import block_size_for

_C_TYPES = {
    np.dtype(np.int8): "signed char",
    np.dtype(np.uint8): "unsigned char",
    np.dtype(np.int16): "short",
    np.dtype(np.uint16): "unsigned short",
    np.dtype(np.int32): "int",
    np.dtype(np.uint32): "unsigned int",
    np.dtype(np.int64): "long long",
}
_SHARED_TABLE_BYTES = 48 * 1024  # largest per-block table (the default dynamic shared-memory limit); a wider one is left to the caller's scatter-add path: global atomics lost 2x to it at 12000 cells

_SRC = r"""
extern "C" __global__
void perm_joint_counts(const {XT}* __restrict__ x, const {YT}* __restrict__ yp, const long long n, const int pb, const int max_jc,
                       int* __restrict__ counts) {
    // grid (candidates, shuffles): block (c, p) builds the contingency table of candidate c against shuffle p in shared memory. The cell of a sample is x[c, r] + yp[p, r] (x already
    // holds the candidate's block of cells, y the class code), which is below max_jc by construction.
    extern __shared__ int table[];
    const int c = blockIdx.x;
    const int p = blockIdx.y;
    const {XT}* xc = x + (long long)c * n;
    const {YT}* yr = yp + (long long)p * n;
    int* out = counts + ((long long)c * pb + p) * (long long)max_jc;
    for (int i = threadIdx.x; i < max_jc; i += blockDim.x) table[i] = 0;
    __syncthreads();
    for (long long r = threadIdx.x; r < n; r += blockDim.x) atomicAdd(&table[(int)xc[r] + (int)yr[r]], 1);
    __syncthreads();
    for (int i = threadIdx.x; i < max_jc; i += blockDim.x) out[i] = table[i];
}
"""

_KERNELS: dict = {}
_LOCK = threading.Lock()

# Version 2: a block owns one candidate and up to G shuffles, so a candidate's codes are read once per G shuffles instead of once per shuffle, with the G tables side by side in shared memory
# (row c * pb + p0 + g of the output is table g, so the block's G rows are one contiguous run); with one-byte codes on both sides and n a multiple of 4 a thread reads four rows of the candidate
# and of each shuffle as one 32-bit word and adds them as byte lanes (x + y < max_jc <= 256 per lane, no carry). The counts are integers: identical to version 1 whatever the order.
_SRC_V2 = r"""
extern "C" __global__
void perm_joint_counts_v2(const {XT}* __restrict__ x, const {YT}* __restrict__ yp, const long long n, const int pb, const int max_jc, int* __restrict__ counts) {
    extern __shared__ int table[];
    const int c = blockIdx.x;
    const int p0 = blockIdx.y * G;
    const int gn = min(G, pb - p0);
    const {XT}* xc = x + (long long)c * n;
    const {YT}* yr = yp + (long long)p0 * n;
    for (int i = threadIdx.x; i < gn * max_jc; i += blockDim.x) table[i] = 0;
    __syncthreads();
    long long r0 = 0;
#if VEC
    const long long n4 = n >> 2;
    const unsigned int* xw = (const unsigned int*)xc;
    for (long long w = threadIdx.x; w < n4; w += blockDim.x) {
        const unsigned int xv = xw[w];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g < gn) {
                const unsigned int s = xv + ((const unsigned int*)(yr + (long long)g * n))[w];
                int* t = table + g * max_jc;
                atomicAdd(&t[s & 0xffu], 1);
                atomicAdd(&t[(s >> 8) & 0xffu], 1);
                atomicAdd(&t[(s >> 16) & 0xffu], 1);
                atomicAdd(&t[s >> 24], 1);
            }
        }
    }
    r0 = n4 << 2;
#endif
    for (long long r = r0 + threadIdx.x; r < n; r += blockDim.x) {
        const int xv = (int)xc[r];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g < gn) atomicAdd(&table[g * max_jc + xv + (int)yr[(long long)g * n + r]], 1);
        }
    }
    __syncthreads();
    int* out = counts + ((long long)c * pb + p0) * (long long)max_jc;
    for (int i = threadIdx.x; i < gn * max_jc; i += blockDim.x) out[i] = table[i];
}
"""
# shuffles a block, 240 candidates x 100000 rows x 25 shuffles, 36 cells (GTX 1050 Ti, byte-vector loads): G 2 7.24, G 4 7.15, G 8 7.42, G 16 8.84 ms;
# version 1 18.84 ms, version 2 with scalar loads 14.84 ms (G 8): the 4-row loads carry most of the gain
# (nvprof: v1 occupancy 0.996, DRAM 30.0 GB/s, stall_memory_dependency 79 percent, the shared atomics; v2 at 38 registers had 0.74 occupancy, the cap at 32 registers
# compiles it to 30: 7.31 -> 7.05 ms, same tables)
_G_MAX = 4
_KERNELS_V2: dict = {}


def v2_enabled() -> bool:
    """Whether :func:`perm_joint_counts` runs version 2 (``MLFRAME_PERM_JOINT_V2=0`` keeps the block per (candidate, shuffle) kernel)."""
    import os

    return os.environ.get("MLFRAME_PERM_JOINT_V2", "1").strip().lower() not in ("0", "false", "off", "no")


def _get_kernel_v2(cp: Any, xt: str, yt: str, g: int, vec: bool) -> Any:
    """Compile (once per code types, shuffles a block and load width) the version 2 kernel."""
    key = (xt, yt, g, vec)
    with _LOCK:
        kern = _KERNELS_V2.get(key)
        if kern is None:
            src = _SRC_V2.replace("{XT}", xt).replace("{YT}", yt)
            kern = _KERNELS_V2[key] = cp.RawKernel(src, "perm_joint_counts_v2", options=(f"-DG={g}", f"-DVEC={int(vec)}", "--maxrregcount=32"))
    return kern


def _c_type(dtype: Any) -> str:
    """The CUDA type of an integer code array, or ``long long`` for a type this kernel has no spelling for (the caller widens first)."""
    return _C_TYPES.get(np.dtype(dtype), "long long")


def _get_kernel(cp: Any, xt: str, yt: str) -> Any:
    """Compile (once per code type pair) the joint-count kernel."""
    key = (xt, yt)
    with _LOCK:
        kern = _KERNELS.get(key)
        if kern is None:
            src = _SRC.replace("{XT}", xt).replace("{YT}", yt)
            kern = _KERNELS[key] = cp.RawKernel(src, "perm_joint_counts")
    return kern


def perm_joint_counts(cp: Any, x_codes: Any, yp: Any, max_jc: int) -> Any:
    """``(cc * pb, max_jc)`` int32 contingency tables (``None`` when one table does not fit the shared-memory limit: the caller keeps the scatter-add path) of the ``cc`` candidate rows of ``x_codes`` ``(cc, n)`` against the ``pb`` shuffles of ``yp`` ``(pb, n)``; row ``c * pb + p`` is the table
    of candidate ``c`` against shuffle ``p``. Both code arrays are read at their own integer width; a code is non-negative and ``x + y < max_jc``."""
    if int(max_jc) * 4 > _SHARED_TABLE_BYTES:
        return None
    cc, n = int(x_codes.shape[0]), int(x_codes.shape[1])
    pb = int(yp.shape[0])
    x = cp.ascontiguousarray(x_codes)
    y = cp.ascontiguousarray(yp)
    xt = _c_type(x.dtype)
    yt = _c_type(y.dtype)
    if xt == "long long" and x.dtype != cp.int64:
        x = x.astype(cp.int64)
    if yt == "long long" and y.dtype != cp.int64:
        y = y.astype(cp.int64)
    counts = cp.empty(cc * pb * int(max_jc), dtype=cp.int32)
    if v2_enabled():
        g = max(1, min(_G_MAX, pb, _SHARED_TABLE_BYTES // (int(max_jc) * 4)))
        g = 1 << (g.bit_length() - 1)  # a power of two: few compiled instances
        vec = x.dtype.itemsize == 1 and y.dtype.itemsize == 1 and int(max_jc) <= 256 and n % 4 == 0
        kern = _get_kernel_v2(cp, xt, yt, g, vec)
        threads = block_size_for(kern, dyn_smem=g * int(max_jc) * 4, work_items=(n // 4 if vec else n), pow2=True, max_width=1024)
        kern((cc, (pb + g - 1) // g), (threads,), (x, y, np.int64(n), np.int32(pb), np.int32(max_jc), counts), shared_mem=g * int(max_jc) * 4)
        return counts.reshape(cc * pb, int(max_jc))
    kern = _get_kernel(cp, xt, yt)
    threads = block_size_for(kern, dyn_smem=int(max_jc) * 4, work_items=n, pow2=True, max_width=1024)
    kern((cc, pb), (threads,), (x, y, np.int64(n), np.int32(pb), np.int32(max_jc), counts), shared_mem=int(max_jc) * 4)
    return counts.reshape(cc * pb, int(max_jc))
