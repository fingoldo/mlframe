"""One-launch device build of the external-validation candidate matrix ``out[:, e * n_ops + o] = op_o(param_a, ext_e)``.

``_gpu_resident_extval.gpu_materialise_extval_codes_host`` used to issue one cupy expression (one to three kernels) plus one column-assignment
kernel per (external factor, operand) pair: about 1.3 million launches in a 50k-row conjunction fit. This kernel computes every cell of the
``(n, n_ext * n_ops)`` matrix (the element type of the operands) in a single launch, with the arithmetic of ``_extval_op_gpu`` (and of ``_materialise_extval_njit``) op for op.

``extval_candidates_staged`` (the default, :func:`fused_extval_candidates_staged`) reads the external columns through a table of their addresses in 32-row tiles, a warp per output column
(lane = row, one op per warp) through a shared output tile; ``extval_candidates_ptrs`` (:func:`fused_extval_candidates_from_columns`, a thread per cell) serves more ops than the staged table
holds; ``extval_candidates_tiled`` (row tiles, a thread per output column) and ``extval_candidates`` (an ``(n_ext, n)`` stack) are the earlier versions.
"""

from __future__ import annotations

from typing import Any

import threading

import numpy as np

from pyutilz.performance.gpu_hw_launch import block_size_for

from ._kernel_types import ctype_of, render

_SOURCE = r"""
#define NAN_REAL (({REAL})__longlong_as_double(0x7ff8000000000000LL))
__device__ __forceinline__ {REAL} extval_op(const int op, const {REAL} a, const {REAL} b) {
    switch (op) {
        case 0: return a * b;
        case 1: return a + b;
        case 2: return a - b;
        case 3: return a / (b == ({REAL})0 ? ({REAL})1e-9 : b);
        case 4: return (isnan(a) || isnan(b)) ? NAN_REAL : (a > b ? a : b);
        case 5: return (isnan(a) || isnan(b)) ? NAN_REAL : (a < b ? a : b);
        case 6: return fabs(a - b);
        case 7: return (a > ({REAL})0 ? ({REAL})1 : (a < ({REAL})0 ? ({REAL})-1 : (a == ({REAL})0 ? ({REAL})0 : NAN_REAL))) * fabs(b);
        default: return a / (fabs(b) + ({REAL})1);
    }
}
// the external columns read where they live, through a table of their addresses (ext[e] is column e, n values): no stacked copy of them
extern "C" __global__ void extval_candidates_ptrs(const {REAL}* __restrict__ pa, const unsigned long long* __restrict__ ext, const int* __restrict__ ops,
                                                  {REAL}* __restrict__ out, const int n_ops, const long long K, const long long total) {
    long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= total) return;
    const long long i = idx / K;
    const long long c = idx - i * K;
    const long long e = c / n_ops;
    const {REAL}* col = reinterpret_cast<const {REAL}*>(ext[e]);
    out[idx] = extval_op(ops[c - e * n_ops], pa[i], col[i]);
}
// grid (row tiles), block (threads over the output columns): the tile's rows of pa and of every external column go to shared memory in coalesced reads (s_b padded to tile + 1 words
// per column, so the lanes of a warp, reading one row of different columns, hit different banks); each thread takes its output columns c (op and column decoded once) and writes them for every
// row of the tile, so a warp writes consecutive cells of one output row. 32-bit indices inside the tile, no division in the row loop.
extern "C" __global__ void extval_candidates_tiled(const {REAL}* __restrict__ pa, const unsigned long long* __restrict__ ext, const int* __restrict__ ops,
                                                   {REAL}* __restrict__ out, const long long n, const int n_ext, const int n_ops, const int tile) {
    extern __shared__ unsigned char smem[];
    {REAL}* s_a = ({REAL}*)smem;
    {REAL}* s_b = s_a + tile;
    const int pitch = tile + 1;
    const long long row0 = (long long)blockIdx.x * tile;
    const int rows = (int)min((long long)tile, n - row0);
    const int tid = threadIdx.x;
    for (int r = tid; r < rows; r += blockDim.x) s_a[r] = pa[row0 + r];
    for (int idx = tid; idx < n_ext * tile; idx += blockDim.x) {
        const int e = idx / tile, r = idx - e * tile;
        if (r < rows) s_b[e * pitch + r] = reinterpret_cast<const {REAL}*>(ext[e])[row0 + r];
    }
    __syncthreads();
    const int K = n_ext * n_ops;
    {REAL}* o_tile = out + row0 * K;
    for (int c = tid; c < K; c += blockDim.x) {
        const int e = c / n_ops;
        const int op = ops[c - e * n_ops];
        const {REAL}* b = s_b + e * pitch;
        for (int r = 0; r < rows; ++r) o_tile[(long long)r * K + c] = extval_op(op, s_a[r], b[r]);
    }
}
// grid (32-row tiles), block (warps): the output columns go a chunk of cw (a power of two) at a time. Per chunk the tiles of the external columns it reads are staged (coalesced), then a warp
// computes one output column for the 32 rows, lane = row, so every lane of a warp applies the same op (no divergence), into a padded shared tile; the tile is then written row by row,
// cw consecutive cells per row. The shift ``cw_shift`` = log2(cw) replaces every division in the write loop.
extern "C" __global__ void extval_candidates_staged(const {REAL}* __restrict__ pa, const unsigned long long* __restrict__ ext, const int* __restrict__ ops,
                                                    {REAL}* __restrict__ out, const long long n, const int n_ext, const int n_ops, const int cw_shift) {
    extern __shared__ unsigned char smem[];
    const int cw_max = 1 << cw_shift;
    {REAL}* s_a = ({REAL}*)smem;              // 32
    {REAL}* s_o = s_a + 32;                   // 32 x (cw_max + 1)
    {REAL}* s_b = s_o + 32 * (cw_max + 1);    // (cw_max + 1) x 33
    const long long row0 = (long long)blockIdx.x * 32;
    const int rows = (int)min(32LL, n - row0);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;
    __shared__ int s_ops[16];
    if (tid < rows) s_a[tid] = pa[row0 + tid];
    if (tid < n_ops) s_ops[tid] = ops[tid];
    const int K = n_ext * n_ops;
    const int col = tid & (cw_max - 1);
    const int row_step = blockDim.x >> cw_shift;
    const long long row_jump = (long long)row_step * K;
    // the first column of this warp in a chunk, as (external column, op), advanced by additions: no division per column
    int we = warp / n_ops, wo = warp - (warp / n_ops) * n_ops;
    const int step_e = warps / n_ops, step_o = warps - (warps / n_ops) * n_ops;
    for (int c0 = 0; c0 < K; c0 += cw_max) {
        const int cw = min(cw_max, K - c0);
        const int e0 = c0 / n_ops;
        const int ne = (c0 + cw - 1) / n_ops - e0 + 1;
        for (int idx = tid; idx < ne * 32; idx += blockDim.x) {
            const int e = idx >> 5, r = idx & 31;
            if (r < rows) s_b[e * 33 + r] = reinterpret_cast<const {REAL}*>(ext[e0 + e])[row0 + r];
        }
        __syncthreads();
        int e = we, o = wo;  // the column c0 + warp
        for (int cc = warp; cc < cw; cc += warps) {
            if (lane < rows) s_o[lane * (cw_max + 1) + cc] = extval_op(s_ops[o], s_a[lane], s_b[(e - e0) * 33 + lane]);
            e += step_e; o += step_o;
            if (o >= n_ops) { o -= n_ops; ++e; }
        }
        __syncthreads();
        if (col < cw) {
            const int r0 = tid >> cw_shift;
            {REAL}* dst = out + (row0 + r0) * K + c0 + col;
            for (int r = r0; r < rows; r += row_step, dst += row_jump) *dst = s_o[r * (cw_max + 1) + col];
        }
        __syncthreads();
        // the column c0 + cw_max + warp: cw_max columns further
        we += cw_max / n_ops; wo += cw_max - (cw_max / n_ops) * n_ops;
        if (wo >= n_ops) { wo -= n_ops; ++we; }
    }
}
extern "C" __global__ void extval_candidates(const {REAL}* __restrict__ pa, const {REAL}* __restrict__ ext, const int* __restrict__ ops,
                                             {REAL}* __restrict__ out, const long long n, const int n_ops, const long long K, const long long total) {
    long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= total) return;
    const long long i = idx / K;
    const long long c = idx - i * K;
    const long long e = c / n_ops;
    const {REAL} a = pa[i];
    const {REAL} b = ext[e * n + i];
    {REAL} r;
    switch (ops[c - e * n_ops]) {
        case 0: r = a * b; break;
        case 1: r = a + b; break;
        case 2: r = a - b; break;
        case 3: r = a / (b == ({REAL})0 ? ({REAL})1e-9 : b); break;
        case 4: r = (isnan(a) || isnan(b)) ? NAN_REAL : (a > b ? a : b); break;
        case 5: r = (isnan(a) || isnan(b)) ? NAN_REAL : (a < b ? a : b); break;
        case 6: r = fabs(a - b); break;
        case 7: r = (a > ({REAL})0 ? ({REAL})1 : (a < ({REAL})0 ? ({REAL})-1 : (a == ({REAL})0 ? ({REAL})0 : NAN_REAL))) * fabs(b); break;
        default: r = a / (fabs(b) + ({REAL})1); break;
    }
    out[idx] = r;
}
"""

_KERNELS: dict = {}
_KERNELS_LOCK = threading.Lock()


def _kernel(cp: Any, real: Any, name: str) -> Any:
    """The compiled entry ``name`` for the element type ``real`` (one module per type)."""
    key = (ctype_of(real), name)
    with _KERNELS_LOCK:
        kernel = _KERNELS.get(key)
        if kernel is None:
            kernel = _KERNELS[key] = cp.RawKernel(render(_SOURCE, real=real), name)
    return kernel


_TILE_SHARED_BYTES = 40 * 1024  # shared bytes a block of the tiled kernel stages at most (the 48 KB static limit with room for the launch)
_TILE_ROWS = 32  # rows a block stages: 128-byte reads of a float32 column, and enough output rows per thread to amortise the staging


def kernel_staged(cp: Any, real: Any = np.float32) -> Any:
    """``extval_candidates_staged`` for the element type ``real``; registry factory."""
    return _kernel(cp, np.dtype(real).type, "extval_candidates_staged")


def fused_extval_candidates_staged(cp: Any, pa: Any, cols: "list", ops: Any) -> Any:
    """:func:`fused_extval_candidates_from_columns` in 32-row tiles with warp-uniform ops (a warp computes one output column, a lane per row) through a shared output tile written in coalesced
    rows. Equal to it cell for cell. The output chunk is 128 columns for float32 and 64 for double, so the staging stays near 34 KB of shared memory for any column count. ``None`` for more
    than 16 ops (the block keeps them in a 16-entry shared table).

    Profiled (nvprof, 100000 rows x 125 columns x 6 ops, float32, GTX 1050 Ti): 7.3 ms against 14.6 ms for the per-cell address-table kernel, 10.9 ms for the shared row tiles and 17.0 ms for the
    stack plus the stacked kernel; warp execution efficiency 99.7 percent (48 percent for the row tiles, whose lanes took different ops), occupancy 0.62, IPC 2.6, no local memory."""
    if int(ops.shape[0]) > 16:
        return None
    real = np.float32 if pa.dtype == cp.float32 else np.float64  # Intentional float64: the fused op is evaluated in the element type of its operand
    item = np.dtype(real).itemsize
    cw_shift = 7 if item == 4 else 6
    cw = 1 << cw_shift
    cols = [c if c.dtype == pa.dtype and c.flags.c_contiguous else cp.ascontiguousarray(c, dtype=pa.dtype) for c in cols]
    kernel = _kernel(cp, real, "extval_candidates_staged")
    n = int(pa.shape[0])
    n_ops = int(ops.shape[0])
    table = cp.asarray(np.array([c.data.ptr for c in cols], dtype=np.uint64))
    out = cp.empty((n, len(cols) * n_ops), dtype=pa.dtype)
    shared = (32 + 32 * (cw + 1) + (cw + 1) * 33) * item
    block = max(cw, min(1024, block_size_for(kernel, dyn_smem=shared, work_items=32 * cw)))  # at least one thread per chunk column for the write loop; a multiple of cw
    block -= block % cw
    kernel((-(-n // 32),), (block,), (pa, table, ops, out, cp.int64(n), cp.int32(len(cols)), cp.int32(n_ops), cp.int32(cw_shift)), shared_mem=shared)
    return out


def fused_extval_candidates_tiled(cp: Any, pa: Any, cols: "list", ops: Any) -> Any:
    """:func:`fused_extval_candidates_from_columns` by row tiles staged in shared memory (coalesced reads of every column, consecutive writes, no 64-bit division per cell); ``None`` when
    not even four rows of every column fit a block's shared memory (the caller then runs the per-cell kernel). Equal to it cell for cell."""
    real = np.float32 if pa.dtype == cp.float32 else np.float64  # Intentional float64: the fused op is evaluated in the element type of its operand
    item = np.dtype(real).itemsize
    tile = _TILE_ROWS
    while tile >= 4 and (tile + len(cols) * (tile + 1)) * item > _TILE_SHARED_BYTES:
        tile //= 2
    if tile < 4:
        return None
    cols = [c if c.dtype == pa.dtype and c.flags.c_contiguous else cp.ascontiguousarray(c, dtype=pa.dtype) for c in cols]
    kernel = _kernel(cp, real, "extval_candidates_tiled")
    n = int(pa.shape[0])
    n_ops = int(ops.shape[0])
    table = cp.asarray(np.array([c.data.ptr for c in cols], dtype=np.uint64))
    out = cp.empty((n, len(cols) * n_ops), dtype=pa.dtype)
    shared = (tile + len(cols) * (tile + 1)) * item
    block = block_size_for(kernel, dyn_smem=shared, work_items=len(cols) * n_ops)
    kernel((-(-n // tile),), (block,), (pa, table, ops, out, cp.int64(n), cp.int32(len(cols)), cp.int32(n_ops), cp.int32(tile)), shared_mem=shared)
    return out


def fused_extval_candidates_from_columns(cp: Any, pa: Any, cols: "list", ops: Any) -> Any:
    """``(n, len(cols) * n_ops)`` device matrix of every ``op(pa, col)`` in the element type of ``pa``, the external columns ``cols`` (contiguous ``(n,)`` device arrays of that type) read in
    place through one table of their addresses: no ``(n_ext, n)`` stack is built (up to 50 MB a call in the 100000 x 1000 fit). Equal to :func:`fused_extval_candidates` of their stack."""
    real = np.float32 if pa.dtype == cp.float32 else np.float64  # Intentional float64: the fused op is evaluated in the element type of its operand
    cols = [c if c.dtype == pa.dtype and c.flags.c_contiguous else cp.ascontiguousarray(c, dtype=pa.dtype) for c in cols]
    kernel = _kernel(cp, real, "extval_candidates_ptrs")
    n = int(pa.shape[0])
    n_ops = int(ops.shape[0])
    table = cp.asarray(np.array([c.data.ptr for c in cols], dtype=np.uint64))
    out = cp.empty((n, len(cols) * n_ops), dtype=pa.dtype)
    total = n * len(cols) * n_ops
    block = block_size_for(kernel, work_items=total)
    kernel(((total + block - 1) // block,), (block,), (pa, table, ops, out, cp.int32(n_ops), cp.int64(len(cols) * n_ops), cp.int64(total)))
    return out  # cols stay referenced by the caller's list until this returns; the pool reuses their memory only after the stream has run the launch


def fused_extval_candidates(cp: Any, pa: Any, ext_stack: Any, ops: Any) -> Any:
    """``(n, n_ext * n_ops)`` device matrix of every ``op(pa, ext_e)`` in the element type of ``pa`` (float32 or double); ``ext_stack`` is ``(n_ext, n)`` of the same type, ``ops`` the int32 op codes.

    The kernel is compiled once per element type and the type follows the buffers that are launched, so a float32 operand never meets a ``double*`` kernel."""
    real = np.float32 if pa.dtype == cp.float32 else np.float64  # Intentional float64: the fused op is evaluated in the element type of its operand
    if ext_stack.dtype != pa.dtype:
        ext_stack = ext_stack.astype(pa.dtype)
    kernel = _kernel(cp, real, "extval_candidates")
    n = int(pa.shape[0])
    n_ext = int(ext_stack.shape[0])
    n_ops = int(ops.shape[0])
    out = cp.empty((n, n_ext * n_ops), dtype=pa.dtype)
    total = n * n_ext * n_ops
    block = block_size_for(kernel, work_items=total)
    kernel(((total + block - 1) // block,), (block,), (pa, ext_stack, ops, out, cp.int64(n), cp.int32(n_ops), cp.int64(n_ext * n_ops), cp.int64(total)))
    return out
