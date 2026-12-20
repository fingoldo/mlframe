"""The candidate codes of the batched ``I(X; Y | Z)`` read from the resident matrix in its own type, transposed through a shared tile.

``conditional_mi_batched_dispatch`` built each candidate block as ``factors_dev[:, cand].T.astype(cp.int32, order="C")``: a fancy-index gather, then the generic strided copy that
transposes and widens, whose reads or writes are uncoalesced. At 100000 rows and 10007 candidates of int8 codes (GTX 1050 Ti, nvprof) the widening copy took 1150 ms a call and the
gather 179 ms, against 48 ms for the joint histogram and 12 ms for the entropies. Here one launch gathers and transposes the block into a ``(candidates, rows)`` matrix of the resident
type (a 32 x 32 tile through shared memory padded to 33 columns: the reads take adjacent candidate columns of one row, the writes adjacent rows of one candidate), and the joint histogram
reads those one-byte codes, so the block holds a quarter of the memory and the counts, hence the values, are the same as the int32 path's.

``MLFRAME_CMI_GATHER_KERNEL=0`` keeps the int32 widening path; ``MLFRAME_CMI_GATHER_B4=0`` keeps the generic tile and histogram for one-byte codes.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import numpy as np

_C_TYPES = {
    np.dtype(np.int8): "signed char",
    np.dtype(np.uint8): "unsigned char",
    np.dtype(np.int16): "short",
    np.dtype(np.uint16): "unsigned short",
    np.dtype(np.int32): "int",
}

_SRC = r"""
// coalescing-ok: the tile read takes adjacent candidate columns of one row per warp lane (adjacent addresses when the candidates are neighbouring columns) and the tile write takes adjacent rows of one output row, both through shared memory
extern "C" __global__ void cmi_gather_transpose(const {DT}* __restrict__ src, const long long ld, const long long n, const long long* __restrict__ cand, const int p,
                                                {DT}* __restrict__ out) {
    __shared__ {DT} tile[32][33];
    const int c = blockIdx.x * 32 + threadIdx.x;  // the candidate this lane reads
    const long long col = c < p ? cand[c] : 0;
    for (long long r0 = (long long)blockIdx.y * 32; r0 < n; r0 += (long long)gridDim.y * 32) {
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const long long row = r0 + threadIdx.y + j;
            if (c < p && row < n) tile[threadIdx.y + j][threadIdx.x] = src[row * ld + col];
        }
        __syncthreads();
        const long long row_out = r0 + threadIdx.x;
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int c_out = blockIdx.x * 32 + threadIdx.y + j;
            if (c_out < p && row_out < n) out[(long long)c_out * n + row_out] = tile[threadIdx.x][threadIdx.y + j];
        }
        __syncthreads();
    }
}

// coalescing-ok: one block per candidate, its threads stride over the candidate's own contiguous row of codes and the shared y / z columns
extern "C" __global__ void cmi_joint_hist_typed(const {DT}* __restrict__ Xc, const int* __restrict__ y, const int* __restrict__ z, int* __restrict__ joint_counts,
                                                const int n, const int p, const int nbx, const int nby, const int nbz) {
    extern __shared__ int sm[];  // nbx*nby*nbz ints
    const int cand = blockIdx.x;
    if (cand >= p) return;
    const int joint_size = nbx * nby * nbz;
    for (int i = threadIdx.x; i < joint_size; i += blockDim.x) sm[i] = 0;
    __syncthreads();
    const {DT}* xrow = Xc + (long long)cand * n;
    // merged id = cz + cx*nbz + cy*(nbx*nbz): Z fastest, then X, then Y (the int32 kernel's layout)
    for (int r = threadIdx.x; r < n; r += blockDim.x) {
        const int cell = z[r] + (int)xrow[r] * nbz + y[r] * (nbx * nbz);
        atomicAdd(&sm[cell], 1);
    }
    __syncthreads();
    int* out = joint_counts + (long long)cand * joint_size;
    for (int i = threadIdx.x; i < joint_size; i += blockDim.x) {
        if (sm[i] != 0) out[i] = sm[i];
    }
}
"""

# One-byte codes (the narrowed resident matrix): the generic tile moves one byte a thread per access and its writes are 32-byte transactions, the histogram reads one code
# byte and two int32 target / conditioning words a row (nvprof: 17 GB/s and 38 GB/s of DRAM). Here the tile is 32 candidates x 128 rows (16 loads in flight a thread) and a
# lane writes four rows packed in one word (128 bytes a warp), into rows padded to a multiple of 128; the histogram reads four codes as a word and a premixed ``z + y * nbx * nbz``
# base as four uint16 (three bytes a row instead of nine).
_SRC_B4 = r"""
// coalescing-ok: the tile read takes adjacent candidate columns of one row per warp lane; the write takes four packed rows a lane, adjacent words of one output row
extern "C" __global__ void cmi_gather_transpose_b4(const {DT}* __restrict__ src, const long long ld, const long long n, const long long* __restrict__ cand, const int p,
                                                   const long long ldo, {DT}* __restrict__ out) {
    __shared__ unsigned char tile[128][33];
    const int c = blockIdx.x * 32 + threadIdx.x;
    const long long col = c < p ? cand[c] : 0;
    for (long long r0 = (long long)blockIdx.y * 128; r0 < n; r0 += (long long)gridDim.y * 128) {
        #pragma unroll
        for (int j = 0; j < 128; j += 8) {
            const long long row = r0 + threadIdx.y + j;
            if (c < p && row < n) tile[threadIdx.y + j][threadIdx.x] = (unsigned char)src[row * ld + col];
        }
        __syncthreads();
        const int q = threadIdx.x;  // the lane packs rows r0 + 4q .. r0 + 4q + 3 (padding rows past n carry what the tile holds; no reader looks at them)
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            const int c_out = blockIdx.x * 32 + threadIdx.y + j;
            if (c_out < p && r0 + 4 * q < n) {
                const int cc = threadIdx.y + j;
                const unsigned int v = (unsigned int)tile[4 * q][cc] | ((unsigned int)tile[4 * q + 1][cc] << 8) | ((unsigned int)tile[4 * q + 2][cc] << 16)
                                       | ((unsigned int)tile[4 * q + 3][cc] << 24);
                ((unsigned int*)(out + (long long)c_out * ldo + r0))[q] = v;
            }
        }
        __syncthreads();
    }
}

// coalescing-ok: one block per candidate, its threads stride over the candidate's own contiguous row of codes (a word each) and the shared base column (four uint16 each)
extern "C" __global__ void cmi_joint_hist_b4(const {DT}* __restrict__ Xc, const long long ldx, const unsigned short* __restrict__ base, int* __restrict__ joint_counts,
                                             const int n, const int p, const int nbz, const int joint_size) {
    extern __shared__ int sm[];
    const int cand = blockIdx.x;
    if (cand >= p) return;
    for (int i = threadIdx.x; i < joint_size; i += blockDim.x) sm[i] = 0;
    __syncthreads();
    const unsigned char* xrow = (const unsigned char*)(Xc + (long long)cand * ldx);
    const unsigned int* xw = (const unsigned int*)xrow;
    const uint2* bw = (const uint2*)base;
    const int nq = n >> 2;
    for (int q = threadIdx.x; q < nq; q += blockDim.x) {
        const unsigned int xv = xw[q];
        const uint2 bv = bw[q];
        atomicAdd(&sm[(int)(bv.x & 0xFFFFu) + (int)(xv & 0xFFu) * nbz], 1);
        atomicAdd(&sm[(int)(bv.x >> 16) + (int)((xv >> 8) & 0xFFu) * nbz], 1);
        atomicAdd(&sm[(int)(bv.y & 0xFFFFu) + (int)((xv >> 16) & 0xFFu) * nbz], 1);
        atomicAdd(&sm[(int)(bv.y >> 16) + (int)(xv >> 24) * nbz], 1);
    }
    for (int r = (nq << 2) + threadIdx.x; r < n; r += blockDim.x) atomicAdd(&sm[(int)base[r] + (int)xrow[r] * nbz], 1);
    __syncthreads();
    int* out = joint_counts + (long long)cand * joint_size;
    for (int i = threadIdx.x; i < joint_size; i += blockDim.x) {
        if (sm[i] != 0) out[i] = sm[i];
    }
}
"""
_ROW_PAD = 128  # the b4 gather writes whole 128-row tiles

_MAX_GRID_Y = 65535
_LOCK = threading.Lock()
_MODULES: "dict[str, Any]" = {}  # C type -> compiled module; kernels only, no fit data


def gather_kernel_enabled() -> bool:
    """Whether the typed gather path runs (``MLFRAME_CMI_GATHER_KERNEL``, default on; ``0`` keeps the int32 widening path)."""
    return os.environ.get("MLFRAME_CMI_GATHER_KERNEL", "1").strip() != "0"


def gather_applies(factors_dev: Any) -> bool:
    """Whether the resident matrix suits the typed path: a type with a kernel and a unit column stride."""
    dt = np.dtype(factors_dev.dtype)
    return gather_kernel_enabled() and dt in _C_TYPES and factors_dev.ndim == 2 and int(factors_dev.strides[1]) == dt.itemsize


def _module(cp: Any, dt: np.dtype, b4: bool = False) -> Any:
    """The compiled module for code type ``dt`` (the one-byte kernels when ``b4``), built once per process."""
    c_type = _C_TYPES[dt]
    key = c_type + ("/b4" if b4 else "")
    with _LOCK:
        mod = _MODULES.get(key)
        if mod is None:
            mod = cp.RawModule(code=(_SRC_B4 if b4 else _SRC).replace("{DT}", c_type))
            _MODULES[key] = mod
    return mod


def b4_kernels_enabled() -> bool:
    """Whether one-byte codes take the packed kernels (``MLFRAME_CMI_GATHER_B4``, default on; ``0`` keeps the generic tile and histogram)."""
    return os.environ.get("MLFRAME_CMI_GATHER_B4", "1").strip() != "0"


def gathered_candidates(cp: Any, factors_dev: Any, cand: np.ndarray) -> Any:
    """The ``cand`` columns of the resident ``(n, P)`` matrix as a C-contiguous ``(len(cand), n)`` device matrix of its own type."""
    dt = np.dtype(factors_dev.dtype)
    n = int(factors_dev.shape[0])
    p = int(cand.shape[0])
    ld = int(factors_dev.strides[0]) // dt.itemsize
    cand_g = cp.asarray(np.ascontiguousarray(cand, dtype=np.int64))
    if dt.itemsize == 1 and b4_kernels_enabled():
        ldo = -(-n // _ROW_PAD) * _ROW_PAD
        out = cp.empty((p, ldo), dtype=dt)
        kernel = _module(cp, dt, b4=True).get_function("cmi_gather_transpose_b4")
        grid = ((p + 31) // 32, max(1, min(_MAX_GRID_Y, (n + _ROW_PAD - 1) // _ROW_PAD)))
        # launch-ok: the 32 x 8 block is the geometry of the 32 x 128 shared tile (each thread moves sixteen rows of it), not an occupancy choice
        kernel(grid, (32, 8), (factors_dev, np.int64(ld), np.int64(n), cand_g, np.int32(p), np.int64(ldo), out))
        return out[:, :n]  # a view: the histogram reads the padded row stride
    out = cp.empty((p, n), dtype=dt)
    kernel = _module(cp, dt).get_function("cmi_gather_transpose")
    grid = ((p + 31) // 32, max(1, min(_MAX_GRID_Y, (n + 31) // 32)))
    # launch-ok: the 32 x 8 block is the geometry of the 32 x 32 shared tile (each thread moves four rows of it), not an occupancy choice
    kernel(grid, (32, 8), (factors_dev, np.int64(ld), np.int64(n), cand_g, np.int32(p), out))
    return out


def joint_counts_typed(cp: Any, xc_g: Any, y_g: Any, z_g: Any, nbins_x: int, nbins_y: int, nbins_z: int, block_size: int = 256) -> Any:
    """The ``(p, nbins_x * nbins_y * nbins_z)`` int32 joint counts of the ``(p, n)`` typed candidate codes against the int32 ``y`` and ``z``, laid out as the int32 kernel's."""
    p, n = int(xc_g.shape[0]), int(xc_g.shape[1])
    joint_size = int(nbins_x) * int(nbins_y) * int(nbins_z)
    joint = cp.zeros((p, joint_size), dtype=cp.int32)
    dt = np.dtype(xc_g.dtype)
    ldx = int(xc_g.strides[0]) // dt.itemsize
    if dt.itemsize == 1 and b4_kernels_enabled() and ldx % 4 == 0 and int(xc_g.strides[1]) == 1 and joint_size <= 65536:
        base = (z_g + y_g * np.int32(int(nbins_x) * int(nbins_z))).astype(cp.uint16)  # the cell less the code's term: z + y * nbx * nbz < joint_size
        kernel = _module(cp, dt, b4=True).get_function("cmi_joint_hist_b4")
        # launch-ok: one block per candidate as the int32 kernel; 256 threads stride the rows a word at a time, the histogram is the block's shared memory
        kernel((p,), (block_size,), (xc_g, np.int64(ldx), base, joint, np.int32(n), np.int32(p), np.int32(nbins_z), np.int32(joint_size)), shared_mem=joint_size * 4)
        return joint
    kernel = _module(cp, np.dtype(xc_g.dtype)).get_function("cmi_joint_hist_typed")
    # launch-ok: one block per candidate as the int32 kernel; 256 threads stride the rows, the histogram is the block's shared memory
    kernel((p,), (block_size,), (xc_g, y_g, z_g, joint, np.int32(n), np.int32(p), np.int32(nbins_x), np.int32(nbins_y), np.int32(nbins_z)), shared_mem=joint_size * 4)
    return joint


__all__ = ["b4_kernels_enabled", "gather_applies", "gather_kernel_enabled", "gathered_candidates", "joint_counts_typed"]
