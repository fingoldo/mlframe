"""The batched CMI of SEVERAL conditioning codes in one device workload and one read, with a numba CPU twin.

``batched_cmi_gpu`` scores the columns of one candidate matrix against one conditioning code ``z``: about a dozen blocking reads per call. A caller with many groups of candidates,
each group with its own ``z``, paid those reads once per group. Here the groups are concatenated into column blocks (``block_cols`` columns each, bounded by the device memory),
and one segmented RawKernel launch per block counts the four joint histograms of every column at once: ``z``, ``(y, z)``, ``(x, z)`` and ``(x, y, z)``. The entropies and the occupied
cell counts are then reduced on the device, and one read returns the values of all groups, in the order of the groups and of the columns.

``batched_cmi_groups_cpu`` is the numba twin: the same plug-in and Miller-Madow assembly, one column at a time on the host.
"""

from __future__ import annotations

import threading
from typing import Any, Sequence

import numpy as np
from numba import njit
from pyutilz.performance.kernel_tuning.registry import kernel_tuner

#: Bytes of the device histograms one column block may take (the largest is the ``(x, y, z)`` one, ``B * kx * ky * kz`` int32 cells).
_BLOCK_HIST_BYTES = 256 * 1024 * 1024
_THREADS = 256

# One thread per (row, column) of the block: four atomic increments into the per-column histograms. The codes are ``{XT}`` (int64 here), the counts ``int``.
_SEG_COUNT_SRC = r"""
extern "C" __global__ void seg_joint_counts(const {XT}* __restrict__ X, const {XT}* __restrict__ Z, const {XT}* __restrict__ Y,
                                            int* __restrict__ c_z, int* __restrict__ c_yz, int* __restrict__ c_xz, int* __restrict__ c_xyz,
                                            const long long n, const int B, const int kx, const int ky, const int kzm)
{
    long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= n * (long long)B) return;
    long long i = t / B;
    long long c = t % B;
    long long x = (long long)X[t];
    long long z = (long long)Z[t];
    long long y = (long long)Y[i];
    atomicAdd(&c_z[c * kzm + z], 1);
    atomicAdd(&c_yz[(c * ky + y) * kzm + z], 1);
    atomicAdd(&c_xz[(c * kx + x) * kzm + z], 1);
    atomicAdd(&c_xyz[((c * kx + x) * ky + y) * kzm + z], 1);
}
"""

# The same counts with ONE atomic per (row, column): only the ``(x, y, z)`` histogram is counted, the ``z``, ``(y, z)`` and ``(x, z)`` ones are sums of it over the other axes (exact integers), taken on the
# device after the launch. The four-atomic kernel above stays as the reference and the fallback.
_SEG_XYZ_SRC = r"""
extern "C" __global__ void seg_joint_counts_xyz(const {XT}* __restrict__ X, const {ZT}* __restrict__ Z, const int* __restrict__ gidx, const {YT}* __restrict__ Y, int* __restrict__ c_xyz,
                                                const long long n, const int B, const int G, const int kx, const int ky, const int kzm)
{
    long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= n * (long long)B) return;
    long long i = t / B;
    long long c = t % B;
    long long x = (long long)X[t];
    long long z = (long long)Z[i * G + gidx[c]];  // the conditioning code of the column's group (a column of the (n, G) matrix: no per-column gather of it)
    long long y = (long long)Y[i];
    atomicAdd(&c_xyz[((c * kx + x) * ky + y) * kzm + z], 1);
}
"""

_SEG_XYZ_SMEM_SRC = r"""
// coalescing-ok: the 32 lanes of a warp take 32 consecutive columns of ONE row (X[i * B + c], c = tile * 32 + lane), so the warp reads a contiguous run; Z and Y are broadcast reads of one row (nvprof: gld_efficiency 35.8% from the broadcasts, dram read 19 GB/s, 5.85 ms against 48.3 ms for the four-atomic kernel)
extern "C" __global__ void seg_joint_counts_xyz_smem(const {XT}* __restrict__ X, const {ZT}* __restrict__ Z, const int* __restrict__ gidx, const {YT}* __restrict__ Y, int* __restrict__ c_xyz,
                                                     const long long n, const int B, const int G, const int kx, const int ky, const int kzm, const int pstride)
{
    // one block = a tile of 32 columns (a lane per column) by a stride of rows (a warp per row): the (x, y, z) histograms of the tile live in shared memory (a column's table is padded to an odd
    // length, so the 32 lanes hit 32 banks) and are added to the global ones once at the end
    extern __shared__ int hist[];
    const int cells = kx * ky * kzm;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarp = blockDim.x >> 5;
    const long long c = (long long)blockIdx.x * 32 + lane;
    for (int j = threadIdx.x; j < 32 * pstride; j += blockDim.x) hist[j] = 0;
    __syncthreads();
    if (c < B) {
        const int g = gidx[c];
        for (long long i = (long long)blockIdx.y * nwarp + warp; i < n; i += (long long)gridDim.y * nwarp) {
            const long long x = (long long)X[i * B + c];
            const long long z = (long long)Z[i * G + g];
            const long long y = (long long)Y[i];
            atomicAdd(&hist[lane * pstride + (int)((x * ky + y) * kzm + z)], 1);
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < 32 * pstride; j += blockDim.x) {
        const int col = j / pstride, cell = j - col * pstride;
        const long long cc = (long long)blockIdx.x * 32 + col;
        if (cell < cells && cc < B && hist[j] != 0) atomicAdd(&c_xyz[cc * cells + cell], hist[j]);
    }
}
"""

# One block per column: the column's (x, y, z) table is read once; its occupied cells give the (x, y, z) entropy and count, and are added into the (x, z), (y, z) and z marginals in shared
# memory, whose entropies and counts follow; the CMI is assembled by thread 0. One launch and one (5, B) matrix in place of the three marginal sums, four entropy reductions with their four
# counts, the assembly chain and five casts with five reads. The reference chain (``_block_cmi_chain``) stays for marginals too wide for shared memory.
_SEG_FINISH_SRC = r"""
#define FIN_THREADS 128
extern "C" __global__ void seg_cmi_finish(const int* __restrict__ c_xyz, const int B, const int kx, const int ky, const int kzm, const {ACC} inv, const {ACC} inv2n,
                                          {ACC}* __restrict__ out)
{
    extern __shared__ int marg[];  // (x, z): kx * kzm, then (y, z): ky * kzm, then z: kzm
    __shared__ {ACC} red_h[4][FIN_THREADS];
    __shared__ long long red_k[4][FIN_THREADS];
    const int c = blockIdx.x, tid = threadIdx.x;
    const int cells = kx * ky * kzm, nxz = kx * kzm, nyz = ky * kzm, nm = nxz + nyz + kzm;
    int* m_xz = marg;
    int* m_yz = marg + nxz;
    int* m_z = marg + nxz + nyz;
    for (int j = tid; j < nm; j += FIN_THREADS) marg[j] = 0;
    __syncthreads();
    const int* t = c_xyz + (long long)c * cells;
    {ACC} s_xyz = 0, s_xz = 0, s_yz = 0, s_z = 0;
    long long k_xyz = 0, k_xz = 0, k_yz = 0, k_z = 0;
    for (int j = tid; j < cells; j += FIN_THREADS) {
        const int v = t[j];
        if (v > 0) {
            const {ACC} p = ({ACC})v * inv;
            s_xyz += p * log(p);
            ++k_xyz;
            const int z = j % kzm, xy = j / kzm, y = xy % ky, x = xy / ky;
            atomicAdd(&m_xz[x * kzm + z], v);
            atomicAdd(&m_yz[y * kzm + z], v);
            atomicAdd(&m_z[z], v);
        }
    }
    __syncthreads();
    for (int j = tid; j < nm; j += FIN_THREADS) {
        const int v = marg[j];
        if (v > 0) {
            const {ACC} p = ({ACC})v * inv;
            const {ACC} e = p * log(p);
            if (j < nxz) { s_xz += e; ++k_xz; } else if (j < nxz + nyz) { s_yz += e; ++k_yz; } else { s_z += e; ++k_z; }
        }
    }
    red_h[0][tid] = s_xyz; red_h[1][tid] = s_xz; red_h[2][tid] = s_yz; red_h[3][tid] = s_z;
    red_k[0][tid] = k_xyz; red_k[1][tid] = k_xz; red_k[2][tid] = k_yz; red_k[3][tid] = k_z;
    __syncthreads();
    for (int w = FIN_THREADS >> 1; w > 0; w >>= 1) {
        if (tid < w) {
            for (int q = 0; q < 4; ++q) { red_h[q][tid] += red_h[q][tid + w]; red_k[q][tid] += red_k[q][tid + w]; }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const {ACC} h_xyz = -red_h[0][0], h_xz = -red_h[1][0], h_yz = -red_h[2][0], h_z = -red_h[3][0];
        const long long kxyz = red_k[0][0], kxz = red_k[1][0], kyz = red_k[2][0], kz = red_k[3][0];
        const {ACC} v = (h_xz - h_xyz + (h_yz - h_z)) - ({ACC})((kxyz - kxz) + (kz - kyz)) * inv2n;
        out[c] = v > 0.0 ? v : 0.0;
        out[B + c] = ({ACC})kz;
        out[2 * B + c] = ({ACC})kxz;
        out[3 * B + c] = ({ACC})kyz;
        out[4 * B + c] = ({ACC})kxyz;
    }
}
"""
_SEG_FINISH_LUT_SRC = r"""
#define FIN_THREADS 128
// the entropy terms are read from the table ent[v] = -(v / n) ln(v / n): a {ACC} log per occupied cell runs at 1/32 of the fp32 rate on consumer cards
extern "C" __global__ void seg_cmi_finish_lut(const int* __restrict__ c_xyz, const int B, const int kx, const int ky, const int kzm, const {ACC}* __restrict__ ent, const {ACC} inv2n,
                                          {ACC}* __restrict__ out)
{
    extern __shared__ int marg[];  // (x, z): kx * kzm, then (y, z): ky * kzm, then z: kzm
    __shared__ {ACC} red_h[4][FIN_THREADS];
    __shared__ long long red_k[4][FIN_THREADS];
    const int c = blockIdx.x, tid = threadIdx.x;
    const int cells = kx * ky * kzm, nxz = kx * kzm, nyz = ky * kzm, nm = nxz + nyz + kzm;
    int* m_xz = marg;
    int* m_yz = marg + nxz;
    int* m_z = marg + nxz + nyz;
    for (int j = tid; j < nm; j += FIN_THREADS) marg[j] = 0;
    __syncthreads();
    const int* t = c_xyz + (long long)c * cells;
    {ACC} s_xyz = 0, s_xz = 0, s_yz = 0, s_z = 0;
    long long k_xyz = 0, k_xz = 0, k_yz = 0, k_z = 0;
    for (int j = tid; j < cells; j += FIN_THREADS) {
        const int v = t[j];
        if (v > 0) {
            s_xyz += ent[v];
            ++k_xyz;
            const int z = j % kzm, xy = j / kzm, y = xy % ky, x = xy / ky;
            atomicAdd(&m_xz[x * kzm + z], v);
            atomicAdd(&m_yz[y * kzm + z], v);
            atomicAdd(&m_z[z], v);
        }
    }
    __syncthreads();
    for (int j = tid; j < nm; j += FIN_THREADS) {
        const int v = marg[j];
        if (v > 0) {
            const {ACC} e = ent[v];
            if (j < nxz) { s_xz += e; ++k_xz; } else if (j < nxz + nyz) { s_yz += e; ++k_yz; } else { s_z += e; ++k_z; }
        }
    }
    red_h[0][tid] = s_xyz; red_h[1][tid] = s_xz; red_h[2][tid] = s_yz; red_h[3][tid] = s_z;
    red_k[0][tid] = k_xyz; red_k[1][tid] = k_xz; red_k[2][tid] = k_yz; red_k[3][tid] = k_z;
    __syncthreads();
    for (int w = FIN_THREADS >> 1; w > 0; w >>= 1) {
        if (tid < w) {
            for (int q = 0; q < 4; ++q) { red_h[q][tid] += red_h[q][tid + w]; red_k[q][tid] += red_k[q][tid + w]; }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const {ACC} h_xyz = red_h[0][0], h_xz = red_h[1][0], h_yz = red_h[2][0], h_z = red_h[3][0];
        const long long kxyz = red_k[0][0], kxz = red_k[1][0], kyz = red_k[2][0], kz = red_k[3][0];
        const {ACC} v = (h_xz - h_xyz + (h_yz - h_z)) - ({ACC})((kxyz - kxz) + (kz - kyz)) * inv2n;
        out[c] = v > 0.0 ? v : 0.0;
        out[B + c] = ({ACC})kz;
        out[2 * B + c] = ({ACC})kxz;
        out[3 * B + c] = ({ACC})kyz;
        out[4 * B + c] = ({ACC})kxyz;
    }
}
"""
# seg_cmi_finish_lut on the stream's zeroed joint table (no memset before the count kernel): each counted cell is read by one thread of the block that owns its column, which puts it back
# to zero, so the table is zero when the launch ends. The statistic is the one of seg_cmi_finish_lut, bit for bit.
_SEG_FINISH_LUT_CLEAR_SRC = (
    _SEG_FINISH_LUT_SRC.replace("void seg_cmi_finish_lut(const int* __restrict__ c_xyz,", "void seg_cmi_finish_lut_clear(int* __restrict__ c_xyz,")
    .replace("    const int* t = c_xyz + (long long)c * cells;", "    int* t = c_xyz + (long long)c * cells;")
    .replace("        if (v > 0) {\n            s_xyz += ent[v];", "        if (v > 0) {\n            t[j] = 0;\n            s_xyz += ent[v];")
)
_FIN_THREADS = 128
#: Shared memory the marginals of one column may take (bytes); wider marginals take the reference chain.
_FIN_SMEM_BUDGET = 40 * 1024

_CTYPES = {"uint8": "unsigned char", "int8": "signed char", "int16": "short", "uint16": "unsigned short", "int32": "int", "uint32": "unsigned int", "int64": "long long", "uint64": "unsigned long long"}

_SEG_KERNEL_CACHE: dict[str, Any] = {}
_SEG_KERNEL_CACHE_LOCK = threading.Lock()  # guards the whole get-or-compile sequence of _SEG_KERNEL_CACHE


def kernel_finish(cp: Any, real: Any = None) -> Any:
    """``seg_cmi_finish`` compiled once per process (the entropies are double precision whatever ``real`` is); registry factory.

    Profiled: see :func:`_block_cmi_fused`."""
    from ._kernel_types import render

    with _SEG_KERNEL_CACHE_LOCK:
        if "finish" not in _SEG_KERNEL_CACHE:
            _SEG_KERNEL_CACHE["finish"] = cp.RawKernel(render(_SEG_FINISH_SRC, acc=np.float64), "seg_cmi_finish")  # Intentional float64: the entropies and the CMI are the statistic
        return _SEG_KERNEL_CACHE["finish"]


def kernel_finish_lut(cp: Any, real: Any = None) -> Any:
    """``seg_cmi_finish_lut`` (the entropy terms read from a ``-p ln p`` table) compiled once per process; registry factory. Profiled: see :func:`_block_cmi_fused`."""
    from ._kernel_types import render

    with _SEG_KERNEL_CACHE_LOCK:
        if "finish_lut" not in _SEG_KERNEL_CACHE:
            _SEG_KERNEL_CACHE["finish_lut"] = cp.RawKernel(render(_SEG_FINISH_LUT_SRC, acc=np.float64), "seg_cmi_finish_lut")  # Intentional float64: the entropies and the CMI are the statistic
        return _SEG_KERNEL_CACHE["finish_lut"]


def _seg_count_kernel(cp: Any) -> Any:
    """The segmented joint-histogram RawKernel, compiled once per process."""
    with _SEG_KERNEL_CACHE_LOCK:
        if "seg" not in _SEG_KERNEL_CACHE:
            _SEG_KERNEL_CACHE["seg"] = cp.RawKernel(_SEG_COUNT_SRC.replace("{XT}", "long long"), "seg_joint_counts")
        return _SEG_KERNEL_CACHE["seg"]


def _seg_count_xyz_kernel(cp: Any, x_dtype: Any, z_dtype: Any, y_dtype: Any) -> Any:
    """The one-atomic segmented joint-histogram RawKernel for these code dtypes, compiled once per process and dtype triple."""
    key = "seg_xyz_%s_%s_%s" % (np.dtype(x_dtype).name, np.dtype(z_dtype).name, np.dtype(y_dtype).name)
    with _SEG_KERNEL_CACHE_LOCK:
        if key not in _SEG_KERNEL_CACHE:
            src = _SEG_XYZ_SRC.replace("{XT}", _CTYPES[np.dtype(x_dtype).name]).replace("{ZT}", _CTYPES[np.dtype(z_dtype).name]).replace("{YT}", _CTYPES[np.dtype(y_dtype).name])
            _SEG_KERNEL_CACHE[key] = cp.RawKernel(src, "seg_joint_counts_xyz")
        return _SEG_KERNEL_CACHE[key]


def _seg_count_xyz_smem_kernel(cp: Any, x_dtype: Any, z_dtype: Any, y_dtype: Any) -> Any:
    """The shared-memory segmented joint-histogram RawKernel for these code dtypes, compiled once per process and dtype triple."""
    key = "seg_xyz_smem_%s_%s_%s" % (np.dtype(x_dtype).name, np.dtype(z_dtype).name, np.dtype(y_dtype).name)
    with _SEG_KERNEL_CACHE_LOCK:
        if key not in _SEG_KERNEL_CACHE:
            src = _SEG_XYZ_SMEM_SRC.replace("{XT}", _CTYPES[np.dtype(x_dtype).name]).replace("{ZT}", _CTYPES[np.dtype(z_dtype).name]).replace("{YT}", _CTYPES[np.dtype(y_dtype).name])
            _SEG_KERNEL_CACHE[key] = cp.RawKernel(src, "seg_joint_counts_xyz_smem")
        return _SEG_KERNEL_CACHE[key]


#: shared memory a block may take without an opt-in (bytes); a tile of 32 column tables must fit it
_SMEM_BUDGET = 40 * 1024
_SMEM_ROW_BLOCKS = 64


def kernel_finish_lut_clear(cp: Any, real: Any = None) -> Any:
    """``seg_cmi_finish_lut_clear`` compiled once per process; registry factory. Profiled: see :func:`_finish_clears_on`."""
    from ._kernel_types import render

    with _SEG_KERNEL_CACHE_LOCK:
        if "finish_lut_clear" not in _SEG_KERNEL_CACHE:
            _SEG_KERNEL_CACHE["finish_lut_clear"] = cp.RawKernel(render(_SEG_FINISH_LUT_CLEAR_SRC, acc=np.float64), "seg_cmi_finish_lut_clear")  # Intentional float64: the entropies and the CMI are the statistic
        return _SEG_KERNEL_CACHE["finish_lut_clear"]


def _finish_clears_on() -> bool:
    """Whether a block whose marginals fit the fused finish counts into the stream's zeroed joint table, cleared by ``seg_cmi_finish_lut_clear`` (default), or into a fresh zeroed table
    (``MLFRAME_CMI_GROUPS_TABLE_WORKSPACE=0``).

    GTX 1050 Ti (71 C, 1721 MHz), two groups of 64 int8 columns x 100000 rows, 10 x 2 x 10 cells, 300 interleaved calls: ``seg_cmi_finish_lut_clear`` 19.42 us on the card against
    19.40 us for ``seg_cmi_finish_lut`` plus a 1.64 us memset; the 2.46 ms call (the count kernel is 1.24 ms of it per block) is unchanged within the noise, with one memset less a block."""
    import os

    return os.environ.get("MLFRAME_CMI_GROUPS_TABLE_WORKSPACE", "1").strip().lower() not in ("0", "false", "off", "no")


def _joint_count_tables(cp: Any, Xb: Any, Zall: Any, gidx_b: Any, dy: Any, n: int, b: int, kx: int, ky: int, kzm: int, workspace: bool = False) -> Any:
    """The ``(b, kx, ky, kzm)`` int32 ``(x, y, z)`` table of one column block in one launch (``Xb`` the block's ``(n, b)`` codes, ``Zall`` the ``(n, G)`` conditioning codes and ``gidx_b`` the
    group of each block column); the marginal tables are its sums (:func:`_marginal_tables`). ``workspace``: the table is the stream's zeroed workspace, which the caller's
    ``seg_cmi_finish_lut_clear`` leaves zero (no memset)."""
    if workspace:
        from ._zeroed_workspace import zeroed_workspace

        c_xyz = zeroed_workspace(cp, "cmi_groups_joint", b * kx * ky * kzm, np.int32)[: b * kx * ky * kzm].reshape(b, kx, ky, kzm)
    else:
        c_xyz = cp.zeros((b, kx, ky, kzm), dtype=cp.int32)
    cells = kx * ky * kzm
    pstride = cells | 1
    if 32 * pstride * 4 <= _SMEM_BUDGET:
        kern = _seg_count_xyz_smem_kernel(cp, Xb.dtype, Zall.dtype, dy.dtype)
        grid = ((b + 31) // 32, max(1, min(_SMEM_ROW_BLOCKS, (n + 255) // 256)))
        kern(grid, (256,), (Xb, Zall, gidx_b, dy, c_xyz, np.int64(n), np.int32(b), np.int32(Zall.shape[1]), np.int32(kx), np.int32(ky), np.int32(kzm), np.int32(pstride)), shared_mem=32 * pstride * 4)  # launch-ok: a tile of 32 columns by 8 warps of rows, the shared tables are sized for this block
    else:
        threads = (n * b + _THREADS - 1) // _THREADS
        kern = _seg_count_xyz_kernel(cp, Xb.dtype, Zall.dtype, dy.dtype)
        kern((threads,), (_THREADS,), (Xb, Zall, gidx_b, dy, c_xyz, np.int64(n), np.int32(b), np.int32(Zall.shape[1]), np.int32(kx), np.int32(ky), np.int32(kzm)))  # launch-ok: elementwise count kernel, one thread per (row, column) cell
    return c_xyz


def _marginal_tables(cp: Any, c_xyz: Any, b: int, kx: int, ky: int, kzm: int) -> "tuple[Any, Any, Any, Any]":
    """``(c_z, c_yz, c_xz, c_xyz)`` in the layouts of ``seg_joint_counts``: the three marginal tables are sums of the ``(b, kx, ky, kzm)`` table over ``y`` / ``x`` / both."""
    c_xz = c_xyz.sum(axis=2, dtype=cp.int32).reshape(b, kx * kzm)
    c_yz = c_xyz.sum(axis=1, dtype=cp.int32).reshape(b, ky * kzm)
    c_z = c_yz.reshape(b, ky, kzm).sum(axis=1, dtype=cp.int32)
    return c_z, c_yz, c_xz, c_xyz.reshape(b, kx * ky * kzm)


def _block_cmi_chain(cp: Any, c_xyz: Any, n: int, b: int, kx: int, ky: int, kzm: int) -> np.ndarray:
    """The reference: ``(5, b)`` host rows ``[cmi, k_z, k_xz, k_yz, k_xyz]`` of a block from its marginal sums, four entropy reductions and the assembly chain."""
    c_z, c_yz, c_xz, c_xyz2 = _marginal_tables(cp, c_xyz, b, kx, ky, kzm)
    h_z, k_z = _seg_entropy(cp, c_z, n)
    h_yz, k_yz = _seg_entropy(cp, c_yz, n)
    h_xz, k_xz = _seg_entropy(cp, c_xz, n)
    h_xyz, k_xyz = _seg_entropy(cp, c_xyz2, n)
    # the assembly of ``_cmi_assemble``: max((h_xz - h_xyz + (h_yz - h_z)) - ((k_xyz - k_xz) + (k_z - k_yz)) / 2n, 0)
    cmi = cp.maximum((h_xz - h_xyz + (h_yz - h_z)) - ((k_xyz - k_xz) + (k_z - k_yz)) * (1.0 / (2.0 * float(max(1, n)))), 0.0)
    # Intentional float64: exact statistic/count accumulator, kept in double
    return np.stack([cp.asnumpy(a.astype(cp.float64)) for a in (cmi, k_z, k_xz, k_yz, k_xyz)])


def _block_cmi_fused(cp: Any, c_xyz: Any, n: int, b: int, kx: int, ky: int, kzm: int, use_log: bool = False, clear: bool = False) -> "np.ndarray | None":
    """``(5, b)`` host rows ``[cmi, k_z, k_xz, k_yz, k_xyz]`` of a block in one launch of ``seg_cmi_finish_lut`` (``use_log``: the kept ``seg_cmi_finish``, a double ``log`` per occupied
    cell) and one read; ``None`` when the marginals of a column do not fit shared memory. ``n`` is the row count, so every count indexes the ``n + 1`` entropy table.

    Profiled (nvprof and interleaved warm timings, GTX 1050 Ti at 1733 MHz, 61 C, (64, 10, 10, 20) / (16, 20, 10, 8) / (200, 5, 2, 30) tables at 100000 rows), with the read:
    ``seg_cmi_finish_lut`` 127 / 111 / 125 us, ``seg_cmi_finish`` 222 / 114 / 203 us, the chain 1.51 / 1.52 / 1.52 ms. The table kernel alone 31 / 10 / 32 us: occupancy 0.37, SM efficiency
    88 percent, IPC 1.66 (0.59 with the log), execution-dependency stalls 34 percent (76 with the log), no local memory."""
    smem = (kx + ky + 1) * kzm * 4
    if smem > _FIN_SMEM_BUDGET:
        return None
    out = cp.empty((5, b), dtype=cp.float64)  # Intentional float64: the CMI statistic and exact cell counts
    inv2n = 1.0 / (2.0 * float(max(1, n)))
    if use_log:
        kernel_finish(cp)((b,), (_FIN_THREADS,), (c_xyz, np.int32(b), np.int32(kx), np.int32(ky), np.int32(kzm), 1.0 / float(max(1, n)), inv2n, out), shared_mem=smem)  # launch-ok: one block per column, the reduction tree is sized for 128 threads
    else:
        from ._cmi_null_strata_gpu import _entropy_table

        fin = kernel_finish_lut_clear(cp) if clear else kernel_finish_lut(cp)  # clear: the table is the stream's workspace and must be zero again
        fin((b,), (_FIN_THREADS,), (c_xyz, np.int32(b), np.int32(kx), np.int32(ky), np.int32(kzm), _entropy_table(cp, int(n)), inv2n, out), shared_mem=smem)  # launch-ok: one block per column, the reduction tree is sized for 128 threads
    return np.asarray(cp.asnumpy(out))


def _host(a: Any) -> np.ndarray:
    """A host ndarray of ``a`` (a device array is copied to the host, anything else is converted)."""
    get = getattr(a, "get", None)
    return np.asarray(get() if callable(get) else a)


@njit(cache=False)
def _ent_and_cells(counts: np.ndarray, inv_n: float) -> tuple[float, int]:
    """Plug-in entropy in nats and the occupied-cell count of one histogram."""
    h = 0.0
    k = 0
    for v in counts:
        if v > 0:
            p = v * inv_n
            h -= p * np.log(p)
            k += 1
    return h, k


@njit(cache=False)
def _grouped_cmi_njit(X: np.ndarray, Z: np.ndarray, y: np.ndarray, kx: int, ky: int, kzm: int) -> np.ndarray:
    """CMI and cell counts of every column: ``X`` and ``Z`` are ``(n, M)`` codes (``Z`` the conditioning code of the column's group), ``y`` ``(n,)``.

    Returns a ``(M, 5)`` float64 array ``[cmi, k_z, k_xz, k_yz, k_xyz]`` with the same Miller-Madow assembly as the device path.  # Intentional float64: exact statistic/count accumulator, kept in double
    """
    n, M = X.shape
    inv_n = 1.0 / max(1, n)
    out = np.zeros((M, 5), dtype=np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    for c in range(M):
        c_z = np.zeros(kzm, dtype=np.int64)
        c_yz = np.zeros(ky * kzm, dtype=np.int64)
        c_xz = np.zeros(kx * kzm, dtype=np.int64)
        c_xyz = np.zeros(kx * ky * kzm, dtype=np.int64)
        for i in range(n):
            x = X[i, c]
            z = Z[i, c]
            yy = y[i]
            c_z[z] += 1
            c_yz[yy * kzm + z] += 1
            c_xz[x * kzm + z] += 1
            c_xyz[(x * ky + yy) * kzm + z] += 1
        h_z, k_z = _ent_and_cells(c_z, inv_n)
        h_yz, k_yz = _ent_and_cells(c_yz, inv_n)
        h_xz, k_xz = _ent_and_cells(c_xz, inv_n)
        h_xyz, k_xyz = _ent_and_cells(c_xyz, inv_n)
        cmi = (h_xz - h_xyz + (h_yz - h_z)) - ((k_xyz - k_xz) + (k_z - k_yz)) / (2.0 * max(1, n))
        out[c, 0] = max(cmi, 0.0)
        out[c, 1] = k_z
        out[c, 2] = k_xz
        out[c, 3] = k_yz
        out[c, 4] = k_xyz
    return out


def _assemble_groups(groups: Sequence[tuple[Any, Any, int]], flat: np.ndarray, return_cards: bool) -> Any:
    """Flat ``(M, 5)`` column results (groups concatenated) to the return value of the batched functions."""
    if not return_cards:
        return np.ascontiguousarray(flat[:, 0], dtype=np.float64)  # Intentional float64: CMI statistic vector
    result = []
    offset = 0
    for x_cols, _z, _kz in groups:
        m = int(x_cols.shape[1]) if getattr(x_cols, "ndim", 1) == 2 else 1
        part = flat[offset : offset + m]
        offset += m
        k_z = int(part[0, 1]) if m else 0
        k_yz = int(part[0, 3]) if m else 0
        result.append((part[:, 0].copy(), k_z, part[:, 2].astype(np.int64), k_yz, part[:, 4].astype(np.int64)))
    return result


def batched_cmi_groups_cpu(groups: "Sequence[tuple[Any, Any, int]]", y: Any, kx: int, ky: int, return_cards: bool = False) -> Any:
    """Host (numba) twin of :func:`batched_cmi_groups_gpu`: the same values, computed one column at a time on the CPU.

    ``groups`` is ``[(x_cols (n, m) codes, z (n,) codes, kz), ...]``. Returns the CMI vector in nats of every column of every group, concatenated in the order of the
    groups; with ``return_cards`` a list with one ``(cmi (m,), k_z, k_xz (m,), k_yz, k_xyz (m,))`` per group.
    """
    if not groups:
        return np.zeros(0, dtype=np.float64)  # Intentional float64: CMI statistic vector
    cols, zs, gidx = [], [], []
    y_host = np.asarray(_host(y)).ravel().astype(np.int64)
    n = int(y_host.size)
    kzm = max(1, max(int(kz) for _x, _z, kz in groups))
    for g, (x_cols, z, _kz) in enumerate(groups):
        x2 = _host(x_cols).astype(np.int64).reshape(n, -1)
        cols.append(x2)
        zs.append(np.repeat(_host(z).astype(np.int64).ravel()[:, None], x2.shape[1], axis=1))
        gidx.extend([g] * x2.shape[1])
    X = np.ascontiguousarray(np.concatenate(cols, axis=1))
    Z = np.ascontiguousarray(np.concatenate(zs, axis=1))
    flat = _grouped_cmi_njit(X, Z, y_host, int(kx), int(ky), kzm)
    return _assemble_groups(groups, flat, return_cards)


_SEG_ENTROPY: Any = None


def _seg_entropy_fused_on() -> bool:
    """Whether :func:`_seg_entropy` runs as one entropy reduction plus one count (default) or as the reference elementwise chain (``MLFRAME_SEG_ENTROPY_FUSED=0``)."""
    import os

    return os.environ.get("MLFRAME_SEG_ENTROPY_FUSED", "1").strip().lower() not in ("0", "false", "off", "no")


def _seg_entropy_kernel(cp: Any) -> Any:
    """The reduction ``-sum p log p`` over the last axis with ``p = c * inv`` and the empty cells contributing 0: the map, the sum and the negation of the reference chain in one launch."""
    global _SEG_ENTROPY
    if _SEG_ENTROPY is None:
        _SEG_ENTROPY = cp.ReductionKernel(
            # Intentional float64: the entropy terms are accumulated in double, as the reference chain does
            "T c, float64 inv",
            "float64 h",  # Intentional float64: the entropy is returned in double, as the reference chain returns it
            "c > 0 ? ((double)c * inv) * log((double)c * inv) : 0.0",
            "a + b",
            "h = -a",
            "0.0",
            "seg_entropy_rows",
        )
    return _SEG_ENTROPY


def _seg_entropy(cp: Any, counts: Any, n: int) -> "tuple[Any, Any]":
    """``(entropy, occupied cells)`` of each row of a ``(B, S)`` count matrix, both device vectors ``(B,)``."""
    if _seg_entropy_fused_on():
        # two launches in place of about ten: the entropy reduction maps, sums and negates; the occupied cells are a count of the non-zero counts
        # count_nonzero(axis=1) answers in int32 where the reference chain's sum answers in int64: widen the (B,) vector so both paths return the same dtype
        return _seg_entropy_kernel(cp)(counts, 1.0 / float(max(1, n)), axis=1), cp.count_nonzero(counts, axis=1).astype(cp.int64)
    c = counts.astype(cp.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    p = c * (1.0 / float(max(1, n)))
    occupied = c > 0
    h = -cp.where(occupied, p * cp.log(cp.where(occupied, p, 1.0)), 0.0).sum(axis=1)
    return h, occupied.sum(axis=1)


def _block_width(n: int, kx: int, ky: int, kzm: int, m_total: int) -> int:
    """Columns per device block: the largest ``(x, y, z)`` histogram (int32) of a block fits ``_BLOCK_HIST_BYTES``."""
    per_col = 4 * max(1, kx * ky * kzm)
    return max(1, min(m_total, _BLOCK_HIST_BYTES // per_col))


def batched_cmi_groups_gpu(groups: "Sequence[tuple[Any, Any, int]]", y: Any, kx: int, ky: int, return_cards: bool = False,
                           block_cols: "int | None" = None, joined: Any = None) -> Any:
    """``CMI(x; y | z)`` in nats (Miller-Madow plug-in, the value of ``batched_cmi_gpu`` per column) of every column of every group, concatenated in the order of the groups.

    ``groups`` is ``[(x_cols (n, m) codes, z (n,) codes, kz), ...]``: the candidate codes of the group, its conditioning code and the level count of ``z``; ``kx`` / ``ky`` are the
    level counts of the candidate codes and of ``y`` for all groups. The codes must be non-negative and below their level counts (the caller checks them: no range guard runs here).
    The columns of all groups are cut into column blocks of ``block_cols`` (default: the widest block whose histograms fit ``_BLOCK_HIST_BYTES``), and each block is one segmented
    launch of ``seg_joint_counts``. Returns a host double vector; with ``return_cards`` a list with one ``(cmi (m,), k_z, k_xz (m,), k_yz, k_xyz (m,))`` per group (the occupied-cell
    counts of the analytic null, the form of ``batched_cmi_gpu(..., return_cards=True)``) from the same reads. ``joined`` (optional) is the ``(n, m_total)`` device matrix of the columns of
    every group already side by side in group order (one gather by the caller): the groups' ``x_cols`` are then read only for their widths, and no per-group conversion or join runs.
    """
    import cupy as cp

    from ._fe_batched_mi import _device_code_matrix, _device_label_codes

    if not groups:
        return np.zeros(0, dtype=np.float64)  # Intentional float64: CMI statistic vector
    first = _device_code_matrix(cp, groups[0][0] if joined is None else joined)
    n = int(first.shape[0])
    dy = _device_label_codes(cp, y, n)
    kzs = [max(1, int(kz)) for _x, _z, kz in groups]
    kzm = max(kzs)
    dz_all = cp.empty((n, len(groups)), dtype=cp.int32)  # (n, G) conditioning codes, one column per group (levels are small): one cast-and-copy launch per group, no stack and cast
    for g, (_x, z, _kz) in enumerate(groups):
        dz_all[:, g] = _device_z(cp, z, n)
    xs, gidx = [], []
    for g, (x_cols, _z, _kz) in enumerate(groups):
        if joined is not None:
            gidx.extend([g] * int(x_cols.shape[1]))
            continue
        X = first if g == 0 else _device_code_matrix(cp, x_cols)
        xs.append(X)
        gidx.extend([g] * int(X.shape[1]))
    if joined is not None:
        xs = [first]
    code_dtype = np.result_type(*[x.dtype for x in xs])
    code_dtype = code_dtype if code_dtype.name in _CTYPES else np.dtype(np.int64)  # the narrowest common integer dtype of the groups' codes: the launch reads them as they are
    if len(xs) == 1:
        Xall = cp.ascontiguousarray(xs[0].astype(code_dtype, copy=False))  # one group or a joined matrix: no copy through a join of one piece
    else:
        Xall = cp.ascontiguousarray(cp.concatenate([x.astype(code_dtype, copy=False) for x in xs], axis=1))
    m_total = int(Xall.shape[1])
    gidx_dev = cp.asarray(np.asarray(gidx, dtype=np.int32))
    B = int(block_cols) if block_cols is not None else _block_width(n, int(kx), int(ky), kzm, m_total)
    cmi_all = np.zeros(m_total, dtype=np.float64)  # Intentional float64: CMI statistic vector
    kz_all = np.zeros(m_total, dtype=np.float64)  # Intentional float64: counts are exact in double
    kxz_all = np.zeros(m_total, dtype=np.float64)
    kyz_all = np.zeros(m_total, dtype=np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    kxyz_all = np.zeros(m_total, dtype=np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    for c0 in range(0, m_total, B):
        c1 = min(m_total, c0 + B)
        b = c1 - c0
        Xb = cp.ascontiguousarray(Xall[:, c0:c1]).ravel()
        clear = _finish_clears_on() and (int(kx) + int(ky) + 1) * kzm * 4 <= _FIN_SMEM_BUDGET  # the fused finish will run: it clears the workspace table it reads
        c_xyz = _joint_count_tables(cp, Xb, dz_all, gidx_dev[c0:c1], dy, n, b, int(kx), int(ky), kzm, workspace=clear)
        rows = _block_cmi_fused(cp, c_xyz, n, b, int(kx), int(ky), kzm, clear=clear)
        if rows is None:
            rows = _block_cmi_chain(cp, c_xyz, n, b, int(kx), int(ky), kzm)
        cmi_all[c0:c1], kz_all[c0:c1], kxz_all[c0:c1], kyz_all[c0:c1], kxyz_all[c0:c1] = rows
    flat = np.stack([cmi_all, kz_all, kxz_all, kyz_all, kxyz_all], axis=1)
    return _assemble_groups(groups, flat, return_cards)


def _device_z(cp: Any, z: Any, n: int) -> Any:
    """The ``(n,)`` int64 device conditioning code of one group."""
    if isinstance(z, cp.ndarray):
        return z.astype(cp.int64, copy=False).ravel()
    return cp.asarray(np.asarray(z).ravel().astype(np.int64))


_SWEEP_N_ROWS = (2_000, 20_000, 100_000)
_SWEEP_N_COLS = (8, 64)
_SWEEP_GROUPS = 3
_SALT = 1  # bump on any numerics or grid change to invalidate the stale per-host cache


def _make_sweep_inputs(cell: dict) -> tuple:
    """Random codes for one (n_rows, n_cols) grid cell: ``_SWEEP_GROUPS`` groups of ``n_cols`` candidates each, with 4 x 3 levels and 2 to 5 conditioning levels."""
    rng = np.random.default_rng(0)
    n = int(cell["n_rows"])
    m = int(cell["n_cols"])
    y = rng.integers(0, 3, n)
    groups = [(rng.integers(0, 4, (n, m)), rng.integers(0, kz, n), kz) for kz in (2, 3, 5)[:_SWEEP_GROUPS]]
    return groups, y, 4, 3


def _run_batched_cmi_groups_sweep() -> list:
    """Full (n_rows x n_cols) grid sweep of the numba twin against the device segmented path, one region per cell with the fastest equivalent backend."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    variants = {"cpu": batched_cmi_groups_cpu, "cupy": batched_cmi_groups_gpu}
    return sweep_backend_grid(
        variants,
        {"n_rows": list(_SWEEP_N_ROWS), "n_cols": list(_SWEEP_N_COLS)},
        _make_sweep_inputs,
        reference="cpu",
        repeats=3,
        equiv_rtol=1e-9,
        equiv_atol=1e-12,
    )


# Register with the kernel-tuning registry so retune_all / mlframe-tune-kernels discover and batch-tune batched_cmi_groups. GPU-capable (cupy backend).
# The registry's code version hashes ``variant_fns + extra_fns + salt``: the device path and the numba kernel join it through ``extra_fns``, so an edit to either re-tunes the cache.
kernel_tuner(
    kernel_name="batched_cmi_groups",
    variant_fns=(batched_cmi_groups_cpu,),  # CPU body
    extra_fns=(batched_cmi_groups_gpu, _grouped_cmi_njit, _seg_count_kernel),  # device path, covered by the code version
    tuner=_run_batched_cmi_groups_sweep,
    axes={"n_rows": list(_SWEEP_N_ROWS), "n_cols": list(_SWEEP_N_COLS)},
    fallback={"backend_choice": "cpu"},
    gpu_capable=True,
    salt=_SALT,
    cli_label="batched_cmi_groups",
)
