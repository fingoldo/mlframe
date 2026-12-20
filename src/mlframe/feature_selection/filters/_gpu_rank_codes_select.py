"""Rank-bin codes of a device float32 matrix from radix-selected order statistics, with no sort.

The rank code of ``_quantile_bin_njit`` (``n // n_bins`` sorted positions a bin, the first ``n % n_bins`` bins one more, a run of equal values in the bin of its first sorted position) is the bin
of the number of values below the row's value. That count reaches the first position ``s_b`` of bin ``b`` exactly when the value exceeds the ``s_b``-th smallest value (position ``s_b - 1``), so
the code is the number of bins ``b >= 1`` whose cut, the value at sorted position ``s_b - 1``, the row's value exceeds. Those ``n_bins - 1`` order statistics come from the radix select of
``_quantile_select_gpu`` as order-preserving 32-bit keys (``-0.0`` read as ``0.0``, so ``x > cut`` on the keys is ``x > cut`` on the values), and one launch compares every element's key with
its column's cuts. The per-column argsort of :func:`rank_bin_codes_batch_gpu_resident_reference` is gone: 100000 x 204 float32, 27.8 against 217.2 ms, the same codes on tie-free, tied,
boundary-tied, signed-zero and infinite columns.

Float32 without NaN only (the select keys a float32 value, and the order statistics of a column with NaN would need its NaN count); other input takes the sort path.
"""

from __future__ import annotations

import threading
from typing import Any, Optional

import numpy as np

_SRC = r"""
__device__ __forceinline__ unsigned int fkey(const float v) {
    const unsigned int u = __float_as_uint(v + 0.0f);  // + 0.0 reads -0.0 as 0.0, as the select does
    return u ^ ((u >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}
#define RANK_CODES_BODY                                                                                         \
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;                                       \
    if (t >= n * (long long)w) return;                                                                          \
    const long long i = t / w;                                                                                  \
    const int jj = (int)(t - i * w);                                                                            \
    const long long at_x = i * ktot + c0 + jj;                                                                  \
    const unsigned int kx = fkey(X[at_x]);                                                                      \
    const unsigned int* kj = K + (long long)jj * R;                                                             \
    int c = 0;                                                                                                  \
    for (int b = 0; b < nc; ++b) c += (kx > kj[at[b]]);                                                         \
    out[at_x] = c;
extern "C" __global__ void rank_codes_from_cut_keys_i32(const float* __restrict__ X, const unsigned int* __restrict__ K, const int* __restrict__ at, const long long n, const int w,
                                                        const long long ktot, const long long c0, const int R, const int nc, int* __restrict__ out) {
    RANK_CODES_BODY
}
extern "C" __global__ void rank_codes_from_cut_keys_u8(const float* __restrict__ X, const unsigned int* __restrict__ K, const int* __restrict__ at, const long long n, const int w,
                                                       const long long ktot, const long long c0, const int R, const int nc, unsigned char* __restrict__ out) {
    RANK_CODES_BODY
}
// The (w, n) transpose of the columns c0 .. c0 + w of the row-major (n, ld) X through a 32 x 33 shared tile (both sides coalesced), raising *nan when a value is NaN.
// coalescing-ok: the row index comes from threadIdx.y and the column from threadIdx.x, so a warp reads 32 adjacent columns of one row (one 128-byte run) and writes 32 adjacent rows of Xt
extern "C" __global__ void transpose_cols_nan_f32(const float* __restrict__ X, float* __restrict__ Xt, const long long n, const long long ld, const long long c0, const int w,
                                                  int* __restrict__ nan) {
    __shared__ float tile[32][33];
    const int tiles_w = (w + 31) / 32;
    const int bx = (int)(blockIdx.x % tiles_w);
    const long long by = blockIdx.x / tiles_w;
    int seen = 0;
    for (int j = 0; j < 32; j += 8) {
        const long long i = by * 32 + threadIdx.y + j;
        const int c = bx * 32 + threadIdx.x;
        if (i < n && c < w) {
            const float v = X[i * ld + c0 + c];
            seen |= (v != v);
            tile[threadIdx.y + j][threadIdx.x] = v;
        }
    }
    if (__syncthreads_or(seen) && threadIdx.x == 0 && threadIdx.y == 0) *nan = 1;
    for (int j = 0; j < 32; j += 8) {
        const int c = bx * 32 + threadIdx.y + j;
        const long long i = by * 32 + threadIdx.x;
        if (c < w && i < n) Xt[(long long)c * n + i] = tile[threadIdx.x][threadIdx.y + j];
    }
}
// Codes from the transposed block Xt (w, n) and the compacted cuts Kc (w, nc), ascending a column: the block's 32 columns of cuts are staged in shared memory, a warp reads 32 rows of one
// column (coalesced) and counts the cuts below each key by a power-of-two descent over them (log2 nc shared loads, not nc), the codes cross a 32 x 33 tile, and a warp writes 32 adjacent
// columns of one row of out (n, ktot) (coalesced). Dynamic shared memory: 32 * nc * 4 bytes.
#define RANK_CODES_TILED_BODY                                                                                   \
    __shared__ int tile[32][33];                                                                                \
    extern __shared__ unsigned int cuts[];                                                                      \
    const int tiles_w = (w + 31) / 32;                                                                          \
    const int bx = (int)(blockIdx.x % tiles_w);                                                                 \
    const long long by = blockIdx.x / tiles_w;                                                                  \
    const int cbase = bx * 32;                                                                                  \
    const int cw = min(32, w - cbase);                                                                          \
    for (int q = threadIdx.y * 32 + threadIdx.x; q < cw * nc; q += 256) cuts[q] = Kc[(long long)cbase * nc + q]; \
    __syncthreads();                                                                                            \
    int top = 1;                                                                                                \
    while (top * 2 <= nc) top *= 2;                                                                             \
    for (int j = 0; j < 32; j += 8) {                                                                           \
        const int cc = threadIdx.y + j;                                                                         \
        const long long i = by * 32 + threadIdx.x;                                                              \
        if (cc < cw && i < n) {                                                                                 \
            const unsigned int kx = fkey(Xt[(long long)(cbase + cc) * n + i]);                                  \
            const unsigned int* kj = cuts + cc * nc;                                                            \
            int pos = 0;                                                                                        \
            for (int step = top; step > 0; step >>= 1) {                                                        \
                const int q = pos + step;                                                                       \
                if (q <= nc && kj[q - 1] < kx) pos = q;                                                         \
            }                                                                                                   \
            tile[cc][threadIdx.x] = pos;                                                                        \
        }                                                                                                       \
    }                                                                                                           \
    __syncthreads();                                                                                            \
    for (int j = 0; j < 32; j += 8) {                                                                           \
        const long long i = by * 32 + threadIdx.y + j;                                                          \
        if (i < n && (int)threadIdx.x < cw) out[i * ktot + c0 + cbase + threadIdx.x] = tile[threadIdx.x][threadIdx.y + j]; \
    }
extern "C" __global__ void rank_codes_tiled_i32(const float* __restrict__ Xt, const unsigned int* __restrict__ Kc, const long long n, const int w, const long long ktot, const long long c0,
                                                const int nc, int* __restrict__ out) {
    RANK_CODES_TILED_BODY
}
extern "C" __global__ void rank_codes_tiled_u8(const float* __restrict__ Xt, const unsigned int* __restrict__ Kc, const long long n, const int w, const long long ktot, const long long c0,
                                               const int nc, unsigned char* __restrict__ out) {
    RANK_CODES_TILED_BODY
}
"""

_MODULES: dict = {}
_LOCK = threading.Lock()


def _module(cp: Any) -> Any:
    """The compiled module of :data:`_SRC`, built once per process."""
    with _LOCK:
        mod = _MODULES.get("m")
        if mod is None:
            mod = _MODULES["m"] = cp.RawModule(code=_SRC)
    return mod


def rank_codes_kernel(cp: Any, out_dtype: Any) -> Any:
    """The first codes kernel (one thread an element of the row-major ``X``, ``out_dtype`` uint8 or int32 codes): its cut-key loads gather across a warp (13.66% load efficiency), so
    :func:`rank_codes_tiled_kernel` replaced it (4.6 against 2.6 ms at 100000 x 204 and 10 bins, 51.7 against 9.8 ms at 255); kept as the reference."""
    return _module(cp).get_function("rank_codes_from_cut_keys_u8" if np.dtype(out_dtype) == np.uint8 else "rank_codes_from_cut_keys_i32")


def rank_codes_tiled_kernel(cp: Any, out_dtype: Any) -> Any:
    """The codes kernel over the transposed column block and its compacted cuts (``out_dtype`` uint8 or int32 codes), launched as 32 x 8 threads a 32 x 32 tile with ``32 * nc * 4``
    bytes of dynamic shared memory."""
    return _module(cp).get_function("rank_codes_tiled_u8" if np.dtype(out_dtype) == np.uint8 else "rank_codes_tiled_i32")


def rank_codes_by_select(cp: Any, X: Any, n_bins: int, out_dtype: Any = np.int32) -> Optional[Any]:
    """The ``(n, k)`` rank codes (``out_dtype`` int32, or uint8 for at most 255 bins) of the device float32 ``(n, k)`` matrix ``X``, equal to
    :func:`rank_bin_codes_batch_gpu_resident`'s; ``None`` when this path does not apply (another dtype, a NaN, fewer than two bins, too many cuts for one select launch, the select switched off)."""
    from ._gpu_resident_rank_bin import _bin_boundaries
    from .discretization import order_stat_keys_device, select_applies

    byte_codes = np.dtype(out_dtype) == np.uint8
    nb = int(n_bins)
    if X.ndim != 2 or X.dtype != cp.float32 or nb < 2 or (byte_codes and nb > 255) or X.size == 0:
        return None
    n, k = int(X.shape[0]), int(X.shape[1])
    starts = _bin_boundaries(n, nb)[:-1]  # first sorted position of bins 1 .. nb - 1
    ranks = np.unique(starts - 1)
    if not select_applies(n, int(ranks.shape[0]), 0):
        return None
    X = cp.ascontiguousarray(X)
    at = np.searchsorted(ranks, starts - 1).astype(np.int32)
    nc = int(at.shape[0])
    compact = int(ranks.shape[0]) == nc  # every bin has its own cut (n >= n_bins): the select's keys are the cuts as they are
    at_d = None if compact else cp.asarray(at)
    out = cp.empty((n, k), dtype=cp.uint8 if byte_codes else cp.int32)
    mod = _module(cp)
    transpose, kern = mod.get_function("transpose_cols_nan_f32"), rank_codes_tiled_kernel(cp, out.dtype)
    nan = cp.zeros(1, dtype=cp.int32)  # raised by the transposes; read once at the end (the NaN scan of the whole matrix and its sync are gone)
    from ._device_blocks import first_block, run_column_blocks
    from ._gpu_resident_select_kernels import tiled_transpose_blocks

    def codes_of(lo: int, hi: int) -> None:
        """The codes of the columns ``lo:hi``: their tiled transpose, their cut keys from one select launch over the transposed rows, then the codes launch into ``out``."""
        w = hi - lo
        xt = cp.empty((w, n), dtype=cp.float32)
        grid = (tiled_transpose_blocks(n, w),)
        transpose(grid, (32, 8), (X, xt, np.int64(n), np.int64(k), np.int64(lo), np.int32(w), nan))  # launch-ok: a 32x8 block over a 32x32 shared-memory transpose tile
        keys = order_stat_keys_device(cp, xt, ranks)
        if keys is None:
            raise RuntimeError("rank codes by select: the select declined a block")
        cut_keys = keys if compact else cp.ascontiguousarray(keys[:, at_d])  # (w, nc): the key of every cut, a cut shared by two bins (fewer rows than bins) repeated
        kern(grid, (32, 8), (xt, cut_keys, np.int64(n), np.int32(w), np.int64(k), np.int64(lo), np.int32(nc), out), shared_mem=32 * nc * 4)  # launch-ok: a 32x8 block over a 32x32 tile

    run_column_blocks(cp, k, first_block(cp, n, k, 8, 4), codes_of)
    if int(nan.get()[0]):
        return None  # the order statistics of a column with NaN are not the sort's: the caller sorts
    return out


__all__ = ["rank_codes_by_select", "rank_codes_kernel", "rank_codes_tiled_kernel"]
