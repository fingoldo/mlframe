"""Born-on-device equi-frequency quantile binning for the FE candidate pool.

Carved out of ``_fe_batched_mi`` for file size; ``_fe_batched_mi`` re-exports the public names.
"""

from __future__ import annotations

import threading

import logging
from typing import Any

import numpy as np

from pyutilz.performance.gpu_hw_launch import block_size_for

from mlframe.utils.log_throttle import log_throttle

from ._device_sort_safe import device_percentile

logger = logging.getLogger(__name__)


_QBIN_CODERS: dict = {}
_QBIN_CODERS_LOCK = threading.RLock()  # serialises the get-or-build of the cache above (one build per key even with concurrent fits)
_QBIN_TABLE_BYTES = 24 * 1024  # shared bytes of the staged edge-key table per block
_QBIN_BLOCKS_PER_SM = 8  # grid-stride blocks per SM (interleaved sweep at 100000 x 100: 2 -> 2.3 ms, 4 -> 1.3, 8 -> 1.16, 16 -> 1.19)

# One coder source for both column types. {REAL} is the column type, {KEY} the signed integer type of its order-preserving key, {AS_INT} the bit reinterpretation and {SIGN} the mask that
# flips the magnitude bits of a negative: for double the key is 64-bit, for float it is 32-bit, so a float32 column is read at half the width and compared on the same integer pipeline.
_QBIN_CODER_TEMPLATE = r"""
__device__ __forceinline__ {KEY} mono_key({REAL} v) {
    v = v + 0.0;                                 // normalize -0.0 -> +0.0
    {KEY} b = {AS_INT}(v);
    return b >= 0 ? b : (b ^ {SIGN});            // signed-compare monotonic map
}
extern "C" __global__ void qbin_code(const {REAL}* __restrict__ x, const {KEY}* __restrict__ edge_keys,
                                     const long long n, const long long K, const int ne1, const int slab,
                                     {OUT}* __restrict__ codes) {
    // edge_keys is (ne1, K): non-interior slots hold the key maximum (never counted), the binary-column top edge is the extra last row, and rows 1.. are sorted ascending per column,
    // so the number of keys <= x is a binary search. blockIdx.y owns a slab of `slab` columns whose (ne1 - 1, w) key table is staged in shared memory once per block; the blocks of
    // blockIdx.x stride over the rows of the slab. The count of keys <= x does not depend on their order, so the codes are those of the former linear scan.
    extern __shared__ {KEY} tab[];
    const int m = ne1 - 1;
    const long long c0 = (long long)blockIdx.y * slab;
    const int w = (int)min((long long)slab, K - c0);
    for (int s = threadIdx.x; s < m * w; s += blockDim.x) tab[s] = edge_keys[(long long)(1 + s / w) * K + c0 + s % w];
    __syncthreads();
    const long long total = n * w;
    const bool small = total <= 0x7FFFFFFFLL;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += (long long)gridDim.x * blockDim.x) {
        long long row;
        int col;
        if (small) { row = (long long)((unsigned int)e / (unsigned int)w); col = (int)((unsigned int)e - (unsigned int)row * (unsigned int)w); }
        else { row = e / w; col = (int)(e - row * w); }
        const {KEY} vk = mono_key(x[row * K + c0 + col]);
        int lo = 0, hi = m;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (vk >= tab[mid * w + col]) lo = mid + 1; else hi = mid;
        }
        codes[row * K + c0 + col] = ({OUT})lo;
    }
}
"""
_QBIN_VARIANTS = {
    "double": {"KEY": "long long", "AS_INT": "__double_as_longlong", "SIGN": "0x7FFFFFFFFFFFFFFFLL"},
    "float": {"KEY": "int", "AS_INT": "__float_as_int", "SIGN": "0x7FFFFFFF"},
}


def _get_qbin_coder_kernel(real: str = "double", out: str = "long long"):
    """Fused one-pass coder for batched_quantile_bin_gpu: per element, count the distinct interior edge
    values <= x (plus the 2-distinct special case) in a single (n, K) read/write, instead of the
    ~3*(nbins+1) full-matrix elementwise passes the broadcast loop costs (nsys on the cupy polynom
    search: that loop was ~76%% of kernel GPU time - add 41.3%% + greater 15.8%% + bool-copy 14.1%%).
    Bit-identical: same interior/first-occurrence/ndistinct==2 terms, just fused.

    FP64-compare avoidance (ncu, cc 8.9: the double-compare loop pinned the FP64 pipeline at 84.4%% while memory sat at 24.5%% - consumer Ada runs FP64 at 1:64). Finite IEEE values order
    identically (signed compare) to key = b >= 0 ? b : b ^ 0x7FFF..F (flip magnitude bits of negatives), so convert x ONCE per element and the edges once per call, then all ne
    comparisons run on the integer pipeline. Signed zeros normalized via +0.0; non-finite values only occur in columns the caller discards wholesale. ``real`` is ``"double"`` or
    ``"float"``: a float32 column is coded without widening it (see ``batched_quantile_bin_gpu``)."""
    with _QBIN_CODERS_LOCK:
        kern = _QBIN_CODERS.get((real, out))
        if kern is None:
            import cupy as cp

            src = _QBIN_CODER_TEMPLATE.replace("{REAL}", real).replace("{OUT}", out)
            for key, value in _QBIN_VARIANTS[real].items():
                src = src.replace("{" + key + "}", value)
            kern = _QBIN_CODERS[(real, out)] = cp.RawKernel(src, "qbin_code")
        return kern


def kernel(cp: Any, real: Any) -> Any:
    """``qbin_code`` for a column of dtype ``real`` writing byte codes; the register-pressure registry compiles it through this."""
    return _get_qbin_coder_kernel("float" if np.dtype(real) == np.float32 else "double", "unsigned char")


def _edge_keys(cp: Any, edges_all: Any, interior: Any, ndistinct: Any, real: str) -> Any:
    """The ``(nbins + 2, K)`` integer key table of the edges for the coder of type ``real``: non-interior slots hold the key maximum, the last row the binary-column top edge."""
    sign: Any
    imax: Any
    kdt: Any
    if real == "float":
        e64 = cp.ascontiguousarray(edges_all.astype(cp.float64, copy=False))  # Intentional float64: statistic / reference vector in double precision (compared exactly with its host twin)
        e32 = e64.astype(cp.float32)
        e32 = cp.where(e32.astype(cp.float64) < e64, cp.nextafter(e32, cp.float32(np.inf)), e32)  # x >= edge <=> x >= the smallest float32 not below the edge  # Intentional float64: statistic / reference vector in double precision (compared exactly with its host twin)
        eb = (e32 + cp.float32(0.0)).view(cp.int32)
        sign, imax, kdt = np.int32(0x7FFFFFFF), np.int32(np.iinfo(np.int32).max), np.int32
    else:
        eb = (cp.ascontiguousarray(edges_all) + 0.0).view(cp.int64)  # normalize -0.0, reinterpret bits
        sign, imax, kdt = np.int64(0x7FFFFFFFFFFFFFFF), np.int64(np.iinfo(np.int64).max), np.int64
    keys = cp.where(eb >= 0, eb, eb ^ sign)
    keys = cp.where(interior, keys, imax)  # fold the interior mask into the key table (false -> never counted)
    top = cp.where(eb[-1] >= 0, eb[-1], eb[-1] ^ sign)
    extra = cp.where(ndistinct == 2, top, imax)  # fold the ndistinct==2 extra count into one appended row
    table = cp.concatenate([keys, extra[None, :]], axis=0).astype(kdt, copy=False)
    table[1:] = cp.sort(table[1:], axis=0)  # row 0 is never read; the rest ascending per column for the coder's binary search
    return cp.ascontiguousarray(table)


def _edges_of_block(cp: Any, Xd: Any, nbins: int, single: bool, radix: bool) -> Any:
    """The ``(nbins + 1, K)`` quantile edge matrix (column min, interior edges, column max) of a contiguous ``(n, K)`` block.

    ``radix``: the sort-free radix-select route (default ON): ``cp.percentile(axis=0)`` is ONE FULL MERGE SORT of the whole (n, K) matrix - nsys on the wellbore-100k strict fit showed
    that cub DeviceMergeSort at 74% of ALL GPU time (143.5s, 180 launches, ~2.4s each at 61M elements). ``_radix_select_interior_edges`` produces bit-identical interior edges via rank-select
    without sorting, and the column min / max ride along as 2 extra exact order statistics of the same pass. ``cp.percentile`` stays the exact route when radix is inapplicable (R /
    shared-mem caps) or off (``MLFRAME_FE_GPU_RADIX_EDGES=0``, or the tuner's verdict for the shape)."""
    edges_all = None
    if radix:
        try:
            from ._gpu_resident_select import _radix_select_interior_edges

            edges_all = _radix_select_interior_edges(Xd, int(nbins), with_extremes=True)
        except Exception as e:
            log_throttle(logger, "qbin.radix_edges", logging.WARNING, "_radix_select_interior_edges failed, falling back to the percentile edges: %s", e)
    if edges_all is None:
        qs = cp.linspace(0.0, 100.0, nbins + 1)
        # float32 input interpolates in double like the radix route
        edges_all = device_percentile(Xd.astype(cp.float64) if single else Xd, qs, axis=0)  # Intentional float64: edge interpolation precision
    return edges_all


def _codes_of_block(cp: Any, Xd: Any, edges_all: Any, single: bool, byte_codes: bool = False) -> Any:
    """``(n, K)`` int64 codes of a contiguous block against its ``edges_all``.

    The searchsorted-on-deduped-interior-edges semantics reduce to counting, per row value x, the DISTINCT interior edge values <= x: with the ascending (nbins+1, K) edge matrix, a
    first-occurrence mask kills duplicate edges, and excluding each column's min/max edge leaves the interior. The <=2-distinct-edges branches fold in exactly: 1 distinct -> no
    interior, all-zero codes; 2 distinct -> the legacy special case codes = (x >= max_edge), reproduced via the ndistinct==2 term. One fused coder launch for any K.
    """
    n, K = int(Xd.shape[0]), int(Xd.shape[1])
    e_first = edges_all[0, :]  # (K,) column min edge (q=0)
    e_last = edges_all[-1, :]  # (K,) column max edge (q=100)
    first_occ = cp.ones(edges_all.shape, dtype=cp.bool_)
    first_occ[1:, :] = edges_all[1:, :] != edges_all[:-1, :]
    interior = first_occ & (edges_all > e_first[None, :]) & (edges_all < e_last[None, :])
    ndistinct = first_occ.sum(axis=0).astype(cp.int64)  # (K,)
    try:
        real = "float" if single else "double"
        kern = _get_qbin_coder_kernel(real, "unsigned char" if byte_codes else "long long")
        codes = cp.empty((n, K), dtype=cp.uint8 if byte_codes else cp.int64)
        keys = _edge_keys(cp, edges_all, interior, ndistinct, real)
        m = int(keys.shape[0]) - 1
        slab = int(min(K, max(32, (_QBIN_TABLE_BYTES // (m * keys.dtype.itemsize)) // 32 * 32)))  # columns per block row: the staged table stays within _QBIN_TABLE_BYTES
        threads = block_size_for(kern, dyn_smem=m * slab * keys.dtype.itemsize, work_items=n * slab)
        sms = int(cp.cuda.Device().attributes["MultiProcessorCount"])
        grid_x = int(max(1, min((n * slab + threads - 1) // threads, sms * _QBIN_BLOCKS_PER_SM)))
        kern((grid_x, (K + slab - 1) // slab), (threads,), (Xd, keys, np.int64(n), np.int64(K), np.int32(keys.shape[0]), np.int32(slab), codes), shared_mem=m * slab * keys.dtype.itemsize)
        return codes
    except Exception as exc:
        log_throttle(logger, "qbin.fused_coder", logging.WARNING, "qbin fused coder failed (%s: %s); the slower broadcast-loop coder runs for this block of %d x %d", type(exc).__name__, exc, n, K)
    codes = cp.zeros((n, K), dtype=cp.int64)
    for j in range(1, int(edges_all.shape[0])):  # j=0 is never interior (== column min)
        codes += (interior[j, :][None, :] & (Xd >= edges_all[j, :][None, :])).astype(cp.int64)
    codes += ((ndistinct == 2)[None, :] & (Xd >= e_last[None, :])).astype(cp.int64)
    return codes.astype(cp.uint8) if byte_codes else codes


def _column_block_width(cp: Any, n: int, K: int, itemsize: int) -> int:
    """The widest block of columns whose working set fits the VRAM cushion, found by halving from ``K``.

    One column costs the contiguous input copy, the column-major copy the edge select reads, the int64 codes and the int64 stand-in for the coder's keys: ``n * (2 * itemsize + 8)``.
    """
    from ._fe_gpu_vram import fe_gpu_has_vram_cushion

    width = int(K)
    while width > 1 and not fe_gpu_has_vram_cushion(width * n * (2 * itemsize + 8), sizing=True):
        width //= 2
    return max(1, width)


def batched_quantile_bin_gpu(x_cols: Any, nbins: int, byte_codes: bool = False) -> Any:
    """Born-on-device equi-frequency binning of an (n,K) float matrix -> (n,K) int codes, RESIDENT on GPU.

    Device twin of ``_mi_greedy_cmi_fe._quantile_bin`` applied per column (host twin: ``_mi_greedy_cmi_fe.quantile_bin_columns``, the parallel ``quantile_bin_block`` kernel of ``_numba_utils``). The edges of all K columns come from ONE batched radix select (or one
    ``cp.percentile``), and ONE fused coder launch counts the distinct interior edges below each value. Returns a cupy int64 (n,K) array (kept on device to feed ``batched_cmi_gpu``
    without a code H2D). Selection-equivalent to the host binning: same equi-frequency partition (value-edge, rank-based). Assumes all-finite input (the production nan-scrubbed
    case); the caller falls back to the host path otherwise.

    ``byte_codes``: return the codes as ``uint8`` (applies when ``nbins <= 255``; a code never exceeds ``nbins - 1``). The coder then writes one byte per value instead of eight, and the batched
    CMI / MI histogram kernels read a byte matrix with an eighth of the traffic (``batched_cmi_gpu`` keeps a uint8 matrix as bytes). Callers whose consumer does arithmetic on the codes keep the default.

    The working type is the INPUT dtype: a float32 column stays float32 (no (n, K) double precision copy, half the bytes read by the edge select and the coder, and the coder compares 32-bit
    keys against the edges rounded UP to float32: x >= edge <=> x >= ceil32(edge) for a float32 x, so the codes equal the double precision route's), every other input is binned in double precision.
    Narrowing a double precision column to the criterion dtype would change its codes for no gain, so the criterion dtype is not consulted here.

    When the whole matrix's working set does not fit the VRAM cushion the columns go through in column blocks (``block_cols`` wide, each binned independently and written into the
    one codes matrix): a column's codes depend on that column alone, so the blocks give the single-pass result."""
    import cupy as cp

    from ._device_upload_f64 import upload_as_float64  # Intentional float64: the quantile-bin kernel reads a float64 column

    single = (x_cols.dtype == cp.float32) if isinstance(x_cols, cp.ndarray) else (getattr(x_cols, "dtype", None) == np.float32)
    if isinstance(x_cols, cp.ndarray):
        Xd = x_cols
    elif single:
        Xd = cp.asarray(np.ascontiguousarray(x_cols))
    else:
        Xd = upload_as_float64(cp, x_cols)  # Intentional float64: float64 operand
    if Xd.ndim == 1:
        Xd = Xd[:, None]
    if not single:
        Xd = Xd.astype(cp.float64, copy=False)  # Intentional float64: GPU MI operand upload; the coder's float64 route
    n, K = int(Xd.shape[0]), int(Xd.shape[1])
    from ._gpu_resident_select import fe_gpu_radix_edges_enabled

    radix = bool(fe_gpu_radix_edges_enabled())
    byte_codes = bool(byte_codes) and int(nbins) <= 255
    block_cols = _column_block_width(cp, n, K, int(Xd.dtype.itemsize))
    if block_cols >= K:
        Xc = cp.ascontiguousarray(Xd)
        return _codes_of_block(cp, Xc, _edges_of_block(cp, Xc, nbins, single, radix), single, byte_codes)
    codes = cp.empty((n, K), dtype=cp.uint8 if byte_codes else cp.int64)
    for c0 in range(0, K, block_cols):
        Xc = cp.ascontiguousarray(Xd[:, c0 : c0 + block_cols])
        codes[:, c0 : c0 + Xc.shape[1]] = _codes_of_block(cp, Xc, _edges_of_block(cp, Xc, nbins, single, radix), single, byte_codes)
    return codes
