"""BENCH-ATTEMPT-REJECTED for the SORT-based variant (``method="sort"``, kept; also the double-precision path) (2026-11-01, GTX 1050 Ti, codes bit-equal to the host kernel): 100000 rows x 1944 columns device 1963 ms (float32) / 2491 ms (double) against
host 2405 / 2572 ms; 256 columns 285 against 260 ms. Phases for 256 columns: host-to-device 27 ms, batched sort 191 ms (0.75 ms per column), distinct count 34 ms, device-to-host of the codes 12 ms: the device paid for sorting every column, while the host kernel only selects the
~22 order statistics the edges read.

DEFAULT for float32 blocks of at least ``DEVICE_MIN_ELEMENTS``: the order statistics are SELECTED on the device too (``_order_statistics_f32``: three radix passes of 11 + 11 + 10 bits over the order-preserving integer key of the float, per-target histograms, no sort).
100000 rows x 1944 columns: 871 ms against 2085 ms on the host (2.4x), 256 columns 130 against 278 ms, codes equal. Remaining cost at 256 columns: transfers about 40 ms, order statistics 37 ms (histogram kernels about 15 ms), code kernel 11 ms.
``MLFRAME_QUANTILE_CODES_DEVICE=0|1`` forces a path.

Device twin of ``_numba_utils.quantile_codes_block``: int16 quantile-bin codes for a block of finite columns.

Win axis: the host kernel selects the ~22 order statistics each column's edges read and then binary-searches every value (about 1 ms per 100000-row column, 2.1 s for the 1944 columns of the family max-T gate). Here a block of columns is sorted
once with the device batched sort, the edges are read off the sorted rows with numpy's linear-interpolation arithmetic in double precision (``_edge_value``), adjacent equal edges are dropped, and one thread per value counts the kept edges
that are <= the value (the code is that count minus one, clipped to ``[0, kept - 2]``), which is the host's upper-bound binary search. A column with at most ``n_bins`` distinct values takes exact level codes on the host, as there.

The edges are computed in double precision from the values at the input width, the comparison is ``edge <= (double) x``: the same numbers as the host kernel, so the codes are equal.
"""

from __future__ import annotations

import logging
import os

import numpy as np
from mlframe.feature_selection.filters._fast_host_ops import columns_as_rows

from pyutilz.performance.gpu_hw_launch import block_size_for
from numba import njit, prange

from ._numba_utils_cross_module import _few_distinct_levels
from ._raw_module_cache import RawModuleCache
from mlframe.utils.env_flags import env_flag
from mlframe.feature_selection.filters._device_sort_safe import device_argsort, device_sort  # noqa: F401  (thrust aborts the process on a short pool)
from ._fe_gpu_vram import pool_column_block
from typing import Any
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

#: Elements (columns x rows) from which the device radix path is the default choice for float32 blocks.
STRICT_DEVICE_MIN_ELEMENTS = 20_000_000  # the strict-resident path keeps its bulk device-to-host traffic out of this coding unless the block is large (tests/feature_selection/gpu/test_cmi_residency_traffic.py)
DEVICE_MIN_ELEMENTS = 1_500_000  # measured crossover on the GTX 1050 Ti (8 host threads): the device wins from about 1M elements at 20000 to 100000 rows (audits note), 20M was the first conservative bound
#: Fraction of the memory the pool can still hand out that one launch may use, and the device bytes held per column row (input, sorted copy, sort workspace, codes).
_BYTES_PER_COLUMN_ROW = 20
_SRC = r"""
extern "C" __global__ void quantile_codes_{TAG}(const {REAL}* __restrict__ V, const double* __restrict__ EDGES, const unsigned char* __restrict__ KEEP,
                                               const int* __restrict__ HI_CODE, const long long n, const int nb1, short* __restrict__ codes) {
    const int col = blockIdx.y;
    __shared__ double se[256];          // this column's edges and keep flags, read for every value: one load per block instead of a global read per value
    __shared__ unsigned char sk[256];
    const bool cached = nb1 <= 256;
    if (cached) for (int b = threadIdx.x; b < nb1; b += blockDim.x) { se[b] = EDGES[(long long)col * nb1 + b]; sk[b] = KEEP[(long long)col * nb1 + b]; }
    __syncthreads();
    const double* e = cached ? se : EDGES + (long long)col * nb1;
    const unsigned char* kp = cached ? sk : KEEP + (long long)col * nb1;
    const int hi_code = HI_CODE[col];
    const {REAL}* v = V + (long long)col * n;
    short* out = codes + (long long)col * n;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const double x = (double)v[i];
        int cnt = 0;
        for (int b = 0; b < nb1; ++b) cnt += (kp[b] && e[b] <= x) ? 1 : 0;
        int c = cnt - 1;
        c = c < 0 ? 0 : (c > hi_code ? hi_code : c);
        out[i] = (short)c;
    }
}
"""


_RADIX_SRC = r"""
__device__ __forceinline__ unsigned int to_key(float x) {
    const unsigned int u = __float_as_uint(x);
    return u ^ ((u >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}
extern "C" __global__ void radix_hist1(const float* __restrict__ V, const long long n, unsigned int* __restrict__ H1) {
    __shared__ unsigned int sh[2048];
    for (int b = threadIdx.x; b < 2048; b += blockDim.x) sh[b] = 0u;
    __syncthreads();
    const int col = blockIdx.y;
    const float* v = V + (long long)col * n;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) atomicAdd(&sh[to_key(v[i]) >> 21], 1u);
    __syncthreads();
    for (int b = threadIdx.x; b < 2048; b += blockDim.x) if (sh[b]) atomicAdd(&H1[(long long)col * 2048 + b], sh[b]);
}
__device__ __forceinline__ void build_chains(short* first, short* nxt, const int* b1, const int T) {
    for (int b = threadIdx.x; b < 2048; b += blockDim.x) first[b] = -1;
    __syncthreads();
    if (threadIdx.x == 0) for (int t = 0; t < T; ++t) { nxt[t] = first[b1[t]]; first[b1[t]] = (short)t; }
    __syncthreads();
}
extern "C" __global__ void radix_hist2(const float* __restrict__ V, const long long n, const int* __restrict__ BIN1, const int T, unsigned int* __restrict__ H2) {
    __shared__ short first[2048];
    __shared__ short nxt[512];
    const int col = blockIdx.y;
    const float* v = V + (long long)col * n;
    build_chains(first, nxt, BIN1 + (long long)col * T, T);
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const unsigned int key = to_key(v[i]);
        short t = first[key >> 21];
        for (; t >= 0; t = nxt[t]) atomicAdd(&H2[((long long)col * T + t) * 2048 + ((key >> 10) & 2047u)], 1u);
    }
}
extern "C" __global__ void radix_hist3(const float* __restrict__ V, const long long n, const int* __restrict__ BIN1, const int* __restrict__ BIN2, const int T, unsigned int* __restrict__ H3) {
    __shared__ short first[2048];
    __shared__ short nxt[512];
    __shared__ int mid_of[512];
    const int col = blockIdx.y;
    const float* v = V + (long long)col * n;
    for (int t = threadIdx.x; t < T; t += blockDim.x) mid_of[t] = BIN2[(long long)col * T + t];
    build_chains(first, nxt, BIN1 + (long long)col * T, T);
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const unsigned int key = to_key(v[i]);
        short t = first[key >> 21];
        if (t < 0) continue;
        const int mid = (int)((key >> 10) & 2047u);
        for (; t >= 0; t = nxt[t])
            if (mid == mid_of[t]) atomicAdd(&H3[((long long)col * T + t) * 1024 + (key & 1023u)], 1u);
    }
}
extern "C" __global__ void radix_pick(const unsigned int* __restrict__ H, const long long* __restrict__ R, int* __restrict__ BIN, long long* __restrict__ REM, const int T, const int NB, const int per_column_row) {
    // one block per (column, rank): the first bin whose running count passes the rank, and what is left of the rank before it (128 threads, NB a multiple of 128)
    __shared__ long long part[128];
    __shared__ unsigned int sh[2048];
    const int t = blockIdx.x, col = blockIdx.y;
    const unsigned int* h = H + (per_column_row ? (long long)col : (long long)col * T + t) * NB;
    const long long r = R[(long long)col * T + t];
    const int per = NB / 128;
    for (int i = threadIdx.x; i < NB; i += 128) sh[i] = h[i];  // the block reads its histogram coalesced, the ordered scan then runs on shared memory
    __syncthreads();
    long long s = 0;
    for (int k = 0; k < per; ++k) s += sh[threadIdx.x * per + (k + threadIdx.x) % per];  // the sum is order free: the rotation spreads the banks
    part[threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        long long acc = 0;
        int owner = 128;
        for (int j = 0; j < 128; ++j) {
            if (acc + part[j] > r) { owner = j; break; }
            acc += part[j];
        }
        int bin = NB;
        if (owner < 128) {
            for (int k = 0; k < per; ++k) {
                const long long c = sh[owner * per + k];
                if (acc + c > r) { bin = owner * per + k; break; }
                acc += c;
            }
        }
        BIN[(long long)col * T + t] = bin;
        REM[(long long)col * T + t] = r - acc;
    }
}
// radix_pick on a histogram table that must be zero again when the select ends (the zeroed workspace of the stream): a block whose histogram row is its own (per_column_row 0) puts
// each counted word back to zero as it loads it, and the blocks together clear the CLR words (the per-column rows an earlier select read; a later launch runs after that select ended).
extern "C" __global__ void radix_pick_clear(unsigned int* __restrict__ H, const long long* __restrict__ R, int* __restrict__ BIN, long long* __restrict__ REM, const int T, const int NB,
                                            const int per_column_row, unsigned int* __restrict__ CLR, const long long clr_n) {
    __shared__ long long part[128];
    __shared__ unsigned int sh[2048];
    const int t = blockIdx.x, col = blockIdx.y;
    unsigned int* h = H + (per_column_row ? (long long)col : (long long)col * T + t) * NB;
    const long long r = R[(long long)col * T + t];
    const int per = NB / 128;
    for (int i = threadIdx.x; i < NB; i += 128) { const unsigned int c = h[i]; sh[i] = c; if (c && !per_column_row) h[i] = 0u; }  // the second and third digit rows are mostly empty: store only where counted
    for (long long i = ((long long)blockIdx.y * gridDim.x + blockIdx.x) * 128 + threadIdx.x; i < clr_n; i += (long long)gridDim.x * gridDim.y * 128) CLR[i] = 0u;
    __syncthreads();
    long long s = 0;
    for (int k = 0; k < per; ++k) s += sh[threadIdx.x * per + (k + threadIdx.x) % per];
    part[threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        long long acc = 0;
        int owner = 128;
        for (int j = 0; j < 128; ++j) {
            if (acc + part[j] > r) { owner = j; break; }
            acc += part[j];
        }
        int bin = NB;
        if (owner < 128) {
            for (int k = 0; k < per; ++k) {
                const long long c = sh[owner * per + k];
                if (acc + c > r) { bin = owner * per + k; break; }
                acc += c;
            }
        }
        BIN[(long long)col * T + t] = bin;
        REM[(long long)col * T + t] = r - acc;
    }
}
"""

#: Words of the radix histograms (``cb * (2048 + T * 3072)``) up to which a select runs on the stream's zeroed workspace, its picks clearing what they read (no memset); a larger table
#: takes a zeroed allocation of its own, so the workspace kept for the stream stays at most 32 MB. At 1M words (4 MB) 286 of the selects of the 100000 x 1000 fit still memset their
#: tables; a memset of 16 MB is about 160 us on the card, where the picks clear only the counted words.
_RADIX_WORKSPACE_WORDS = 1 << 23


def _radix_workspace_on() -> bool:
    """Whether a small select runs on the stream's self-clearing histogram workspace (default) or zeroes its own tables (``MLFRAME_RADIX_WORKSPACE=0``).

    GTX 1050 Ti (68 C, 1733 MHz), 8 and 32 float32 rows of 100000 values, 9 ranks, 600 interleaved calls: the self-clearing picks spent 48.1 ms on the card against 39.6 ms of
    plain picks and 12.4 ms of memsets (about 6.5 us less a call, and one memset less); host time 526 against 528 us and 571 against 571 us. Clearing every word of the digit
    rows rather than the counted ones cost 4 to 20 us a call more than the memset. Above the former 1M-word cap (71 C, 1733 MHz, 100000 values, 30 ranks): 1285 against 1313 us
    a call at 32 rows (3M words), 2516 against 2586 us at 64 rows (6M words).
    """
    import os

    return os.environ.get("MLFRAME_RADIX_WORKSPACE", "1").strip().lower() not in ("0", "false", "off", "no")


#: the radix kernels keep one chain link per rank in shared memory
_RADIX_MAX_RANKS = 512
_RADIX = RawModuleCache(_RADIX_SRC)


def _order_statistics_f32(cp, v_dev, ranks: np.ndarray):
    """``(columns, len(ranks))`` float32: the value of rank ``ranks[t]`` (0-based, ascending, distinct) of every row of ``v_dev`` ``(columns, n)``, by three radix passes (11 + 11 + 10 key bits) instead of a sort."""
    cb, n = int(v_dev.shape[0]), int(v_dev.shape[1])
    T = int(ranks.size)
    if T > _RADIX_MAX_RANKS:
        raise ValueError(f"{T} ranks exceed the radix kernels' chain table ({_RADIX_MAX_RANKS})")
    mod = _RADIX.get(cp)
    w = cp.asarray(ranks.astype(np.int64))
    hist1, hist2, hist3 = (mod.get_function(f"radix_hist{i}") for i in (1, 2, 3))
    # the histograms use fixed shared tables and a grid-stride loop: any block width gives the same counts, so each launch takes its own from the device
    t1, t2, t3 = (block_size_for(k, work_items=n) for k in (hist1, hist2, hist3))

    words = cb * 2048 + cb * T * (2048 + 1024)
    self_clearing = words <= _RADIX_WORKSPACE_WORDS and _radix_workspace_on()
    pick = mod.get_function("radix_pick_clear" if self_clearing else "radix_pick")

    def select(h, rank, per_column_row: bool, nb: int, clear: Any = None):
        """``(bin, rank left within the bin)`` of every (column, rank) of the histograms ``h``, one launch; on the workspace the pick also clears its own rows and the ``clear`` view."""
        bins = cp.empty((cb, T), dtype=cp.int32)
        left = cp.empty((cb, T), dtype=cp.int64)
        args: tuple = (h, rank, bins, left, np.int32(T), np.int32(nb), np.int32(1 if per_column_row else 0))
        if self_clearing:
            args += (clear if clear is not None else h, np.int64(0 if clear is None else clear.size))
        pick((T, cb), (128,), args)  # launch-ok: 128 threads scan 16 bins each, the block is fixed by the kernel
        return bins, left

    if self_clearing:
        from ._zeroed_workspace import zeroed_workspace

        hbuf = zeroed_workspace(cp, "radix_hist", words, np.uint32)[:words]  # zero on entry; the three picks leave it zero
    else:
        # the three histograms are views of one zeroed buffer: one memset instead of three (they are all alive until the last select anyway)
        hbuf = cp.zeros(words, dtype=cp.uint32)
    try:
        h1 = hbuf[: cb * 2048].reshape(cb, 2048)
        hist1((min(64, (n + t1 - 1) // t1), cb), (t1,), (v_dev, np.int64(n), h1))
        bin1, r1 = select(h1, cp.ascontiguousarray(cp.broadcast_to(w[None, :], (cb, T))), True, 2048)  # (cb, T): first bin whose running count passes the rank

        h2 = hbuf[cb * 2048 : cb * 2048 + cb * T * 2048].reshape(cb, T, 2048)
        hist2((min(64, (n + t2 - 1) // t2), cb), (t2,), (v_dev, np.int64(n), bin1, np.int32(T), h2))
        bin2, r2 = select(h2, r1, False, 2048, clear=h1)  # the per-column rows of the first select are read: this pick clears them

        h3 = hbuf[cb * 2048 + cb * T * 2048 :].reshape(cb, T, 1024)
        hist3((min(64, (n + t3 - 1) // t3), cb), (t3,), (v_dev, np.int64(n), bin1, bin2, np.int32(T), h3))
        bin3, _ = select(h3, r2, False, 1024)
    except BaseException:
        if self_clearing:
            hbuf.fill(0)  # a select cut short leaves counts behind: the workspace must be zero for the next call
        raise

    if _join_fused_on():
        return _join_kernel(cp)(bin1, bin2, bin3)  # one launch: the three digits joined and mapped back from the sortable key to the float
    key = (bin1.astype(cp.uint32) << 21) | (bin2.astype(cp.uint32) << 10) | bin3.astype(cp.uint32)
    bits = cp.where((key >> 31) != 0, key ^ cp.uint32(0x80000000), ~key)
    return bits.view(cp.float32)


_JOIN: Any = None


def _join_fused_on() -> bool:
    """Whether the radix digits are joined into the float order statistic by one kernel (default) or by the reference cast / shift / or / where chain (``MLFRAME_RADIX_JOIN_FUSED=0``)."""
    import os

    return os.environ.get("MLFRAME_RADIX_JOIN_FUSED", "1").strip().lower() not in ("0", "false", "off", "no")


def _join_kernel(cp: Any) -> Any:
    """The elementwise kernel ``(bin1, bin2, bin3) -> float32``: the 11 / 11 / 10-bit digits form the sortable key, whose top bit says whether the float was non-negative (flip the sign bit
    back) or negative (invert every bit back); the bits are the float. The same integer operations as the reference chain, in one launch instead of about twelve."""
    global _JOIN
    if _JOIN is None:
        _JOIN = cp.ElementwiseKernel(
            "int32 b1, int32 b2, int32 b3",
            "float32 out",
            """
            const unsigned int key = ((unsigned int)b1 << 21) | ((unsigned int)b2 << 10) | (unsigned int)b3;
            const unsigned int bits = (key >> 31) != 0u ? (key ^ 0x80000000u) : ~key;
            out = __uint_as_float(bits);
            """,
            "radix_join_f32",
        )
    return _JOIN


@njit(cache=True, parallel=True, nogil=True)
def _few_levels_mask(v: np.ndarray, n_bins: int) -> np.ndarray:
    """True for the rows of ``v`` ``(columns, n)`` with at most ``n_bins`` distinct values (the early-exit scan ends within the first few values of a continuous row)."""
    out = np.zeros(v.shape[0], dtype=np.bool_)
    for j in prange(v.shape[0]):
        out[j] = _few_distinct_levels(v[j], n_bins).shape[0] > 0
    return out


_MODULES = {
    "float": RawModuleCache(_SRC.replace("{REAL}", "float").replace("{TAG}", "f32")),
    "double": RawModuleCache(_SRC.replace("{REAL}", "double").replace("{TAG}", "f64")),
}

_EDGES_SRC = r"""
// Numpy's linear interpolation between the values at lo and hi with weight g, in its double arithmetic: the _rn intrinsics round every operation on its own as
// numpy's separate ufuncs do (no contraction of a + diff * g into one fused multiply-add).
template <typename R>
__device__ __forceinline__ double edge_at(const R* __restrict__ v, const long long lo, const long long hi, const double g) {
    const double a = (double)v[lo], b = (double)v[hi];
    const double diff = __dsub_rn(b, a);
    return g >= 0.5 ? __dsub_rn(b, __dmul_rn(diff, __dsub_rn(1.0, g))) : __dadd_rn(a, __dmul_rn(diff, g));
}
// One warp per row of sorted values: the nb1 edges of the row, the keep flag of each (edge 0, and every edge that differs from the one before), the top code
// (kept edges - 2, at least 0) in counts[row] and, with count_distinct, the number of distinct values of the row in counts[rows + row].
extern "C" __global__ void quantile_edges_{TAG}(const {REAL}* __restrict__ vals, const long long T, const int count_distinct, const long long* __restrict__ lo,
                                                const long long* __restrict__ hi, const double* __restrict__ gamma, const int nb1, const int rows,
                                                double* __restrict__ edges, unsigned char* __restrict__ keep, int* __restrict__ counts) {
    const int row = (int)(((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;  // a warp is one row: its lanes leave together
    const {REAL}* __restrict__ v = vals + (long long)row * T;
    int nd = 0;
    if (count_distinct) {
        for (long long j = lane + 1; j < T; j += 32) nd += v[j] != v[j - 1];
    }
    int nk = 0;
    double carry = 0.0;  // the last edge of the previous 32: lane 0's predecessor
    for (int base = 0; base < nb1; base += 32) {  // warp-uniform trip count, so the shuffles see every lane
        const int e = base + lane;
        const double ed = e < nb1 ? edge_at(v, lo[e], hi[e], gamma[e]) : 0.0;
        double prev = __shfl_up_sync(0xffffffffu, ed, 1);  // edge e - 1 from the lane before instead of computing it again
        if (lane == 0) prev = carry;
        carry = __shfl_sync(0xffffffffu, ed, 31);
        if (e < nb1) {
            const int kp = e == 0 || ed != prev;
            edges[(long long)row * nb1 + e] = ed;
            keep[(long long)row * nb1 + e] = (unsigned char)kp;
            nk += kp;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        nd += __shfl_down_sync(0xffffffffu, nd, o);
        nk += __shfl_down_sync(0xffffffffu, nk, o);
    }
    if (lane == 0) {
        counts[row] = nk - 2 > 0 ? nk - 2 : 0;
        counts[rows + row] = 1 + nd;
    }
}
"""
_EDGES = {
    "float": RawModuleCache(_EDGES_SRC.replace("{REAL}", "float").replace("{TAG}", "f32")),
    "double": RawModuleCache(_EDGES_SRC.replace("{REAL}", "double").replace("{TAG}", "f64")),
}


def _edges_fused_on() -> bool:
    """Whether a block's edges, keep flags, top codes and distinct counts come from one kernel (default) or from the reference chain of about fourteen cupy calls and a
    sort (``MLFRAME_QUANTILE_EDGES_FUSED=0``); both give the same numbers."""
    return env_flag("MLFRAME_QUANTILE_EDGES_FUSED", True)


def _block_edges(cp: Any, vals: Any, lo_idx: Any, hi_idx: Any, gamma_dev: Any, nb1: int, count_distinct: bool) -> "tuple[Any, Any, Any]":
    """``(edges, keep, counts)`` of the rows ``vals`` ``(rows, T)``, each sorted ascending: ``edges`` the ``(rows, nb1)`` double edges (numpy's interpolation between the
    columns ``lo_idx`` and ``hi_idx`` with the weights ``gamma_dev``), ``keep`` their uint8 keep flags, ``counts`` int32 ``(2, rows)``: the top code of each row, then
    (with ``count_distinct``, else unspecified) its number of distinct values. The two counts share one buffer so one copy brings both to the host."""
    rows, T = int(vals.shape[0]), int(vals.shape[1])
    lo_idx, hi_idx = lo_idx.astype(cp.int64, copy=False), hi_idx.astype(cp.int64, copy=False)
    counts = cp.empty((2, rows), dtype=cp.int32)
    if _edges_fused_on():
        rows_c = cp.ascontiguousarray(vals)  # the launched buffer: its type picks the kernel
        real = "float" if rows_c.dtype == cp.float32 else "double"
        fn = _EDGES[real].get(cp).get_function("quantile_edges_" + ("f32" if real == "float" else "f64"))
        # Intentional float64: the edges are computed in numpy's double-precision arithmetic, as the host kernel does
        edges = cp.empty((rows, nb1), dtype=cp.float64)
        keep = cp.empty((rows, nb1), dtype=cp.uint8)
        fn(
            ((rows * 32 + 127) // 128,), (128,), (rows_c, np.int64(T), np.int32(bool(count_distinct)), lo_idx, hi_idx, gamma_dev, np.int32(nb1), np.int32(rows), edges, keep, counts)
        )  # launch-ok: a warp per row, four rows per block (measured: the kernel reads a few hundred values per row)
        return edges, keep, counts
    # Intentional float64: the edges are computed in numpy's double-precision arithmetic, as the host kernel does
    a = vals[:, lo_idx].astype(cp.float64)
    # Intentional float64: same double-precision edge arithmetic as the lower order statistic
    b = vals[:, hi_idx].astype(cp.float64)
    diff = b - a
    edges = cp.where(gamma_dev >= 0.5, b - diff * (1.0 - gamma_dev), a + diff * gamma_dev)
    keep = cp.ones(edges.shape, dtype=cp.uint8)
    keep[:, 1:] = (edges[:, 1:] != edges[:, :-1]).astype(cp.uint8)
    counts[0] = cp.maximum(keep.sum(axis=1).astype(cp.int32) - 2, 0)
    if count_distinct:
        srt = device_sort(vals, axis=1)
        counts[1] = 1 + (srt[:, 1:] != srt[:, :-1]).sum(axis=1)
    return edges, keep, counts


def _edge_positions(n: int, n_bins: int) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """Lower index, upper index and gamma of every edge quantile ``b / n_bins`` (the last is 1.0), as ``_edge_value`` computes them."""
    step = 1.0 / n_bins
    i0 = np.empty(n_bins + 1, dtype=np.int64)
    i1 = np.empty(n_bins + 1, dtype=np.int64)
    gamma = np.empty(n_bins + 1, dtype=np.float64)  # Intentional float64: numpy's interpolation weight
    for b in range(n_bins + 1):
        q = 1.0 if b == n_bins else b * step
        virtual = (n - 1) * q
        if virtual >= n - 1:
            lo = hi = n - 1
        elif virtual < 0:
            lo = hi = 0
        else:
            lo = int(np.floor(virtual))
            hi = lo + 1
        i0[b], i1[b], gamma[b] = lo, hi, virtual - lo
    return i0, i1, gamma


def _quantile_codes_column_block(cp, n_rows: int) -> int:
    """Columns per launch within what the memory pool can still hand out (at least 4)."""
    return pool_column_block(cp, n_rows, bytes_per_column_row=_BYTES_PER_COLUMN_ROW, min_block=4, fallback=16, what="device quantile codes", slack=1.5)


def quantile_codes_block_gpu(v: np.ndarray, n_bins: int, codes: np.ndarray, nx: np.ndarray, method: str = "radix") -> bool:
    """Fill ``codes`` ``(columns, n)`` int16 and ``nx`` as ``quantile_codes_block`` does for the finite block ``v``; ``False`` when the device path does not apply (the caller then runs the host kernel on the whole block)."""
    k, n = int(v.shape[0]), int(v.shape[1])
    if k == 0 or n < 2 or v.dtype not in (np.float32, np.float64):  # Intentional float64: the dtypes the block coder accepts
        return False
    try:
        import cupy as cp
    except Exception as exc:
        logger.debug("device quantile codes unavailable (%s)", exc)
        return False
    from ._numba_utils import quantile_codes_block

    i0, i1, gamma = _edge_positions(n, int(n_bins))
    i0_dev, i1_dev, gamma_dev = cp.asarray(i0), cp.asarray(i1), cp.asarray(gamma)
    nb1 = int(n_bins) + 1
    w_unique = np.unique(np.concatenate([i0, i1]))
    lo_idx, hi_idx = cp.asarray(np.searchsorted(w_unique, i0)), cp.asarray(np.searchsorted(w_unique, i1))
    block = min(_quantile_codes_column_block(cp, n), 256)
    for c0 in range(0, k, block):
        c1 = min(k, c0 + block)
        v_dev = cp.asarray(np.ascontiguousarray(v[c0:c1]))
        real = "float" if v_dev.dtype == cp.float32 else "double"  # the kernel type follows the buffer that is launched
        kernel = _MODULES[real].get(cp).get_function("quantile_codes_f32" if real == "float" else "quantile_codes_f64")
        if method == "radix" and v.dtype == np.float32 and w_unique.size <= _RADIX_MAX_RANKS:
            few = np.flatnonzero(_few_levels_mask(np.ascontiguousarray(v[c0:c1]), int(n_bins)))
            vals = _order_statistics_f32(cp, v_dev, w_unique)  # (cb, T) values at the ranks the edges read
            edges, keep, counts = _block_edges(cp, vals, lo_idx, hi_idx, gamma_dev, nb1, False)
        else:
            s = device_sort(v_dev, axis=1)
            distinct = 1 + (s[:, 1:] != s[:, :-1]).sum(axis=1)
            few = np.flatnonzero(cp.asnumpy(distinct) <= int(n_bins))
            edges, keep, counts = _block_edges(cp, s, i0_dev, i1_dev, gamma_dev, nb1, False)
        out = cp.empty((c1 - c0, n), dtype=cp.int16)
        threads = block_size_for(kernel, work_items=n)  # grid-stride loop, edges staged in a table sized by the edge count: independent of the block width
        grid = (min(1024, (n + threads - 1) // threads), c1 - c0)
        kernel(grid, (threads,), (v_dev, edges, keep, counts[0], np.int64(n), np.int32(nb1), out))
        # the top code is the largest code of a finite row: its maximum equals the last edge, which every kept edge is at most
        nx[c0:c1] = cp.asnumpy(counts[0]).astype(np.int64) + 1
        codes[c0:c1] = cp.asnumpy(
            out.astype(cp.int8) if int(n_bins) <= 127 else out
        )  # the codes are below n_bins: bytes come back when they fit one, the assignment widens them into the int16 block
        if few.size:  # few distinct values: exact level codes, as the host kernel gives them
            rows = c0 + few
            sub_codes = np.empty((few.size, n), dtype=np.int16)
            sub_nx = np.empty(few.size, dtype=np.int64)
            quantile_codes_block(np.ascontiguousarray(v[rows]), int(n_bins), sub_codes, sub_nx)
            codes[rows] = sub_codes
            nx[rows] = sub_nx
    return True


def _resident_f32_blocks(cp: Any, v_dev: Any, n_bins: int) -> Any:
    """Blocks of the resident coder: yields ``(c0, c1, out, block_nx, rows, codes, nx)`` for each block of at most 256 columns of ``v_dev``: ``out`` the ``(c1 - c0, n)`` int16 device codes of the block,
    ``block_nx`` the host level counts of its rows (largest code + 1), and for
    the rows that may hold at most ``n_bins`` distinct values the host's exact level codes: ``rows`` their indices in the block, ``codes`` their ``(len(rows), n)`` int16 codes, ``nx`` their level counts
    (all three empty when no row is few-valued). The caller puts the exact rows over ``out``'s own, on the host or on the device."""
    from ._numba_utils import quantile_codes_block

    k, n = int(v_dev.shape[0]), int(v_dev.shape[1])
    kernel = _MODULES["float"].get(cp).get_function("quantile_codes_f32")
    i0, i1, gamma = _edge_positions(n, int(n_bins))
    gamma_dev = cp.asarray(gamma)
    nb1 = int(n_bins) + 1
    w_unique = np.unique(np.concatenate([i0, i1]))
    lo_idx, hi_idx = cp.asarray(np.searchsorted(w_unique, i0)), cp.asarray(np.searchsorted(w_unique, i1))
    block = min(_quantile_codes_column_block(cp, n), 256)
    for c0 in range(0, k, block):
        c1 = min(k, c0 + block)
        vb = v_dev[c0:c1]
        vals = _order_statistics_f32(cp, vb, w_unique)  # (cb, T): values at ascending ranks, so every row is sorted
        edges, keep, counts = _block_edges(cp, vals, lo_idx, hi_idx, gamma_dev, nb1, True)
        host_counts = cp.asnumpy(counts)
        maybe_few = np.flatnonzero(host_counts[1] <= int(n_bins))
        # the top code is the largest code of a finite row: its maximum equals the last edge, which every kept edge is at most
        block_nx = host_counts[0].astype(np.int64) + 1
        out = cp.empty((c1 - c0, n), dtype=cp.int16)
        threads = block_size_for(kernel, work_items=n)
        kernel((min(1024, (n + threads - 1) // threads), c1 - c0), (threads,), (vb, edges, keep, counts[0], np.int64(n), np.int32(nb1), out))
        rows = np.empty(0, dtype=np.int64)
        sub_codes = np.empty((0, n), dtype=np.int16)
        sub_nx = np.empty(0, dtype=np.int64)
        if maybe_few.size:
            host_rows = cp.asnumpy(vb[cp.asarray(maybe_few)])
            few = np.flatnonzero(_few_levels_mask(host_rows, int(n_bins)))
            if few.size:  # few distinct values: exact level codes, as the host kernel gives them
                sub_codes = np.empty((few.size, n), dtype=np.int16)
                sub_nx = np.empty(few.size, dtype=np.int64)
                quantile_codes_block(np.ascontiguousarray(host_rows[few]), int(n_bins), sub_codes, sub_nx)
                rows = maybe_few[few]
        yield c0, c1, out, block_nx, rows, sub_codes, sub_nx


def quantile_codes_resident_f32(cp: Any, v_dev: Any, n_bins: int, codes: np.ndarray, nx: np.ndarray) -> None:
    """``quantile_codes_block_gpu`` of a RESIDENT finite float32 block ``v_dev`` ``(columns, n)`` (C-contiguous): same edges, same code kernel, codes copied into the
    host ``codes`` / ``nx``. Only the rows that may have at most ``n_bins`` distinct values are copied to the host: a row whose order statistics already hold more
    than ``n_bins`` distinct values has more levels, the others are checked exactly by the host kernel and, when few-valued, take its exact level codes."""
    for c0, c1, out, block_nx, rows, sub_codes, sub_nx in _resident_f32_blocks(cp, v_dev, n_bins):
        nx[c0:c1] = block_nx
        codes[c0:c1] = cp.asnumpy(
            out.astype(cp.int8) if int(n_bins) <= 127 else out
        )  # the codes are below n_bins: bytes come back when they fit one, the assignment widens them into the int16 block
        if rows.size:
            codes[c0 + rows] = sub_codes
            nx[c0 + rows] = sub_nx


def quantile_codes_resident_f32_device(cp: Any, v_dev: Any, n_bins: int, dtype: Any = None) -> "tuple[Any, np.ndarray]":
    """:func:`quantile_codes_resident_f32` that leaves the codes on the device: ``(codes, nx)`` with ``codes`` the ``(columns, n)`` device matrix of ``dtype`` (default int16) and ``nx`` the host level
    counts. The values are the host-copy form's; only the few-valued rows (and the per-column maximum) cross the bus."""
    k, n = int(v_dev.shape[0]), int(v_dev.shape[1])
    codes = cp.empty((k, n), dtype=cp.dtype(dtype if dtype is not None else np.int16))
    nx = np.empty(k, dtype=np.int64)
    for c0, c1, out, block_nx, rows, sub_codes, sub_nx in _resident_f32_blocks(cp, v_dev, n_bins):
        if rows.size:
            out[cp.asarray(rows)] = cp.asarray(sub_codes)
        nx[c0:c1] = block_nx
        codes[c0:c1] = out
        if rows.size:
            nx[c0 + rows] = sub_nx
    return codes, nx


def _device_min_elements() -> int:
    """Elements from which the device codes are the default: ``DEVICE_MIN_ELEMENTS``, or ``STRICT_DEVICE_MIN_ELEMENTS`` under the strict-resident path, whose contract forbids a bulk device-to-host copy that a host consumer of the codes needs (the codes are copied back here)."""
    try:
        from ._gpu_strict_fe import fe_gpu_strict_resident_enabled

        if fe_gpu_strict_resident_enabled():
            return STRICT_DEVICE_MIN_ELEMENTS
    except Exception as exc:
        logger.debug("strict-resident probe failed (%s); using the default bound", exc)
    return 0  # outside the strict contract the swept verdict decides at every size (its fallback is DEVICE_MIN_ELEMENTS)


def quantile_codes_block_auto(v: np.ndarray, n_bins: int, codes: np.ndarray, nx: np.ndarray, host_kernel: Any = None, host_consumer: bool = False) -> None:
    """``quantile_codes_block`` on the device when the block is a large float32 one and the device is usable, else ``host_kernel`` (default: the njit kernel); any device fault returns to the host kernel."""
    if host_kernel is None:
        from ._numba_utils import quantile_codes_block as host_kernel

    if _device_wanted(v.dtype, int(v.shape[0]) * int(v.shape[1]), host_consumer):
        try:
            if quantile_codes_block_gpu(v, n_bins, codes, nx):
                return
        except Exception as exc:
            logger.warning("device quantile codes failed (%s: %s); using the host kernel", type(exc).__name__, exc)
            _note_oom(exc)
    host_kernel(v, n_bins, codes, nx)


def _device_wanted(dtype: Any, elements: int, host_consumer: bool = False) -> bool:
    """Whether a block of ``elements`` values of ``dtype`` is coded on the device: ``MLFRAME_QUANTILE_CODES_DEVICE=0|1`` forces it, else a float32 block of at least the measured crossover.

    ``host_consumer``: the caller reads the codes on the host whatever path makes them, so the strict-resident bound (which keeps a bulk device-to-host copy out of a resident pipeline) does not
    apply and the measured crossover decides (384 x 30000: 0.26 s on the device against 0.68 s on the host kernel inside the grouped-quantile scorer)."""
    forced = os.environ.get("MLFRAME_QUANTILE_CODES_DEVICE", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    if dtype != np.float32:
        return False
    strict_bound = 0 if host_consumer else _device_min_elements()
    if elements < strict_bound:  # the strict-resident bound is a contract, not a speed choice: below it the host codes whatever the cache says
        return False
    from ._quantile_codes_ktc import use_device_quantile_codes

    return bool(use_device_quantile_codes(int(elements)))


@oom_resilient
def quantile_codes_stored_columns(arr: np.ndarray, n_bins: int, codes: np.ndarray, nx: np.ndarray) -> bool:
    """Fill ``codes`` ``(columns, n)`` int16 and ``nx`` for the columns of ``arr`` ``(n, columns)`` float32 when ``arr`` is a matrix the frame store or the cell registry can rebuild on the device: each block of at
    most 256 columns is taken from the store (or built from the stored raw columns) instead of uploaded, and coded by the resident radix coder. ``False`` (nothing to do, the caller codes ``arr``) when ``arr`` is not
    registered, the store is off, the size does not reach the device bound or the device is unusable; a block the store cannot serve is uploaded."""
    n, k = int(arr.shape[0]), int(arr.shape[1])
    if arr.ndim != 2 or n < 2 or k == 0 or not _device_wanted(arr.dtype, n * k):
        return False
    from ._fe_cells_device import cells_of
    from ._fe_frame_device_store import _enabled, columns_of, device_block

    if not _enabled() or (columns_of(arr) is None and cells_of(arr) is None):
        return False
    try:
        import cupy as cp

        block = min(_quantile_codes_column_block(cp, n), 256)
        for c0 in range(0, k, block):
            c1 = min(k, c0 + block)
            dev = device_block(arr[:, c0:c1])
            v_dev = cp.ascontiguousarray(dev.T) if dev is not None else cp.asarray(columns_as_rows(arr, slice(c0, c1)))
            del dev
            quantile_codes_resident_f32(cp, v_dev, int(n_bins), codes[c0:c1], nx[c0:c1])
            del v_dev
        return True
    except Exception as exc:
        reraise_oom(exc)
        logger.warning("device quantile codes of stored columns failed (%s: %s); using the host path", type(exc).__name__, exc)
        _note_oom(exc)
        return False


def _note_oom(exc: Exception) -> None:
    """Arm the shared out-of-memory cooldown when ``exc`` is a device allocation failure."""
    try:
        import cupy as _cp

        if isinstance(exc, _cp.cuda.memory.OutOfMemoryError):
            from ._fe_gpu_vram import note_gpu_oom

            note_gpu_oom()  # the call sites shrink their own blocks (pool_column_block) but can still OOM; arm the shared cooldown for the others
    except Exception:  # nosec B110 - best-effort cooldown note, never let it mask the original failure
        logger.debug("GPU out-of-memory cooldown note failed", exc_info=True)


__all__ = [
    "quantile_codes_block_gpu",
    "quantile_codes_block_auto",
    "quantile_codes_resident_f32",
    "quantile_codes_resident_f32_device",
    "quantile_codes_stored_columns",
]
