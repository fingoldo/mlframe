"""Conditional MI of within-stratum shuffled columns, counted per stratum in shared memory instead of through global atomics.

The permutation null of ``CMI(x; y | z)`` shuffles a candidate inside the strata of ``z``. In the z-sorted row order every stratum is a contiguous run of a few rows, so the ``(x, y)`` cell
counts of a stratum fit a small private histogram; the entropy and occupied-cell count of the ``(x, y, z)`` joint are the sums over strata, with no scattered atomics into a table of
``Kx * Kyz`` cells per column (2.5 million of them for 25 permutations of 100000 rows, the slow half of the null once the joint outgrows shared memory).
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, Optional

import numpy as np

from mlframe.utils.log_throttle import log_throttle

from ._kernel_types import render

logger = logging.getLogger(__name__)

#: Cells of one stratum's private ``(x, y)`` histogram the kernel handles, and the threads that each own one stratum.
MAX_CELLS = 64
_THREADS = 128
#: Shared memory of one block the private-histogram kernels may take (the 48 KiB every device grants without an opt-in).
_PRIVATE_SMEM_BYTES = 48 * 1024
#: Below this many strata the per-thread serial loops cannot fill the device, and the joint is small enough for the shared-memory count anyway.
MIN_STRATA = 256
#: Widest ``(x, y)`` table the wide route (``_cmi_null_strata_wide_gpu``) takes; ``MLFRAME_STRATA_WIDE=0`` switches the route off.
MAX_CELLS_WIDE = 12288


def wide_route_enabled() -> bool:
    """Whether tables above ``MAX_CELLS`` cells run on the wide route (default yes; ``MLFRAME_STRATA_WIDE=0`` sends them to the dense route)."""
    return os.environ.get("MLFRAME_STRATA_WIDE", "1").strip().lower() not in ("0", "false", "off", "no")


# Win axis. Two kernels, one launcher; the shape rule picks (``LONG_STRATUM_ROWS``):
#   direct (v1, ``strata_xy_entropy``): one thread per stratum reads its own run from global memory. Wins with short strata (20 rows and fewer, 5000 strata and more) and wide (x, y) tables, where the
#                private histograms avoid shared atomics. nvprof at 5000 strata: 236 us, gld efficiency 6.7% (9.3 transactions per request: the lanes' runs are one stratum apart), warp execution 78%.
#   rows (v3, ``strata_xy_entropy_rows``): the block's threads walk the rows of its 128 strata together (coalesced 4-byte stratum ranks and byte codes, gld efficiency 64%, warp execution 98%) and count
#                into one shared table with shared atomics. Wins with long strata (300 and 1000 strata: 0.81 / 0.57 ms against 0.96 / 0.77), loses with short ones and wide tables through bank conflicts
#                and same-cell atomics (5000 strata 8 x 8: 1.06 ms against 0.67, kernel time).
#: Average stratum length (rows) from which the rows kernel runs.
LONG_STRATUM_ROWS = 64

# A third, staged variant (rows of the block loaded coalesced into shared memory, then read per thread) measured equal to ``rows`` at long strata and slower at short ones, and was dropped.
_SRC = r"""
// coalescing-ok: the kept direct version: one thread per stratum reads its own run, gld efficiency 6.7 percent (nvprof); it is the faster kernel for short strata (236 us against 270 us for strata_xy_entropy_rows at 5000 strata, 668 us against 1.06 ms with an 8 x 8 table), the rows kernel takes long strata; the win axis is written at the top of the module
extern "C" __global__
void strata_xy_entropy(const unsigned char* __restrict__ xs, const unsigned char* __restrict__ ys, const int* __restrict__ starts,
                       const int S, const int n, const int Ky, const int cells, const {ACC}* __restrict__ ent,
                       {ACC}* __restrict__ h_out, int* __restrict__ k_out) {
    extern __shared__ int hist[];
    __shared__ {ACC} red_h[128];
    __shared__ int red_k[128];
    const int tid = threadIdx.x;
    const int p = blockIdx.y;
    const int stride = cells | 1;
    const int s = blockIdx.x * blockDim.x + tid;
    {ACC} h = 0;
    int k = 0;
    if (s < S) {
        int* mine = hist + tid * stride;
        for (int c = 0; c < cells; ++c) mine[c] = 0;
        const unsigned char* xp = xs + (long long)p * n;
        const int lo = starts[s], hi = starts[s + 1];
        for (int r = lo; r < hi; ++r) mine[(int)xp[r] * Ky + (int)ys[r]]++;
        for (int c = 0; c < cells; ++c) {
            const int v = mine[c];
            if (v > 0) { h += ent[v]; ++k; }
        }
    }
    red_h[tid] = h;
    red_k[tid] = k;
    __syncthreads();
    for (int t = blockDim.x >> 1; t > 0; t >>= 1) {
        if (tid < t) { red_h[tid] += red_h[tid + t]; red_k[tid] += red_k[tid + t]; }
        __syncthreads();
    }
    if (tid == 0) { h_out[(long long)p * gridDim.x + blockIdx.x] = red_h[0]; k_out[(long long)p * gridDim.x + blockIdx.x] = red_k[0]; }
}
"""
_SRC_ROWS = r"""
extern "C" __global__
void strata_xy_entropy_rows(const unsigned char* __restrict__ xs, const unsigned char* __restrict__ ys, const int* __restrict__ srank, const int* __restrict__ starts,
                            const int S, const int n, const int Ky, const int cells, const {ACC}* __restrict__ ent,
                            {ACC}* __restrict__ h_out, int* __restrict__ k_out) {
    extern __shared__ int hist[];
    __shared__ {ACC} red_h[128];
    __shared__ int red_k[128];
    const int tid = threadIdx.x;
    const int p = blockIdx.y;
    const int stride = cells | 1;
    const int s0 = blockIdx.x * blockDim.x;
    const int s1 = min(S, s0 + (int)blockDim.x);
    for (int u = tid; u < (int)blockDim.x * stride; u += blockDim.x) hist[u] = 0;
    __syncthreads();
    const unsigned char* xp = xs + (long long)p * n;
    const int r1 = starts[s1];
    for (int r = starts[s0] + tid; r < r1; r += blockDim.x) atomicAdd(&hist[(srank[r] - s0) * stride + (int)xp[r] * Ky + (int)ys[r]], 1);
    __syncthreads();
    {ACC} h = 0;
    int k = 0;
    if (s0 + tid < S) {
        const int* mine = hist + tid * stride;
        for (int c = 0; c < cells; ++c) {
            const int v = mine[c];
            if (v > 0) { h += ent[v]; ++k; }
        }
    }
    red_h[tid] = h;
    red_k[tid] = k;
    __syncthreads();
    for (int t = blockDim.x >> 1; t > 0; t >>= 1) {
        if (tid < t) { red_h[tid] += red_h[tid + t]; red_k[tid] += red_k[tid + t]; }
        __syncthreads();
    }
    if (tid == 0) { h_out[(long long)p * gridDim.x + blockIdx.x] = red_h[0]; k_out[(long long)p * gridDim.x + blockIdx.x] = red_k[0]; }
}
"""
_SRC_FINISH = r"""
// One warp per row p: the lanes stride over the row's block partials (coalesced), a shuffle tree adds them up. The second set (the wide route's long strata) is summed the same way and
// added last, so the total is (sum of the first) + (sum of the second), the order the two separate reductions gave.
extern "C" __global__
void strata_partials_sum(const {ACC}* __restrict__ h1, const int* __restrict__ k1, const int b1, const {ACC}* __restrict__ h2, const int* __restrict__ k2, const int b2, const int P,
                         {ACC}* __restrict__ h, long long* __restrict__ k) {
    const int lane = threadIdx.x & 31;
    const int p = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (p >= P) return;
    {ACC} s1 = 0, s2 = 0;
    long long c = 0;
    for (int b = lane; b < b1; b += 32) { s1 += h1[(long long)p * b1 + b]; c += k1[(long long)p * b1 + b]; }
    for (int b = lane; b < b2; b += 32) { s2 += h2[(long long)p * b2 + b]; c += k2[(long long)p * b2 + b]; }
    for (int o = 16; o > 0; o >>= 1) {
        s1 += __shfl_down_sync(0xffffffffu, s1, o);
        s2 += __shfl_down_sync(0xffffffffu, s2, o);
        c += __shfl_down_sync(0xffffffffu, c, o);
    }
    if (lane == 0) { h[p] = s1 + s2; k[p] = c; }
}
"""
_FINISH_WARPS = 8  # rows per block of the finishing kernel

# The null CMI of every shuffle from the (x, z) block partials (one row: a shuffle inside the strata keeps that joint) and the (x, y, z) totals per shuffle, in one block: the partials are
# summed by a strided pass and a shared tree, then each thread writes the CMI of its shuffles. It replaces the (x, z) reduction (or its int64 cast), the two broadcast copies the generic
# assembly made of the shared (x, z) term, and that assembly launch.
_SRC_ASSEMBLE = r"""
extern "C" __global__
void strata_cmi_assemble(const {ACC}* __restrict__ hxz_part, const int* __restrict__ kxz_part, const int nb,
                         const {ACC}* __restrict__ h_xyz, const long long* __restrict__ k_xyz, const {ACC} hc, const {ACC} kc, const {ACC} inv2n, const int P,
                         {ACC}* __restrict__ out) {
    __shared__ {ACC} red_h[256];
    __shared__ long long red_k[256];
    const int tid = threadIdx.x;
    {ACC} h = 0;
    long long k = 0;
    for (int b = tid; b < nb; b += blockDim.x) { h += hxz_part[b]; k += kxz_part[b]; }
    red_h[tid] = h;
    red_k[tid] = k;
    __syncthreads();
    for (int t = blockDim.x >> 1; t > 0; t >>= 1) {
        if (tid < t) { red_h[tid] += red_h[tid + t]; red_k[tid] += red_k[tid + t]; }
        __syncthreads();
    }
    const {ACC} h_xz = red_h[0];
    const long long k_xz = red_k[0];
    for (int i = tid; i < P; i += blockDim.x) {
        const {ACC} v = (h_xz - h_xyz[i] + hc) - (({ACC})(k_xyz[i] - k_xz) + kc) * inv2n;
        out[i] = v > 0.0 ? v : 0.0;
    }
}
"""
_ASSEMBLE_THREADS = 256
_MODULES: dict = {}
_LOCK = threading.Lock()


def kernel_finish(cp: Any) -> Any:
    """``strata_partials_sum`` compiled once per process."""
    with _LOCK:
        mod = _MODULES.get("finish64")
        if mod is None:
            mod = _MODULES["finish64"] = cp.RawModule(code=render(_SRC_FINISH, acc=np.float64))  # Intentional float64: the entropy sums are the statistic compared with a threshold
        return mod.get_function("strata_partials_sum")


def partials_sum(cp: Any, h_part: Any, k_part: Any, h_more: Any = None, k_more: Any = None) -> "tuple[Any, Any]":
    """``(h (P,) double, k (P,) int64)``: the row sums of the ``(P, blocks)`` partials ``h_part`` / ``k_part`` plus, when given, those of ``h_more`` / ``k_more``, in one launch
    (two to four reductions and an add before)."""
    P, b1 = int(h_part.shape[0]), int(h_part.shape[1])
    b2 = 0 if h_more is None else int(h_more.shape[1])
    h = cp.empty(P, dtype=cp.float64)  # Intentional float64: the entropy sums are the statistic compared with a threshold
    k = cp.empty(P, dtype=cp.int64)
    if P:
        h2, k2 = (h_part, k_part) if h_more is None else (h_more, k_more)
        kernel_finish(cp)(((P + _FINISH_WARPS - 1) // _FINISH_WARPS,), (32 * _FINISH_WARPS,), (h_part, k_part, np.int32(b1), h2, k2, np.int32(b2), np.int32(P), h, k))  # launch-ok: one warp per row, 8 rows a block
    return h, k


def kernel_assemble(cp: Any, real: Any = None) -> Any:
    """``strata_cmi_assemble`` compiled once per process (the sums are double precision whatever ``real`` is); registry factory.

    Profiled (nvprof, GTX 1050 Ti at 1733 MHz, 92 partials, 25 shuffles): 3.0 us; one block by construction (occupancy 0.11), warp execution efficiency 95 percent, load efficiency 96 percent,
    45 percent of the stalls at the tree's barriers, no local memory."""
    with _LOCK:
        mod = _MODULES.get("assemble64")
        if mod is None:
            mod = _MODULES["assemble64"] = cp.RawModule(code=render(_SRC_ASSEMBLE, acc=np.float64))  # Intentional float64: the CMI is the statistic compared with a threshold
        return mod.get_function("strata_cmi_assemble")


def strata_cmi_from_partials(cp: Any, hxz_part: Any, kxz_part: Any, h_xyz: Any, k_xyz: Any, hc: float, kc: float, inv2n: float) -> Any:
    """``max((h_xz - h_xyz + hc) - ((k_xyz - k_xz) + kc) * inv2n, 0)`` per shuffle, ``h_xz`` / ``k_xz`` the sums of the ``(1, blocks)`` partials of the shared ``(x, z)`` joint, in one launch."""
    P = int(h_xyz.shape[0])
    out = cp.empty(P, dtype=cp.float64)  # Intentional float64: the CMI is the statistic compared with a threshold
    kernel_assemble(cp)(
        (1,),
        (_ASSEMBLE_THREADS,),
        (
            cp.ascontiguousarray(hxz_part),
            cp.ascontiguousarray(kxz_part),
            np.int32(hxz_part.size),
            cp.ascontiguousarray(h_xyz),
            k_xyz.astype(cp.int64, copy=False),
            float(hc),
            float(kc),
            float(inv2n),
            np.int32(P),
            out,
        ),
    )  # launch-ok: one block, the (x, z) partials are a few hundred values and the shuffles a few dozen
    return out


def kernel(cp: Any, real: Any = None) -> Any:
    """``strata_xy_entropy`` compiled once per process (counts are integers and the sums are double precision, so ``real`` does not change the module)."""
    with _LOCK:
        mod = _MODULES.get("acc64")
        if mod is None:
            mod = _MODULES["acc64"] = cp.RawModule(code=render(_SRC, acc=np.float64))  # Intentional float64: the entropy sums are the statistic compared with a threshold
        return mod.get_function("strata_xy_entropy")


def kernel_rows(cp: Any, real: Any = None) -> Any:
    """``strata_xy_entropy_rows`` (rows read coalesced, block-wide shared-memory counts) compiled once per process."""
    with _LOCK:
        mod = _MODULES.get("rows64")
        if mod is None:
            mod = _MODULES["rows64"] = cp.RawModule(code=render(_SRC_ROWS, acc=np.float64))  # Intentional float64: the entropy sums are the statistic compared with a threshold
        return mod.get_function("strata_xy_entropy_rows")


_ENT_TABLES: dict = {}
_ENT_LOCK = threading.Lock()
_ENT_TABLES_MAX = 4


def _entropy_table(cp: Any, n: int) -> Any:
    """``ent[v] = -(v / n) ln(v / n)`` for v = 0..n as a double precision device table, cached per ``n`` (a gate round asks for the same ``n`` hundreds of times).

    A table read replaces a double-precision ``log`` per occupied cell, which runs at 1/32 of the FP32 rate on consumer cards (15.1 ms against 1.4 ms at 36698 strata).
    """
    with _ENT_LOCK:
        table = _ENT_TABLES.get(n)
        if table is None:
            inv_n = 1.0 / float(max(1, n))
            counts = cp.arange(n + 1, dtype=cp.float64)  # Intentional float64: entropy terms of the MI statistic
            table = cp.zeros(n + 1, dtype=cp.float64)
            table[1:] = -(counts[1:] * inv_n) * cp.log(counts[1:] * inv_n)
            if len(_ENT_TABLES) >= _ENT_TABLES_MAX:
                _ENT_TABLES.pop(next(iter(_ENT_TABLES)))  # evict-ok: a miss rebuilds the table, a pure function of n
            _ENT_TABLES[n] = table
        return table


def strata_joint_entropy(cp: Any, xs: Any, ys: Any, starts: Any, kx: int, ky: int, srank: Any = None) -> "tuple[Any, Any]":
    """``(h, k)`` device vectors of the ``(x, y, stratum)`` joint of every row of ``xs`` ``(P, n)`` uint8: entropy in nats and occupied-cell count, summed over the strata ``starts`` delimits
    (the block partials of :func:`strata_joint_partials`, reduced)."""
    h_part, k_part = strata_joint_partials(cp, xs, ys, starts, kx, ky, srank)
    if int(h_part.shape[1]) == 1:
        return h_part[:, 0], k_part[:, 0].astype(cp.int64)  # one block holds every stratum: its partial is the total (a view, no reduction launch)
    return partials_sum(cp, h_part, k_part)


def strata_joint_partials(cp: Any, xs: Any, ys: Any, starts: Any, kx: int, ky: int, srank: Any = None) -> "tuple[Any, Any]":
    """``(P, blocks)`` double entropy and int32 occupied-cell partials of the ``(x, y, stratum)`` joint of every row of ``xs`` ``(P, n)`` uint8, one per block of 128 strata.

    With ``srank`` (the int32 stratum rank of every row) the coalesced rows kernel runs; without it the one-thread-per-stratum kernel does. ``ys=None`` asks for the ``(x, stratum)`` joint of a
    single row (``P == 1``): the kernel reads the cell from the row itself with a zero ``y`` stride, so no all-zero ``y`` vector is filled."""
    P, n = int(xs.shape[0]), int(xs.shape[1])
    S = int(starts.shape[0]) - 1
    ent = _entropy_table(cp, n)
    if ys is None:
        if P != 1:
            raise ValueError("the (x, stratum) joint without y reads one row")
        ys, ky_stride, cells = xs, 0, int(kx)  # cell = x * 0 + x
    else:
        ky_stride, cells = int(ky), int(kx) * int(ky)
    blocks = (S + _THREADS - 1) // _THREADS
    # Intentional float64: the kernel writes double entropy partials
    h_part = cp.empty((P, blocks), dtype=cp.float64)
    k_part = cp.empty((P, blocks), dtype=cp.int32)
    smem = _THREADS * (cells | 1) * 4
    if srank is not None:
        kernel_rows(cp)((blocks, P), (_THREADS,), (xs, ys, srank, starts, np.int32(S), np.int32(n), np.int32(ky_stride), np.int32(cells), ent, h_part, k_part), shared_mem=smem)  # launch-ok: 128 threads each own one stratum's histogram row in the block's table, and the tree reduction is sized for 128 threads
    else:
        kernel(cp)((blocks, P), (_THREADS,), (xs, ys, starts, np.int32(S), np.int32(n), np.int32(ky_stride), np.int32(cells), ent, h_part, k_part), shared_mem=smem)  # launch-ok: each of the 128 threads owns one stratum's private histogram, and the tree reduction is sized for 128 threads
    return h_part, k_part


# H(z), H(y, z) and their occupied-cell counts depend only on the support and the target (not on the candidate), and a gate round calls the null for every candidate with the
# SAME device arrays. A short identity-keyed list keeps them (strong references, so an id cannot be recycled into a false match).
_ZY_TERMS_CACHE: list[tuple[Any, Any, tuple[Any, Any, Any, Any]]] = []  # [(dz, dy, (ky, h_zy, k_z, k_yz))], newest last
_ZY_TERMS_CACHE_MAX = 4
_ZY_TERMS_LOCK = threading.Lock()


def _zy_terms(cp: Any, dz: Any, dy: Any, inv_n: float) -> tuple[Any, Any, Any, Any]:
    """``(ky, h_yz - h_z, k_z, k_yz)`` of the support ``dz`` and the target ``dy``, computed once per array pair."""
    from ._fe_batched_mi import joint_entropy_gpu

    with _ZY_TERMS_LOCK:
        for zk, yk, terms in _ZY_TERMS_CACHE:
            if zk is dz and yk is dy:
                return terms
    ky = int(dy.max()) + 1 if dy.size else 1
    kz = int(dz.max()) + 1
    h_z, k_z = joint_entropy_gpu([dz], [kz], inv_n)
    yz = dy * kz + dz
    h_yz, k_yz = joint_entropy_gpu([yz], [int(yz.max()) + 1], inv_n)
    terms = (ky, float(h_yz - h_z), k_z, k_yz)
    with _ZY_TERMS_LOCK:
        _ZY_TERMS_CACHE.append((dz, dy, terms))
        del _ZY_TERMS_CACHE[:-_ZY_TERMS_CACHE_MAX]
    return terms


# The run starts of the strata depend only on the dense stratum rank of the z-sorted rows, which every candidate of a gate round shares (the layout cache hands out one array, and ``z_rank_d[:, 0]`` is a new
# view of it on each call, so the key is the buffer address, shape and strides). The entry keeps a reference to the view, so the buffer cannot be recycled under the key.
_STRATA_RUNS_CACHE: list[tuple[tuple, Any, Any, Any]] = []  # [(key, z_rank view, srank, starts)], newest last
_STRATA_RUNS_CACHE_MAX = 4
_STRATA_RUNS_LOCK = threading.Lock()


def _strata_runs(cp: Any, z_rank: Any, S: int) -> tuple:
    """``(srank, starts)``: the int32 stratum rank and the ``S + 1`` run starts of the strata, built once per stratum layout."""
    key = (int(z_rank.data.ptr), tuple(z_rank.shape), tuple(z_rank.strides), str(z_rank.dtype), int(S))
    with _STRATA_RUNS_LOCK:
        for k, _ref, srank, starts in _STRATA_RUNS_CACHE:
            if k == key:
                return srank, starts
    srank = z_rank.astype(cp.int32)
    starts = cp.zeros(S + 1, dtype=cp.int32)
    starts[1:] = cp.cumsum(cp.bincount(srank, minlength=S)).astype(cp.int32)
    with _STRATA_RUNS_LOCK:
        _STRATA_RUNS_CACHE.append((key, z_rank, srank, starts))
        del _STRATA_RUNS_CACHE[:-_STRATA_RUNS_CACHE_MAX]
    return srank, starts


_GATHER_U8: dict = {}
_GATHER_U8_LOCK = threading.Lock()


def gather_u8(cp: Any, src: Any, idx: Any) -> Any:
    """``src[idx]`` as bytes in one launch (the take and the cast to uint8 of ``src[idx].astype(cp.uint8)`` were two): the values are codes below 256."""
    key = (int(cp.cuda.Device().id), src.dtype.str, idx.dtype.str)
    with _GATHER_U8_LOCK:
        fn = _GATHER_U8.get(key)
        if fn is None:
            fn = _GATHER_U8[key] = cp.ElementwiseKernel("raw T src, I idx", "uint8 o", "o = (unsigned char)src[idx];", "mlframe_gather_u8")
    return fn(src, idx)


def strata_null_cmi(cp: Any, shuffled_sorted: Any, y_sorted: Any, z_rank: Any, dz: Any, dy: Any, kx: int, order_d: Any, x_sorted: Any, variant: Optional[str] = None,
                    nrank: Optional[int] = None) -> Optional[Any]:
    """CMI(x_perm; y | z) of every shuffled column, as a device ``(P,)`` vector, or ``None`` when this route does not apply.

    ``shuffled_sorted`` ``(P, n)`` are within-stratum shuffles of ``x_sorted`` in z-sorted order, ``y_sorted`` / ``z_rank`` the target and dense stratum rank in that order, ``dz`` / ``dy`` the support and
    target in the original order (the fixed ``H(z)`` / ``H(y, z)`` terms). Applies when the stratum histogram is small, there are enough strata to fill the device, and codes fit a byte.
    ``shuffled_sorted`` and ``y_sorted`` may already be bytes (no copy is made then); ``nrank`` is the stratum count when the caller knows it (no read of the last rank).
    ``order_d`` and ``x_sorted`` are not read: the ``(x, z)`` joint comes from the first shuffled row, which a within-stratum shuffle leaves with the joint of ``x_sorted``.
    """
    n = int(shuffled_sorted.shape[1])
    S = int(nrank) if nrank is not None else int(z_rank[-1]) + 1
    inv_n = 1.0 / float(max(1, n))
    if kx > 255 or S < MIN_STRATA:  # known on the host: declined before the entropy terms of the support and the target are computed on the device (they were, for every declined call)
        log_throttle(
            logger, "cmi_null_strata_gpu_declined_early", logging.INFO,
            "per-stratum null CMI declined (kx=%d, strata=%d; needs codes<=255, strata>=%d); the dense route runs for this call", kx, S, MIN_STRATA,
        )
        return None
    ky, h_zy, k_z, k_yz = _zy_terms(cp, dz, dy, inv_n)
    wide = MAX_CELLS < kx * ky <= MAX_CELLS_WIDE and kx <= 255 and ky <= 255 and S >= MIN_STRATA and wide_route_enabled()
    if (kx * ky > MAX_CELLS and not wide) or kx > 255 or ky > 255 or S < MIN_STRATA:
        log_throttle(
            logger, "cmi_null_strata_gpu_declined", logging.INFO,
            "per-stratum null CMI declined (kx=%d, ky=%d, strata=%d; needs kx*ky<=%d, codes<=255, strata>=%d); the dense route runs for this call", kx, ky, S, MAX_CELLS, MIN_STRATA,
        )
        return None
    try:
        # run starts from the stratum sizes: no host sync (the number of strata is known); built once per stratum layout
        srank, starts = _strata_runs(cp, z_rank, S)
        xs8 = shuffled_sorted.astype(cp.uint8, copy=False)  # the narrow shuffle is bytes already
        ys8 = y_sorted.astype(cp.uint8, copy=False)
        use_rows = (n >= LONG_STRATUM_ROWS * S) if variant is None else (variant == "rows")
        rk = srank if use_rows else None
        if wide:  # a table too wide for a private histogram: sorted keys per short stratum, a shared histogram per long one
            from ._cmi_null_strata_wide_gpu import wide_joint_entropy

            h_xyz, k_xyz = wide_joint_entropy(cp, xs8, ys8, starts, kx, ky, _entropy_table(cp, n))
        else:
            h_xyz, k_xyz = strata_joint_entropy(cp, xs8, ys8, starts, kx, ky, rk)
        # A shuffle inside the strata keeps the (x, z) joint, so any shuffled row gives it: the first row is bytes already (the cast of x_sorted and an all-zero y are gone)
        if _THREADS * ((int(kx) | 1) * 4 + 12) <= _PRIVATE_SMEM_BYTES:  # the dynamic histograms plus the static double and int reduction arrays
            hxz_part, kxz_part = strata_joint_partials(cp, xs8[:1], None, starts, kx, 1, rk)
        else:  # 128 private x histograms do not fit a block's shared memory (kx above 93): the wide kernels count the (x, z) joint, its totals are the one partial
            from ._cmi_null_strata_wide_gpu import wide_joint_entropy

            h1, k1 = wide_joint_entropy(cp, xs8[:1], None, starts, kx, 1, _entropy_table(cp, n))
            hxz_part, kxz_part = h1.reshape(1, 1), k1.astype(cp.int32).reshape(1, 1)
        return strata_cmi_from_partials(cp, hxz_part, kxz_part, h_xyz, k_xyz, h_zy, float(k_z - k_yz), 1.0 / (2.0 * float(max(1, n))))
    except Exception as exc:
        log_throttle(
            logger, "cmi_null_strata_gpu_failed", logging.WARNING,
            "per-stratum null CMI failed (%s: %s); the dense route runs for this call", type(exc).__name__, exc, exc_info=True,
        )
        return None
