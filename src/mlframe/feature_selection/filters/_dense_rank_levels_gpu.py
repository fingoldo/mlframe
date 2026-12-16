"""The dense rank of every value of a row from its argsort, in one launch: the value changes along the sorted row, their running count and the scatter back to the original positions.

``_bootstrap_rank_mi_tied_gpu.device_dense_ranks`` ran it as a finite reduction, a value-change kernel, a 2-D cumsum, a scatter kernel and a copy of the top ranks per 32-column sub-block (251
sub-blocks in the 100000 x 1000 fit), and ``_mi_greedy_cmi_fe_steps._dense_renumber_device`` as a run-start kernel, a cumsum and a scatter (190 calls). Here every block takes a tile of 2048
sorted positions of one row by ticket, counts its value changes with warp ballots, finds the count of the tiles before it by a decoupled look-back (each tile publishes its own count at once and
its running total when known, so a block waits only on tiles that already run) and writes every rank. The counts are integers, so the ranks equal the chained ones exactly.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from ._raw_module_cache import RawModuleCache

_SRC = r"""
#define THREADS 256
#define ITEMS {ITEMS}  // sorted positions a thread: 4 for many rows (40 registers, occupancy 0.62), 8 for one row (half the look-back chain)
#define WARPS (THREADS / 32)
#define TILE (THREADS * ITEMS)
#define PER_LANE (ITEMS * WARPS / 32)  // ITEMS * WARPS a multiple of 32
#define VALUE_MASK ((1ULL << 62) - 1ULL)

typedef {T} T;
typedef {I} I;
typedef {O} O;

template <typename X> __device__ __forceinline__ bool finite_of(X) { return true; }
template <> __device__ __forceinline__ bool finite_of<float>(float x) { return isfinite(x); }
template <> __device__ __forceinline__ bool finite_of<double>(double x) { return isfinite(x); }

// grid (rows * tiles), block THREADS: v (rows, n) of T, order (rows, n) of I the ascending argsort of every row; out (rows, n): out[r, order[r, j]] = the number of positions 0 < i <= j
// whose sorted value differs from the one before (!=: -0.0 equals +0.0, every NaN differs), the dense rank; count[r] = the last rank + 1, the number of distinct values;
// nonfinite[r] = 1 when a value of row r is not finite. state (rows * tiles), ticket and nonfinite are zeroed by the caller.
extern "C" __global__ void __launch_bounds__(THREADS) dense_rank_levels(const T* __restrict__ v, const I* __restrict__ order, const long long n, const int tiles,
                                                                         unsigned long long* state, unsigned int* ticket, O* __restrict__ out, long long* __restrict__ count,
                                                                         long long* __restrict__ nonfinite) {
    __shared__ unsigned int s_ticket;
    __shared__ int s_warp[ITEMS * WARPS];
    __shared__ long long s_excl;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) s_ticket = atomicAdd(ticket, 1u);  // tiles are taken in ticket order: a tile's predecessors in its row already hold an SM, so the look-back cannot wait on an unscheduled block
    __syncthreads();
    const unsigned int t = s_ticket;
    const long long row = t / (unsigned int)tiles;
    const int tile = (int)(t - (unsigned int)row * (unsigned int)tiles);
    const T* vr = v + row * n;
    const I* orr = order + row * n;
    const long long base = (long long)tile * TILE;
    const unsigned int lane_le = 0xffffffffu >> (31 - lane);
    I idx[ITEMS];
    unsigned int masks[ITEMS];
    bool bad = false;
#pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const long long j = base + (long long)k * THREADS + tid;
        const bool in = j < n;
        I o = 0;
        T x = 0;
        if (in) { o = orr[j]; x = vr[o]; }
        T prev = __shfl_up_sync(0xffffffffu, x, 1);  // the sorted value before: the lane below, or for lane 0 one more gather
        if (lane == 0 && in && j > 0) prev = vr[orr[j - 1]];
        bad |= in && !finite_of(x);
        idx[k] = o;
        masks[k] = __ballot_sync(0xffffffffu, in && j > 0 && x != prev);
        if (lane == 0) s_warp[k * WARPS + warp] = __popc(masks[k]);
    }
    if (__syncthreads_or(bad) && tid == 0) nonfinite[row] = 1;
    if (warp == 0) {  // the exclusive prefix of the ITEMS * WARPS warp counts in sorted order (item-major), PER_LANE consecutive ones a lane
        int vals[PER_LANE];
        int sum = 0;
#pragma unroll
        for (int e = 0; e < PER_LANE; ++e) { vals[e] = s_warp[lane * PER_LANE + e]; sum += vals[e]; }
        int inc = sum;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, inc, d);
            if (lane >= d) inc += u;
        }
        const int total = __shfl_sync(0xffffffffu, inc, 31);
        int run = inc - sum;
#pragma unroll
        for (int e = 0; e < PER_LANE; ++e) { s_warp[lane * PER_LANE + e] = run; run += vals[e]; }
        if (lane == 0) {
            volatile unsigned long long* st = state + row * tiles;
            long long excl = 0;
            if (tile == 0) {
                st[0] = (2ULL << 62) | (unsigned long long)total;
            } else {
                st[tile] = (1ULL << 62) | (unsigned long long)total;  // this tile's own count, published before the look-back so its successors need not wait for it
                for (int p = tile - 1;; --p) {
                    unsigned long long s;
                    do { s = st[p]; } while ((s >> 62) == 0ULL);
                    excl += (long long)(s & VALUE_MASK);
                    if ((s >> 62) == 2ULL) break;  // a running total: nothing before it is needed
                }
                st[tile] = (2ULL << 62) | (unsigned long long)(excl + total);
            }
            s_excl = excl;
        }
    }
    __syncthreads();
    O* outr = out + row * n;
    const long long excl = s_excl;
#pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        const long long j = base + (long long)k * THREADS + tid;
        if (j < n) {
            const long long level = excl + s_warp[k * WARPS + warp] + __popc(masks[k] & lane_le);
            outr[idx[k]] = (O)level;
            if (j == n - 1) count[row] = level + 1;
        }
    }
}
"""

_THREADS = 256
_CTYPES = {
    np.dtype(np.int32): "int",
    np.dtype(np.uint32): "unsigned int",
    np.dtype(np.int64): "long long",
    np.dtype(np.uint64): "unsigned long long",
    np.dtype(np.float32): "float",
    np.dtype(np.float64): "double",  # Intentional float64: double rows are ranked as they are
}
_INDEX_CTYPES = {np.dtype(np.int32): "int", np.dtype(np.int64): "long long"}
_MODULES: dict = {}


def _items_for(rows: int) -> int:
    """Sorted positions a thread: 4 when several rows give parallel look-back chains (1.33 ms against 1.46 for 32 x 100000 float32 rows), 8 for one row, whose single chain the larger tile
    halves (0.142 ms against 0.149 for 100000 int64 keys)."""
    return 8 if rows == 1 else 4


def _module(t: str, i: str, o: str, items: int) -> RawModuleCache:
    """The compiled module for value type ``t``, order type ``i``, rank type ``o`` (CUDA names) and ``items`` sorted positions a thread."""
    key = (t, i, o, items)
    mod = _MODULES.get(key)
    if mod is None:
        mod = _MODULES[key] = RawModuleCache(_SRC.replace("{T}", t).replace("{I}", i).replace("{O}", o).replace("{ITEMS}", str(items)))
    return mod


def kernel(cp: Any, real: Any = np.float32) -> Any:
    """``dense_rank_levels`` for rows of ``real`` ranked through an int64 order into int32 ranks; registry factory."""
    return _module(_CTYPES[np.dtype(real)], "long long", "int", _items_for(2)).get(cp).get_function("dense_rank_levels")


def supports(v: Any, order: Any) -> bool:
    """Whether the fused kernel takes rows of ``v``'s type ranked through ``order``."""
    return np.dtype(v.dtype) in _CTYPES and np.dtype(order.dtype) in _INDEX_CTYPES


def dense_rank_levels(cp: Any, v: Any, order: Any, out: Any, count: Any, nonfinite: Optional[Any] = None) -> None:
    """Write the dense ranks of the rows of ``v`` (``(rows, n)`` C-contiguous) into ``out`` (``(rows, n)`` int32 or int64, C-contiguous) from their argsort ``order``, the number of distinct
    values of every row into ``count`` (int64, rows) and 1 into the zeroed ``nonfinite`` (int64, rows; ``None``: not kept) for a row holding a non-finite value. One memset and one launch.

    Profiled (nvprof and interleaved warm timings, GTX 1050 Ti at 1746 MHz, 51 to 59 C): 32 x 100000 float32 rows 1.33 ms against 4.23 ms for the chained finite reduction, value-change
    kernel, cumsum, scatter and top copy; 100000 int64 keys 0.142 ms against 0.168 ms for the run-start kernel, cumsum and scatter. With 8 items a thread the ranks ran at SM efficiency 99.6
    percent, warp efficiency 98.5 percent, occupancy 0.49 (64 registers), 55 percent memory-dependency stalls on the gather of the values through the order and the scatter of the ranks
    (load efficiency 30 percent, store 13 percent: both scattered by the sort, as in the chained route); no local memory. Forcing 6 or 8 blocks an SM spilled and ran 1.9 to 3.4 times slower."""
    rows, n = (1, int(v.shape[0])) if v.ndim == 1 else (int(v.shape[0]), int(v.shape[1]))
    if rows == 0 or n == 0:
        return
    items = _items_for(rows)
    tiles = -(-n // (_THREADS * items))
    state = cp.zeros(rows * tiles + 1 + (rows if nonfinite is None else 0), dtype=cp.uint64)  # the tile statuses, the ticket counter and the unkept flags: one memset
    if nonfinite is None:
        nonfinite = state[rows * tiles + 1 :].view(cp.int64)
    ker = _module(_CTYPES[np.dtype(v.dtype)], _INDEX_CTYPES[np.dtype(order.dtype)], "int" if out.dtype == cp.int32 else "long long", items).get(cp).get_function("dense_rank_levels")
    ker((rows * tiles,), (_THREADS,), (v, order, np.int64(n), np.int32(tiles), state, state[rows * tiles : rows * tiles + 1].view(cp.uint32), out, count, nonfinite))


def dense_renumber(cp: Any, keys: Any, order: Any) -> "Optional[Tuple[Any, Any]]":
    """``(inv, k)`` of ``_dense_renumber_device`` (``inv`` the int64 0-based value-order dense id of every key, ``k`` the number of distinct keys as a device 0-dim int64) from the argsort
    ``order`` of the 1-D ``keys``; ``None`` for a key or order type the kernel does not take."""
    keys_c = cp.ascontiguousarray(keys)
    order_c = cp.ascontiguousarray(order)
    if keys_c.ndim != 1 or not supports(keys_c, order_c):
        return None
    inv = cp.empty(keys_c.shape, dtype=cp.int64)
    count = cp.empty(1, dtype=cp.int64)
    dense_rank_levels(cp, keys_c, order_c, inv, count)
    return inv, count[0]
