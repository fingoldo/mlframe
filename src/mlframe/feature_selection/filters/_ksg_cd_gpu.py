"""Device twin of ``_ksg_cd_fast._mi_cd_columns``: the Ross continuous-versus-discrete k-NN MI of many one-dimensional columns.

The host kernel walks, for every point of a column sorted by value, outward through the points of its own class to find the k-th neighbour distance ``r`` and then counts the points of
ALL classes strictly closer than ``r``. Here the columns are sorted on the device (one batched argsort), and one thread takes one point of one column: it walks the sorted column
skipping the points of other classes (the neighbours of a point sit next to it, so adjacent threads read adjacent memory), then runs the host's exact widen-then-trim count with the same
comparisons. Only ``sum psi(m)`` depends on the data; ``sum psi(k)`` and ``sum psi(class count)`` are class sums formed on the host. Each block writes its partial sum of ``psi(m)``
and the partials are added in a fixed order, so a run is reproducible; they differ from the host's sequential sum only by floating-point rounding (measured: 7e-12 absolute at 100000 rows).

Rows of classes with a single member are dropped before the sort (the host drops them from the sorted list, which leaves the order of the others unchanged). Columns go to the device in column blocks
that fit the free memory; on any device fault the caller runs the host kernel.

The kernel-tuning cache decides by row count (fallback ``DEVICE_FALLBACK_ROWS``).
"""

from __future__ import annotations

import threading
import logging
import time
from typing import Any, Optional

import numpy as np
from ._device_blocks import run_column_blocks
from ._device_budget import fit_items


from ._device_sort_safe import device_argsort, device_exclusive, device_room

#: Bytes per element the packed-key sort holds beyond the arrays a block keeps: the 64-bit key, the column/row terms of the packing expression and the sort's own scratch (measured: a 100-column block of 100000 rows asked 106 MB more than the kept arrays).
_SORT_TEMP_BYTES = 32
#: Factor for the temporaries beyond the listed arrays that kept the block at a quarter of the room before.
_TEMP_SLACK = 2.0
from ._fe_frame_device_store import upload_block
from ._gpu_resident_select_kernels import _transpose_to_cm
from ._ktc_fallback import host_device_sweep, rows_fallback
from ._kernel_types import render
from ._raw_module_cache import RawModuleCache
from mlframe.utils.log_throttle import log_throttle
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

DEVICE_FALLBACK_ROWS = 20_000
_BLOCKS_PER_COLUMN = 64

_SRC = r"""
#define POS_INF __longlong_as_double(0x7ff0000000000000LL)
// {REAL} is the column type: 64 bits by default (the host kernel works on noised 64-bit columns and the distance comparisons must match it), 32 bits for a column block that is tie-free and finite after the cast (see mi_cd_columns_device); {ACC} is the accumulator type.
// psi(m) of sorted row j of a column: m the rows of every class within the distance r to the k-th nearest row of j's class
__device__ __forceinline__ {ACC} psi_m_of_row(const {REAL}* __restrict__ x, const {CT}* __restrict__ d, const long long nk, const long long j, const int* __restrict__ counts,
                                          const int nn, const {ACC}* __restrict__ psi) {
    const int c = d[j];
    const int cnt = counts[c];
    const int k = min(nn, cnt - 1);
    const {REAL} v = x[j];
    long long lo = j - 1, hi = j + 1;
    {REAL} r = 0.0;
    for (int t = 0; t < k; ++t) {
        while (lo >= 0 && d[lo] != c) --lo;
        while (hi < nk && d[hi] != c) ++hi;
        const {REAL} dl = lo >= 0 ? v - x[lo] : POS_INF;
        const {REAL} dh = hi < nk ? x[hi] - v : POS_INF;
        if (dl <= dh) { r = dl; --lo; } else { r = dh; ++hi; }
    }
    const {REAL} lo_key = v - r, hi_key = v + r;
    long long lo_m = j;
    while (lo_m > 0 && x[lo_m - 1] >= lo_key) --lo_m;
    long long hi_m = j + 1;
    while (hi_m < nk && x[hi_m] <= hi_key) ++hi_m;
    while (lo_m < hi_m && v - x[lo_m] >= r) ++lo_m;
    while (hi_m > lo_m && x[hi_m - 1] - v >= r) --hi_m;
    return psi[hi_m - lo_m];
}

extern "C" __global__ void ksg_psi_m_sums(const {REAL}* __restrict__ xs, const {CT}* __restrict__ ds, const long long nk, const int* __restrict__ counts,
                                          const int nn, const {ACC}* __restrict__ psi, {ACC}* __restrict__ partial) {
    __shared__ {ACC} red[256];
    const int col = blockIdx.y;
    const {REAL}* x = xs + (long long)col * nk;
    const {CT}* d = ds + (long long)col * nk;
    {ACC} acc = 0.0;
    for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x; j < nk; j += (long long)gridDim.x * blockDim.x) {
        acc += psi_m_of_row(x, d, nk, j, counts, nn, psi);
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[(long long)col * gridDim.x + blockIdx.x] = red[0];
}
// ksg_psi_m_sums plus the column's redo flag in the same launch: every block also counts its equal neighbours (x[j] == x[j + 1]) and non-finite values, and the last block of a column to finish
// (a counter per column, reset by that block, so the counters are zeroed once per buffer) sums the column's block partials in block order and writes sums_out[col] = the psi sum and
// flags_out[col] = 1 when the column has more than tie_bound equal neighbours or a non-finite value (0 otherwise): no partial sum, comparison, reduction or flag launch after the kernel
extern "C" __global__ void ksg_psi_m_sums_flagged(const {REAL}* __restrict__ xs, const {CT}* __restrict__ ds, const long long nk, const int* __restrict__ counts,
                                                  const int nn, const {ACC}* __restrict__ psi, {ACC}* partial, long long* tie_partial, unsigned int* done,
                                                  const long long tie_bound, {ACC}* __restrict__ sums_out, {ACC}* __restrict__ flags_out) {
    __shared__ {ACC} red[256];
    __shared__ long long red_ties[256];
    __shared__ bool s_last;
    const int col = blockIdx.y;
    const {REAL}* x = xs + (long long)col * nk;
    const {CT}* d = ds + (long long)col * nk;
    {ACC} acc = 0.0;
    long long ties = 0;
    bool bad = false;
    for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x; j < nk; j += (long long)gridDim.x * blockDim.x) {
        acc += psi_m_of_row(x, d, nk, j, counts, nn, psi);
        const {REAL} v = x[j];
        ties += (j + 1 < nk && x[j + 1] == v);
        bad |= !isfinite(v);
    }
    red[threadIdx.x] = acc;
    const bool any_bad = __syncthreads_or(bad);  // every thread gets the block's verdict: only thread 0 adds the saturating count (256 of them would wrap past 2^64 to 0)
    red_ties[threadIdx.x] = ties + ((any_bad && threadIdx.x == 0) ? (1LL << 50) : 0LL);  // a non-finite value lifts the count past any bound; 64 blocks of it stay far below 2^63
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) { red[threadIdx.x] += red[threadIdx.x + s]; red_ties[threadIdx.x] += red_ties[threadIdx.x + s]; }
        __syncthreads();
    }
    const long long slot = (long long)col * gridDim.x + blockIdx.x;
    if (threadIdx.x == 0) {
        partial[slot] = red[0];
        tie_partial[slot] = red_ties[0];
        __threadfence();  // the partials are visible device-wide before the counter says so
        s_last = atomicAdd(&done[col], 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    const volatile {ACC}* vp = partial + (long long)col * gridDim.x;  // volatile: the other blocks' partials, not a stale cached line
    const volatile long long* vt = tie_partial + (long long)col * gridDim.x;
    red[threadIdx.x] = threadIdx.x < gridDim.x ? vp[threadIdx.x] : 0.0;
    red_ties[threadIdx.x] = threadIdx.x < gridDim.x ? vt[threadIdx.x] : 0LL;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {  // the same fixed tree whatever the finishing order: the sum does not depend on the schedule
        if (threadIdx.x < s) { red[threadIdx.x] += red[threadIdx.x + s]; red_ties[threadIdx.x] += red_ties[threadIdx.x + s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        sums_out[col] = red[0];
        flags_out[col] = red_ties[0] > tie_bound ? 1.0 : 0.0;
        done[col] = 0u;  // ready for the next launch on this buffer
    }
}
// The equal neighbours (x[j] == x[j + 1]) of every column, and a non-finite value as 2^50 of them, added into col_ties[col] (zero on entry; the skip kernel's finishing block zeroes it again): the count
// ksg_psi_m_sums_flagged forms in its own pass, ahead of it, so the psi walks of a column that is redone at 64 bits anyway can be left out.
extern "C" __global__ void ksg_column_ties(const {REAL}* __restrict__ xs, const long long nk, unsigned long long* __restrict__ col_ties) {
    __shared__ unsigned long long red[256];
    const int col = blockIdx.y;
    const {REAL}* x = xs + (long long)col * nk;
    unsigned long long ties = 0;
    bool bad = false;
    for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x; j < nk; j += (long long)gridDim.x * blockDim.x) {
        const {REAL} v = x[j];
        ties += (j + 1 < nk && x[j + 1] == v);
        bad |= !isfinite(v);
    }
    const bool any_bad = __syncthreads_or(bad);
    red[threadIdx.x] = ties + ((any_bad && threadIdx.x == 0) ? (1ULL << 50) : 0ULL);
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0 && red[0]) atomicAdd(&col_ties[col], red[0]);
}
// ksg_psi_m_sums_flagged with the column's tie count taken from ksg_column_ties: a column over tie_bound (or with a non-finite value) gets its flag without its psi walks, which on a column
// of long runs of equal values cost about 2 ms each at 30000 rows and whose sum the caller discards (it scores the column again at 64 bits). Every other column runs the loop
// of ksg_psi_m_sums (no tie or finite test in it: the pre-pass counted them), the same per-block tree and the same finishing block: the same sums. The finishing block zeroes
// col_ties[col] for the next launch.
extern "C" __global__ void ksg_psi_m_sums_flagged_skip(const {REAL}* __restrict__ xs, const {CT}* __restrict__ ds, const long long nk, const int* __restrict__ counts,
                                                       const int nn, const {ACC}* __restrict__ psi, {ACC}* partial, unsigned int* done,
                                                       const long long tie_bound, unsigned long long* col_ties, {ACC}* __restrict__ sums_out, {ACC}* __restrict__ flags_out) {
    __shared__ {ACC} red[256];
    __shared__ bool s_last;
    const int col = blockIdx.y;
    const bool skip = col_ties[col] > (unsigned long long)tie_bound;
    const {REAL}* x = xs + (long long)col * nk;
    const {CT}* d = ds + (long long)col * nk;
    {ACC} acc = 0.0;
    if (!skip) {
        for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x; j < nk; j += (long long)gridDim.x * blockDim.x) {
            acc += psi_m_of_row(x, d, nk, j, counts, nn, psi);
        }
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial[(long long)col * gridDim.x + blockIdx.x] = red[0];
        __threadfence();  // the partial is visible device-wide before the counter says so
        s_last = atomicAdd(&done[col], 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    const volatile {ACC}* vp = partial + (long long)col * gridDim.x;  // volatile: the other blocks' partials, not a stale cached line
    red[threadIdx.x] = threadIdx.x < gridDim.x ? vp[threadIdx.x] : 0.0;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {  // the tree of ksg_psi_m_sums_flagged: the sum does not depend on the finishing order
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        sums_out[col] = red[0];
        flags_out[col] = skip ? 1.0 : 0.0;
        done[col] = 0u;
        col_ties[col] = 0ULL;  // every block read it before it counted in (done): ready for the next launch
    }
}
"""

# {CT} is the type of the class labels of the sorted rows: ``int`` (the original) or ``signed char`` (1 byte per row instead of 4: the neighbour walks compare a label per step, and the labels are the second
# stream the kernel reads; the classes of a screening target are a handful). Both are compiled for both column types; the ``int`` instances are the ones the kernel always had.
_C_TYPES: "dict[np.dtype, str]" = {np.dtype(np.int32): "int", np.dtype(np.int8): "signed char"}
_REAL_TYPES: "tuple[type[np.floating], ...]" = (np.float64, np.float32)  # Intentional float64: both column types are compiled
_MODULES = {
    (np.dtype(real), np.dtype(ct)): RawModuleCache(render(_SRC, real=real).replace("{CT}", c_name))  # Intentional float64: the default column type (see the comment in the kernel); {ACC} is the 64-bit accumulator
    for real in _REAL_TYPES
    for ct, c_name in _C_TYPES.items()
}


def kernel(cp: Any, real: Any = np.float64, classes: Any = np.int32) -> Any:  # Intentional float64: selectable double-precision variant of the kernel (default and environment switch)
    """``ksg_psi_m_sums`` for 64-bit (default) or 32-bit columns and ``int32`` (default) or ``int8`` class labels; compile point of :func:`mi_cd_columns_device` and of the register-pressure registry."""
    module = _MODULES.get((np.dtype(real), np.dtype(classes)))
    if module is None:
        raise ValueError("ksg_psi_m_sums is instantiated for float32 / double-precision columns and int32 / int8 class labels only")
    return module.get(cp).get_function("ksg_psi_m_sums")


def kernel_flagged(cp: Any, real: Any = np.float64, classes: Any = np.int32) -> Any:  # Intentional float64: selectable double-precision variant of the kernel
    """``ksg_psi_m_sums_flagged`` (the sums, their reduction over the column's blocks and the redo flag in one launch) for the column and label types of :func:`kernel`; the default of
    :func:`_block_sums_device`.

    Profiled (nvprof and interleaved warm timings, GTX 1050 Ti at 1733 MHz, 61 to 73 C, 100 float32 columns x 100000 kept rows, int8 labels): 22.8 ms against 23.7 ms for the original kernel,
    the partial-sum reduction and the seven-launch flag chain; sums within 1.3e-16 relative, identical flags. Occupancy 0.997, SM efficiency 99.9 percent, IPC 2.13 (2.20 for the original),
    warp execution efficiency 40 percent and 44 percent memory-dependency stalls from the class-dependent neighbour walks, as in the original kernel."""
    module = _MODULES.get((np.dtype(real), np.dtype(classes)))
    if module is None:
        raise ValueError("ksg_psi_m_sums_flagged is instantiated for float32 / double-precision columns and int32 / int8 class labels only")
    return module.get(cp).get_function("ksg_psi_m_sums_flagged")


def kernel_flagged_small_classes(cp: Any, real: Any = np.float64) -> Any:  # Intentional float64: selectable double-precision variant of the kernel
    """The ``int8``-label instance of :func:`kernel_flagged` (the default labels of a screening target; a factory of its own for the register-pressure registry)."""
    return kernel_flagged(cp, real, np.int8)


def kernel_column_ties(cp: Any, real: Any = np.float32, classes: Any = np.int32) -> Any:
    """``ksg_column_ties`` (the equal neighbours and the non-finite verdict of every sorted column, added into the scratch's per-column counters) for the column type ``real``; registry factory."""
    module = _MODULES.get((np.dtype(real), np.dtype(classes)))
    if module is None:
        raise ValueError("ksg_column_ties is instantiated for float32 / double-precision columns only")
    return module.get(cp).get_function("ksg_column_ties")


def kernel_flagged_skip(cp: Any, real: Any = np.float32, classes: Any = np.int32) -> Any:
    """``ksg_psi_m_sums_flagged_skip``: :func:`kernel_flagged` that leaves out the psi walks of a column :func:`kernel_column_ties` already found over the tie bound (its sum is 0, its flag 1;
    the callers score every flagged float32 column again in double precision and drop the float32 sum). The default of :func:`_block_sums_device` for float32 blocks; the counts come from
    :func:`kernel_column_ties`, so the walks loop has no tie or finite test of its own.

    GTX 1050 Ti (59 to 81 C, 1683 to 1733 MHz), interleaved medians of a whole ``_block_sums_device`` call, int8 labels, 3 neighbours: 151 x 15000 tie-free 9.32 ms against 9.39 for
    ``ksg_psi_m_sums_flagged``; 151 x 15000 with 45 tied columns 8.23 against 54.54; 115 x 30000 with 34 tied 12.77 against 149.77; every column tied 7.85 against 476.84. Identical flags,
    bit-equal sums of the unflagged columns. nvprof (tie-free 151 x 15000): the skip kernel 4.76 ms like the flagged one, occupancy 0.99, IPC 2.28 (2.23), warp execution efficiency 47
    percent and 35 percent memory-dependency stalls from the class-dependent walks, as before; the pre-pass 0.14 ms, occupancy 0.97, load efficiency 89 percent, 63 GB/s. A first version
    that kept the per-row tie count in the walks loop ran 5.31 ms on the same block.

    Tried and not kept (bit-identical, slower): staging a tile of each column's sorted values and labels in shared memory for the walks: 3.87 ms against 3.49 for a 100 x 15000 block, and
    101 ms against 68 for the tied columns, whose walks leave any tile."""
    module = _MODULES.get((np.dtype(real), np.dtype(classes)))
    if module is None:
        raise ValueError("ksg_psi_m_sums_flagged_skip is instantiated for float32 / double-precision columns and int32 / int8 class labels only")
    return module.get(cp).get_function("ksg_psi_m_sums_flagged_skip")


def kernel_flagged_skip_small_classes(cp: Any, real: Any = np.float32) -> Any:
    """The ``int8``-label instance of :func:`kernel_flagged_skip` (the register-pressure registry compiles one entry per factory)."""
    return kernel_flagged_skip(cp, real, np.int8)


def _tie_skip_on() -> bool:
    """Whether a float32 block counts its columns' ties first and skips the psi walks of the columns it will redo in double precision (default), or runs every column through
    ``ksg_psi_m_sums_flagged`` (``MLFRAME_KSG_TIE_SKIP=0``)."""
    import os

    return os.environ.get("MLFRAME_KSG_TIE_SKIP", "1").strip().lower() not in ("0", "false", "off", "no")


#: Blocks a column of the tie pre-pass: a read of the sorted column and one comparison a row (30000 rows: about 15 rows a thread).
_TIE_BLOCKS_PER_COLUMN = 8


class _SumsScratch:
    """The reusable buffers of :func:`kernel_flagged` for blocks of up to ``width`` columns: the per-block psi sums and tie counts, and the per-column finish counters (zeroed here once; the
    kernel's last block of a column resets its counter)."""

    def __init__(self, cp: Any, width: int) -> None:
        self.partial = cp.empty((width, _BLOCKS_PER_COLUMN), dtype=cp.float64)  # Intentional float64: the double-precision partial sums of the kernel
        self.ties = cp.empty((width, _BLOCKS_PER_COLUMN), dtype=cp.int64)
        self.done = cp.zeros(width, dtype=cp.uint32)
        self.col_ties = cp.zeros(width, dtype=cp.uint64)  # the tie pre-pass adds into it, the skip kernel's finishing block of a column zeroes it again


def kernel_small_classes(cp: Any, real: Any = np.float64) -> Any:  # Intentional float64: selectable double-precision variant of the kernel
    """The ``int8``-label instance of :func:`kernel` (a factory of its own for the register-pressure registry, which compiles one entry per factory)."""
    return kernel(cp, real, np.int8)


def _i8_enabled() -> bool:
    """Whether the class labels of the sorted rows are read as one byte (``MLFRAME_KSG_I8=0`` keeps the four-byte ``int`` labels of the original kernel instance)."""
    import os

    return os.environ.get("MLFRAME_KSG_I8", "1").strip().lower() not in ("0", "false", "off", "no")

_THREADS = 256


def _f32_enabled() -> bool:
    """Whether tie-free, finite column blocks are scored in float32 (``MLFRAME_KSG_F32=0`` turns it off). Float32 halves the upload and the sort of a block; it cannot hold the 1e-10 Kraskov noise, so a column whose
    float32 values contain equal neighbours (or a non-finite value) is scored in double precision instead (see :func:`_block_sums`)."""
    import os

    return os.environ.get("MLFRAME_KSG_F32", "1").strip().lower() not in ("0", "false", "off", "no")


def _tie_pair_bound(n_rows: int) -> int:
    """Largest number of equal neighbours a column may have after the float32 cast and still be scored in float32. A continuous column has about ``1e-8 * n^2`` chance collisions of the 24-bit mantissa (measured:
    rate 1.1e-8 * n at 30000 rows, 0.85e-8 * n at 100000, at most 2 pairs at 5000) which move the MI by about 1e-4; a discretised column has a tie rate of 0.67 to 0.97. The bound is four times the chance level, with a floor of 8.
    """
    return max(8, int(4e-8 * float(n_rows) * float(n_rows)))


def _packed_f32_order(cp: Any, xd: Any) -> Any:
    """``(width, rows)`` int64 row order that sorts every row of the float32 matrix ``xd`` ascending from ONE radix sort (``_device_sort_safe.packed_f32_argsort``: fused key and row-id kernels); ``None`` when the
    three fields do not fit 64 bits (rows beyond 2^22 with 1000 columns), and the caller sorts per column."""
    from ._device_sort_safe import packed_f32_argsort

    return packed_f32_argsort(cp, xd)


def _sorted_values_and_labels(cp: Any, xd: Any, d_dev: Any) -> "tuple[Any, Any] | None":
    """``(xs, ds)``: every row of the float32 block ``xd`` sorted ascending (stable) and the class labels of the sorted rows, both ``(width, rows)``, read in one pass from the sorted packed keys of
    ``_device_sort_safe.packed_f32_sorted_keys``: the value comes back from the key's order-preserving bits and the label from its row id. The unpacked int64 order, the gather of the values by it and the
    gather of the labels (16 ms of a 92 ms call at 1000 x 15000) are not made: 92 -> 80 ms, 362 -> 312 ms at 2000 x 30000, the same sums. A ``-0.0`` comes back as ``0.0``, which every comparison and difference of
    the kernel reads alike, and a subnormal as ``0.0`` (the key packs it so; the columns are scaled to unit spread before the sort). ``None`` when the key
    fields do not fit 64 bits (the caller sorts as before)."""
    from ._device_sort_safe import packed_f32_sorted_keys

    got = packed_f32_sorted_keys(cp, xd)
    if got is None:
        return None
    keys, row_bits = got
    width, rows = int(xd.shape[0]), int(xd.shape[1])
    xs = cp.empty((width, rows), dtype=cp.float32)
    ds = cp.empty((width, rows), dtype=d_dev.dtype)
    _decode_kernel(cp, d_dev.dtype)(keys.reshape(width, rows), d_dev, np.int32(row_bits), xs, ds)
    return xs, ds


_DECODE_KERNELS: dict = {}
_DECODE_KERNELS_LOCK = threading.Lock()


def _decode_kernel(cp: Any, label_dtype: Any) -> Any:
    """The elementwise kernel of :func:`_sorted_values_and_labels` for labels of ``label_dtype`` (compiled once per cupy module and label type; the lock keeps concurrent fits from building it twice)."""
    key = (cp, np.dtype(label_dtype))
    with _DECODE_KERNELS_LOCK:
        got = _DECODE_KERNELS.get(key)
        if got is None:
            ctype = _C_TYPES[np.dtype(label_dtype)]
            cname = ctype.replace(" ", "_")
            got = _DECODE_KERNELS[key] = cp.ElementwiseKernel(
                "uint64 k, raw L d, int32 row_bits",
                "float32 v, L lab",
                """
                const unsigned int b = (unsigned int)((k >> row_bits) & 0xFFFFFFFFULL);  // the order-preserving bits of mlframe_pack_f32_key
                v = __uint_as_float((b >> 31) ? (b ^ 0x80000000u) : ~b);
                lab = d[(long long)(k & ((1ULL << row_bits) - 1ULL))];
                """,
                "mlframe_ksg_decode_sorted_" + cname,
            )
        return got


def _block_sums(
    cp: Any, host_block: np.ndarray, real: Any, d_dev: Any, counts_dev: Any, psi_dev: Any, n_kept: int, n_neighbors: int, partial_buf: Any, sums_out: Any = None, flags_out: Any = None
) -> "tuple[Any, Any]":
    """``(sum psi(m) per column, columns to redo)`` of one ``(rows, width)`` host block scored with columns of type ``real``: uploaded, transposed on the device, sorted and run through the kernel.

    For float32 the second value is a device boolean per column that is True where the cast column has more equal neighbours than :func:`_tie_pair_bound` or a non-finite entry (the noise that breaks ties is lost in
    float32), and such a column's sum is not valid; for double precision it is ``None``."""
    # one host copy of the block's columns (a plain row-wise copy, none when the block is the whole array), one upload, then the (rows, columns) to (columns, rows) transpose on the device with the coalesced tiled kernel;
    # the host transpose of this block took 180 ms of a 308 ms call at 100 columns x 100000 rows
    xd = _transpose_to_cm(cp.asarray(np.ascontiguousarray(host_block, dtype=real)))
    return _block_sums_device(cp, xd, d_dev, counts_dev, psi_dev, n_kept, n_neighbors, partial_buf, sums_out, flags_out)


def _block_sums_device(
    cp: Any, xd: Any, d_dev: Any, counts_dev: Any, psi_dev: Any, n_kept: int, n_neighbors: int, partial_buf: Any, sums_out: Any = None, flags_out: Any = None
) -> "tuple[Any, Any]":
    """:func:`_block_sums` of the ``(width, rows)`` device block ``xd`` (single or double precision, consumed): sorted per column, then one launch of :func:`kernel_flagged` writes the sums into
    ``sums_out`` and the redo flags (double 0 / 1) into ``flags_out`` (``(width,)`` double each; ``None``: the two halves of one new buffer); ``partial_buf`` is a :class:`_SumsScratch`.

    The flags were a comparison, a sum, a bound test, a finite test, its reduction, a negation and an or after the kernel, and the sums a reduction of the block partials: 210 blocks of the
    100000 x 1000 fit spent about 1700 launches on them."""
    sorted_pair = _sorted_values_and_labels(cp, xd, d_dev) if xd.dtype == np.float32 else None
    if sorted_pair is not None:
        xs, ds = sorted_pair
    else:
        order = _packed_f32_order(cp, xd) if xd.dtype == np.float32 else None
        if order is None:
            order = device_argsort(xd, axis=1)
        xs = cp.take_along_axis(xd, order, axis=1)  # already C-contiguous (checked directly); the extra ascontiguousarray was a redundant copy
        ds = d_dev[order]
        del order
    del xd
    width = xs.shape[0]
    if sums_out is None or flags_out is None:
        both = cp.empty(2 * width, dtype=cp.float64)  # Intentional float64: the double sums and the flags they carry
        sums_out, flags_out = both[:width], both[width:]
    bound = np.int64(_tie_pair_bound(n_kept))
    if xs.dtype == np.float32 and _tie_skip_on():
        # the tie count first, so the columns float32 cannot hold (redone in double precision by every caller) skip their psi walks: about 2 ms a tied column of 30000 rows.
        # A stale counter (a launch refused between the two kernels) can only flag a clean column, which is then redone: never a wrong sum.
        kernel_column_ties(cp, np.float32, d_dev.dtype)(  # launch-ok: _THREADS=256 is the compile-time size of the kernel's `__shared__ red[256]` reduction buffer
            (_TIE_BLOCKS_PER_COLUMN, width), (_THREADS,), (xs, np.int64(n_kept), partial_buf.col_ties)
        )
        kernel_flagged_skip(cp, np.float32, d_dev.dtype)(  # launch-ok: _THREADS=256 is the compile-time size of the kernel's `__shared__ double red[256]` reduction buffer, not a tuned size
            (_BLOCKS_PER_COLUMN, width),
            (_THREADS,),
            (xs, ds, np.int64(n_kept), counts_dev, np.int32(n_neighbors), psi_dev, partial_buf.partial, partial_buf.done, bound, partial_buf.col_ties, sums_out, flags_out),
        )
        return sums_out, flags_out
    kernel_flagged(cp, xs.dtype.type, d_dev.dtype)(  # launch-ok: _THREADS=256 is the compile-time size of the kernel's `__shared__ double red[256]` reduction buffer, not a tuned size
        (_BLOCKS_PER_COLUMN, width),
        (_THREADS,),
        (xs, ds, np.int64(n_kept), counts_dev, np.int32(n_neighbors), psi_dev, partial_buf.partial, partial_buf.ties, partial_buf.done, bound, sums_out, flags_out),
    )
    return sums_out, (flags_out if xs.dtype == np.float32 else None)


class _ClassTables:
    """The label-side inputs of one scoring call: which rows stay (classes of one member are dropped), the class sums formed on the host and the device copies of the labels, counts and psi table."""

    def __init__(self, cp: Any, d: np.ndarray, n_classes: int, n_neighbors: int) -> None:
        n = d.shape[0]
        counts = np.bincount(d, minlength=n_classes).astype(np.int64)
        self.keep = counts[d] > 1
        self.n_kept = int(self.keep.sum())
        self.n_neighbors = n_neighbors
        if self.n_kept == 0:
            return
        # psi at integers 1..n via psi(m+1) = psi(m) + 1/m, as the host table
        psi = np.zeros(n + 2)
        psi[1] = -0.5772156649015329
        psi[2:] = psi[1] + np.cumsum(1.0 / np.arange(1, n + 1))
        multi = counts > 1
        k_c = np.minimum(n_neighbors, counts - 1)
        self.sum_k = float((counts[multi] * psi[k_c[multi]]).sum())
        self.sum_cnt = float((counts[multi] * psi[counts[multi]]).sum())
        self.psi = psi
        self.d_dev = cp.asarray(np.ascontiguousarray(d[self.keep], dtype=np.int8 if (_i8_enabled() and int(n_classes) <= 127) else np.int32))
        self.counts_dev = cp.asarray(counts.astype(np.int32))
        self.psi_dev = cp.asarray(psi)

    def mi(self, sum_m: np.ndarray) -> np.ndarray:
        """The MI per column from the per-column sums of psi(m)."""
        return np.asarray(np.maximum(self.psi[self.n_kept] + (self.sum_k - self.sum_cnt - sum_m) / self.n_kept, 0.0), dtype=np.float64)  # Intentional float64: statistic / reference vector in double precision (compared exactly with its host twin)


@device_exclusive
@oom_resilient
def mi_cd_columns_device(X: np.ndarray, d: np.ndarray, n_classes: int, n_neighbors: int) -> Optional[np.ndarray]:
    """Ross MI (nats) per column of the noised, scaled ``X`` (rows, columns) with integer labels ``d``; ``None`` when the device cannot take it (the caller runs the host kernel)."""
    n, n_cols = X.shape
    if n == 0 or n_cols == 0:
        return None
    try:
        import cupy as cp

        t = _ClassTables(cp, d, n_classes, n_neighbors)
        if t.n_kept == 0:
            return np.zeros(n_cols)
        n_kept, keep, d_dev, counts_dev, psi_dev = t.n_kept, t.keep, t.d_dev, t.counts_dev, t.psi_dev
        f32 = _f32_enabled()
        free = device_room(cp)
        per_col = n_kept * (8 + 8 + 8 + 8 + 4 + _SORT_TEMP_BYTES)  # row-major upload, transposed values, sort order, sorted values, sorted labels, and the packed-key sort's temporaries
        block = fit_items(free, per_col, n_cols, slack=_TEMP_SLACK)
        X_kept = X if n_kept == n else X[keep]
        partial_buf = _SumsScratch(cp, block)  # one reusable set of kernel buffers for every chunk, not one per chunk
        # Intentional float64: the redo flags of every column, then the resident accumulator of the statistic, in double precision; one D2H after the loop instead of one per chunk
        flags_and_sums = cp.zeros(2 * n_cols, dtype=cp.float64)
        pending_redo: list = []  # (first column, width) of the float32 blocks, whose flags are read once after the loop, not once per block
        def block_work(c0: int, c1: int) -> None:
            """Score the columns ``c0:c1`` into the resident sums; a block that runs out of device memory is retried by ``run_column_blocks`` at half the width instead of leaving the columns to the host kernel."""
            host_block = X_kept[:, c0:c1]
            width = host_block.shape[1]
            _sums, redo = _block_sums(
                # Intentional float64: the double-precision fallback runs when float32 cannot hold the column (the f32 path is the default)
                cp, host_block, np.float32 if f32 else np.float64, d_dev, counts_dev, psi_dev, n_kept, n_neighbors, partial_buf,
                sums_out=flags_and_sums[n_cols + c0 : n_cols + c0 + width], flags_out=flags_and_sums[c0 : c0 + width],
            )  # the kernel writes the block's sums and flags in place
            if redo is not None:
                pending_redo.append((c0, width))

        run_column_blocks(cp, n_cols, block, block_work)
        pending_redo.sort(key=lambda item: item[0])  # a retried block lands after later ones; the flags are read in column order
        # one read of the redo flags of every block and of the sums of the float32 pass; a column float32 cannot hold is scored again in double precision and its sum replaces the float32 one
        flat = cp.asnumpy(flags_and_sums)
        sum_m = np.array(flat[n_cols:], dtype=np.float64)  # Intentional float64: the statistic of the float32 pass, patched below
        redone: list = []  # (positions in sum_m, device sums of the double-precision pass): read together after the loop, one transfer for every block that has redo columns
        for c0, width in pending_redo:
            redo_idx = np.flatnonzero(flat[c0 : c0 + width] > 0.5)
            if redo_idx.size:
                # Intentional float64: the redo of the columns float32 cannot hold, in double precision
                sums64, _ = _block_sums(cp, X_kept[:, c0 : c0 + width][:, redo_idx], np.float64, d_dev, counts_dev, psi_dev, n_kept, n_neighbors, partial_buf)
                redone.append((c0 + redo_idx, sums64))
        if redone:
            patch = cp.asnumpy(cp.concatenate([s64 for _i, s64 in redone])) if len(redone) > 1 else cp.asnumpy(redone[0][1])
            at = 0
            for idx, _s64 in redone:
                sum_m[idx] = patch[at : at + idx.size]
                at += idx.size
        return t.mi(sum_m)
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "ksg_cd_gpu.failed", logging.WARNING, "device KSG MI failed (%s: %s); the host kernel scores the columns", type(exc).__name__, exc)
        return None


def _prepare_block_fused(cp: Any, xd: Any, draw_dev: Any, keep_idx: Any) -> Any:
    """:func:`_prepare_block_device` in one launch (:func:`_ksg_prepare_gpu.prepare_block`), equal to it up to the order of its sums; the cupy chain for a block the kernel declines."""
    from ._ksg_prepare_gpu import prepare_block

    out = prepare_block(cp, xd, draw_dev, keep_idx)
    return out if out is not None else _prepare_block_device(cp, xd, draw_dev, keep_idx)


def _prepare_block_device(cp: Any, xd: Any, draw_dev: Any, keep_idx: Any) -> Any:
    """The ``(width, rows)`` double-precision block of the columns of ``xd`` scaled to unit population std (a constant column by 1) with the Kraskov noise ``1e-10 * max(1, mean|x|) * draw`` added, then restricted to the
    kept rows: the arithmetic of ``_ksg_cd_fast._prepare_columns`` on the device (the sums run as device reductions, so a value differs from the host's sequential one by rounding, far below the 1e-10 noise).
    """
    x = xd.astype(cp.float64)  # Intentional float64: the scaled columns and noise are double precision, as sklearn does; a float32 column widens exactly
    mean = x.mean(axis=1, keepdims=True)
    # cp.square is one multiply per element (the host's d * d, correctly rounded); ``** 2`` ran the device double pow, the largest double elementwise kernel of a 100000 x 1000 fit (0.75 s)
    std = cp.sqrt(cp.square(x - mean).mean(axis=1, keepdims=True))
    std = cp.where(std == 0.0, 1.0, std)
    x /= std
    scale = 1e-10 * cp.maximum(1.0, cp.abs(x).mean(axis=1, keepdims=True))
    x += scale * draw_dev[None, :]
    return x if keep_idx is None else x[:, keep_idx]


def mi_cd_columns_device_raw(X: np.ndarray, draw: np.ndarray, d: np.ndarray, n_classes: int, n_neighbors: int, device_cm: Any = None) -> Optional[np.ndarray]:
    """:func:`_mi_cd_columns_device_raw_once` retried once after the pools' idle blocks are released when its set-up allocations (the class tables, the noise, the partial-sum buffer) ran out of device memory: that
    failure is raised before the column blocks start, where ``run_column_blocks`` cannot halve a block, and sent the whole column set to the host kernel."""
    import cupy as cp

    from ._device_sort_safe import _current_pool

    def attempt() -> "tuple[bool, Optional[np.ndarray]]":
        """``(done, result)``: ``done`` is False when the set-up ran out of device memory, after the pools' idle blocks are released."""
        try:
            return True, _mi_cd_columns_device_raw_once(X, draw, d, n_classes, n_neighbors, device_cm, raise_oom=True)
        except cp.cuda.memory.OutOfMemoryError:
            for pool in (_current_pool(cp), cp.get_default_memory_pool()):
                if pool is not None:
                    pool.free_all_blocks()
            return False, None

    for wait in (0.0, 0.2, 0.8):
        done, res = attempt()
        if done:
            return res
        time.sleep(wait)  # a concurrent stage that holds the pool may release it within this time
    return _mi_cd_columns_device_raw_once(X, draw, d, n_classes, n_neighbors, device_cm)


@device_exclusive
def _mi_cd_columns_device_raw_once(X: np.ndarray, draw: np.ndarray, d: np.ndarray, n_classes: int, n_neighbors: int, device_cm: Any = None, raise_oom: bool = False) -> Optional[np.ndarray]:
    """:func:`mi_cd_columns_device` of the columns of ``X`` (rows, columns; single or double precision, finite) after the scaling and noise of ``_prepare_columns``, which run on the device: the columns cross the bus once in
    their own type (no double-precision host copy, none re-uploaded for the columns float32 cannot hold: those are scored from the double block still resident). ``None`` when the device cannot take it.

    ``device_cm``: the same columns already on the device as a ``(columns, rows)`` array of the type of ``X`` (the caller uploaded and transposed them for other scorers); its rows are read as they are and nothing crosses the bus.
    """
    n, n_cols = X.shape
    if n == 0 or n_cols == 0:
        return None
    try:
        import cupy as cp

        t = _ClassTables(cp, d, n_classes, n_neighbors)
        if t.n_kept == 0:
            return np.zeros(n_cols)
        f32 = _f32_enabled()
        per_col = n * (np.dtype(X.dtype).itemsize + 8 + 8 + 8 + 8 + 8 + 4 + _SORT_TEMP_BYTES)  # upload, transposed values, double copy and its temporaries, sort order, sorted values, sorted labels, sort temporaries
        block = fit_items(device_room(cp), per_col, n_cols, slack=_TEMP_SLACK)
        draw_dev = cp.asarray(np.ascontiguousarray(draw, dtype=np.float64))  # Intentional float64: the noise is drawn in double precision
        keep_idx = None if t.n_kept == n else cp.asarray(np.flatnonzero(t.keep))
        partial_buf = _SumsScratch(cp, block)
        sum_m = np.empty(n_cols, dtype=np.float64)  # Intentional float64: the statistic of the blocks
        def block_work(c0: int, c1: int) -> None:
            """Score the columns ``c0:c1`` into ``sum_m``; a block that runs out of device memory is retried by ``run_column_blocks`` at half the width, with the pools released, instead of leaving the whole column set to the host kernel."""
            xd = device_cm[c0:c1] if device_cm is not None else _transpose_to_cm(upload_block(cp, X, c0, c1))  # the frame store's columns when X is a registered frame matrix
            x64 = _prepare_block_fused(cp, xd, draw_dev, keep_idx)
            del xd
            width = x64.shape[0]
            if not f32:
                sums, _ = _block_sums_device(cp, x64, t.d_dev, t.counts_dev, t.psi_dev, t.n_kept, n_neighbors, partial_buf)
                sum_m[c0 : c0 + width] = cp.asnumpy(sums)
                return
            both_dev = cp.empty(2 * width, dtype=cp.float64)  # Intentional float64: the sums, then the flags: one transfer for the block
            _block_sums_device(cp, x64.astype(cp.float32), t.d_dev, t.counts_dev, t.psi_dev, t.n_kept, n_neighbors, partial_buf, both_dev[:width], both_dev[width:])
            both = cp.asnumpy(both_dev)
            sum_m[c0 : c0 + width] = both[:width]
            redo_idx = np.flatnonzero(both[width:] > 0.5)
            if redo_idx.size:
                sums64, _ = _block_sums_device(cp, x64[cp.asarray(redo_idx)], t.d_dev, t.counts_dev, t.psi_dev, t.n_kept, n_neighbors, partial_buf)
                sum_m[c0 + redo_idx] = cp.asnumpy(sums64)

        run_column_blocks(cp, n_cols, block, block_work)
        return t.mi(sum_m)
    except Exception as exc:
        if raise_oom and type(exc).__name__ == "OutOfMemoryError":
            raise
        log_throttle(logger, "ksg_cd_gpu.raw_failed", logging.WARNING, "device KSG MI of the raw columns failed (%s: %s); the host kernel scores the columns", type(exc).__name__, exc)
        return None


def _sweep_inputs(dims: dict) -> tuple:
    """A noised 60-column block of ``dims["n_samples"]`` rows with a 3-class label."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    X = rng.standard_normal((n, 60))
    d = rng.integers(0, 3, n).astype(np.int64)
    X[:, :10] += d[:, None] * 0.5
    return (X, d)


def _host(X: np.ndarray, d: np.ndarray) -> np.ndarray:
    """The host kernel's MI per column."""
    from ._ksg_cd_fast import _mi_cd_columns

    return np.asarray(_mi_cd_columns(np.ascontiguousarray(X), d, int(d.max()) + 1, 3))


def _device(X: np.ndarray, d: np.ndarray) -> np.ndarray:
    """The device kernel's MI per column; a failed launch raises so the sweep does not record a host fallback as a device time."""
    out = mi_cd_columns_device(X, d, int(d.max()) + 1, 3)
    if out is None:
        raise RuntimeError("device KSG unavailable")
    return out


_run_sweep = host_device_sweep(__name__, _host, _device, repeats=3, rtol=1e-3, atol=5e-4)  # the sweep block is tie-free, so the device runs float32 columns: the MI agrees to the rounding of the data (measured 1.3e-4)


_SWEEP_ROWS = [5_000, 30_000, 100_000]
_SALT = 1


_fallback_choice = rows_fallback(__name__)


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    _SPEC: "TunerSpec | None" = kernel_tuner(
        kernel_name="fe_ksg_cd_device",
        variant_fns=(),  # GPU-only cupy path; covered by salt
        tuner=_run_sweep,
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=_fallback_choice,
        gpu_capable=True,
        salt=_SALT,
        cli_label="fe_ksg_cd_device",
    )
except Exception as e:
    logger.warning("kernel_tuner spec build for fe_ksg_cd_device failed: %s", e)
    _SPEC = None


from ._ktc_fallback import ktc_device_chooser as _ktc_device_chooser

use_device = _ktc_device_chooser(__name__, "fe_ksg_cd_device")


__all__ = ["mi_cd_columns_device", "mi_cd_columns_device_raw", "use_device"]
