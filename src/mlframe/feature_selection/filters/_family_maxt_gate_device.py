"""Device-resident family gate: the family-wise permutation test of ``family_pass_batches`` run on the GPU codes, with no host copy of them.

The host gate (``_family_maxt_gate``) reads the family's code matrix on the host: a transposed stack of the batches, the observed MI of every column, the occupied bins of every column for the
chi-square triage, and the column bit sets the null kernel counts against. When the batches are resident device arrays (``LazyHostCodes`` over cupy arrays) every one of those is available on
the device already. This module packs the codes into bin bit sets on the device (the packing kernel of the bit-set noise gate), scores the observed MI and every block of label permutations with
the same popcount kernel (``family_null_bits_v2``), and hands the host orchestration (analytic triage, early-stopping permutation loop) only small vectors: the observed MI and the occupied
bins of every column, and the null maxima of each block. The decisions are the host gate's: the orchestration is the same code, only the arrays come from the device.

``family_pass_batches_device`` returns ``None`` whenever the device path does not apply (a batch that is not a device array, more bins or classes than the bit-set kernels hold, bit sets that
would not fit the card), and the caller then runs the host gate.
"""

from __future__ import annotations

import logging
import threading
from . import _fe_execution_log as _xlog
from typing import Any, Callable, Optional, Sequence

import numpy as np

from pyutilz.performance.gpu_hw_launch import block_size_for
from mlframe.utils.log_throttle import log_throttle

from ._device_sort_safe import device_room
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)


class _NotApplicableError(Exception):
    """The family cannot be scored by the bit-set kernels on this device."""


class _TooBigError(_NotApplicableError):
    """The bit sets of the whole family do not fit the card at once; the family is scored in column blocks (:class:`_ChunkedFamily`)."""


def _device_codes(batches: Sequence[Any]) -> "Optional[list]":
    """The device array behind every batch (a ``LazyHostCodes``), or ``None`` when any batch is a plain host array."""
    out = []
    for b in batches:
        dev = getattr(b, "dev", None)
        if dev is None or type(dev).__module__.split(".", 1)[0] != "cupy" or getattr(dev, "ndim", 0) != 2:
            return None
        out.append(dev)
    return out


#: The share of the room the calling stage can still allocate that the uploaded host codes of one family may take (the bit sets and the kernels' tables are built from them on the card).
_UPLOAD_ROOM_SHARE = 0.25

_PX_STATS: dict = {}
_PX_STATS_LOCK = threading.Lock()


def _px_stats_kernel(cp: Any) -> Any:
    """``ca[c] = sum_j table[px[c, j]]`` and ``occ[c] = #{j: px[c, j] > 0}`` of every row of the ``(k, cap)`` level counts in one launch (a gather, two sums, a comparison, a join and a
    cast before); the row is added left to right."""
    with _PX_STATS_LOCK:
        fn = _PX_STATS.get("px")
        if fn is None:
            fn = _PX_STATS["px"] = cp.ElementwiseKernel(
                "raw int64 px, raw T table, int32 cap",
                "T ca, int16 occ",
                "T s = 0; int o = 0; const long long base = (long long)i * cap; for (int j = 0; j < cap; ++j) { const long long v = px[base + j]; s += table[v]; o += v > 0; } ca = s; occ = (short)o;",
                "mlframe_px_stats",
            )
        return fn


#: One warp per row of the level counts: the lanes read the row coalesced and fold their partial sums with shuffles.
_PX_STATS_WARP_SRC = r"""
extern "C" __global__ void __launch_bounds__(256)
px_stats_warp(const long long* __restrict__ px, const {REAL}* __restrict__ table, const int k, const int cap,
              {REAL}* __restrict__ ca, short* __restrict__ occ)
{
    const int lane = threadIdx.x & 31;
    const long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= k) return;
    const long long* r = px + row * (long long)cap;
    {REAL} s = 0;
    int o = 0;
    for (int j = lane; j < cap; j += 32) {
        const long long v = __ldg(r + j);
        s += __ldg(table + v);
        o += v > 0;
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, d);
        o += __shfl_down_sync(0xffffffffu, o, d);
    }
    if (lane == 0) {
        ca[row] = s;
        occ[row] = (short)o;
    }
}
"""

_PX_STATS_THREADS = 256


def kernel_px_stats_warp(cp: Any, real: Any) -> Any:
    """The ``px_stats_warp`` kernel of value type ``real``: the same ``ca`` / ``occ`` as ``_px_stats_kernel`` with a warp per row, its lanes reading the row coalesced and
    the partial sums folded by shuffles (the row's terms are added in a different order, so ``ca`` agrees to rounding)."""
    from ._kernel_types import render

    key = ("warp", np.dtype(real).str)
    with _PX_STATS_LOCK:
        fn = _PX_STATS.get(key)
        if fn is None:
            fn = _PX_STATS[key] = cp.RawModule(code=render(_PX_STATS_WARP_SRC, real=real)).get_function("px_stats_warp")
        return fn


def _px_stats_warp_on() -> bool:
    """Whether the level statistics run on the warp-per-row kernel (default) or the kept thread-per-row elementwise kernel (``MLFRAME_PX_STATS_WARP=0``)."""
    import os

    return os.environ.get("MLFRAME_PX_STATS_WARP", "1").strip().lower() not in ("0", "false", "off", "no")


def px_stats(cp: Any, px: Any, table: Any, ca: Any, occ: Any) -> None:
    """Write ``ca[c] = sum_j table[px[c, j]]`` and ``occ[c] = #{j: px[c, j] > 0}`` of the C-contiguous int64 ``(k, cap)`` level counts ``px`` in one launch (warp per row).

    GTX 1050 Ti, k=1000, cap=64, float32 table (58 C, 1746 MHz): 5.5 us on the card, occupancy 0.89, IPC 1.01, load efficiency 42% (the table reads are a gather);
    the thread-per-row ``_px_stats_kernel`` took 15.6 us at occupancy 0.09, IPC 0.16, load efficiency 22%. Either call costs about 30 us of host launch, and the
    gather, sums, comparison and cast it replaces took 290 us.
    """
    k, cap = int(px.shape[0]), int(px.shape[1])
    if k == 0:
        return
    ker = kernel_px_stats_warp(cp, table.dtype)
    threads = block_size_for(ker, max_width=_PX_STATS_THREADS, work_items=k * 32)  # a warp a row: any warp multiple up to the launch bound
    grid = (k * 32 + threads - 1) // threads
    ker((grid,), (threads,), (px, table, np.int32(k), np.int32(cap), ca, occ))


def _upload_limit_bytes(cp: Any) -> int:
    """Bytes of host codes the device gate uploads for one family: ``_UPLOAD_ROOM_SHARE`` of the room of the calling stage's pool; a larger family keeps the host gate (its streamed path bounds host memory)."""

    return int(_UPLOAD_ROOM_SHARE * device_room(cp))


def _uploaded_host_family(batches: Sequence[Any]) -> "Optional[tuple[list, list]]":
    """``([device matrix], widths)`` of a family of plain host integer code matrices, uploaded as one stacked device array; ``None`` when a batch is not a 2-D integer host
    array of the code types the bit-set pack reads, the rows differ, the family is above ``_upload_limit_bytes`` (a share of the free room), no device is usable, or ``MLFRAME_FAMILY_GATE_UPLOAD=0``.
    """
    try:
        from ._batch_mi_noise_gate_bits import _C_TYPES
        from ._gpu_policy import cuda_available_for_run

        import os

        if not batches or not cuda_available_for_run() or os.environ.get("MLFRAME_FAMILY_GATE_UPLOAD", "1").strip().lower() in ("0", "false", "off", "no"):
            return None
        mats = []
        for b in batches:
            if type(b).__module__.split(".", 1)[0] != "numpy" or getattr(b, "ndim", 0) != 2 or b.dtype not in _C_TYPES:
                return None
            mats.append(b)
        if len({int(m.shape[0]) for m in mats}) != 1:
            return None
        import cupy as cp

        total, limit = sum(int(m.nbytes) for m in mats), _upload_limit_bytes(cp)
        if total > limit:
            log_throttle(logger, "family_gate.upload_over_room", logging.WARNING, "device family gate not used: %d MB of codes exceed the %d MB of free device room it may take; the host gate runs", total >> 20, limit >> 20)
            return None

        dtype = np.result_type(*[m.dtype for m in mats])
        if dtype not in _C_TYPES:
            return None
        # the family is built column-major (one row per code column: each batch's columns are contiguous copies) and transposed on the device: concatenating ~1200 (n, 1) columns
        # along axis 1 wrote one byte at a stride of the family width (35 ms a call at 10000 rows, against 10 ms for this)
        widths = [int(m.shape[1]) for m in mats]
        rows = np.empty((sum(widths), int(mats[0].shape[0])), dtype=dtype)
        at = 0
        for m, w in zip(mats, widths):
            rows[at : at + w] = m.T
            at += w
        return [cp.ascontiguousarray(cp.asarray(rows).T)], widths
    except Exception as exc:  # no device or an upload failure: the host gate answers
        log_throttle(logger, "family_gate_upload_failed", logging.WARNING, "family gate: the host codes could not be uploaded (%s: %s); the host gate runs", type(exc).__name__, exc)
        return None


def _merged_device_codes(batches: Sequence[Any]) -> "Optional[tuple[list, list]]":
    """``(parts, widths)`` of a family made only of lazy columns of resident chunks: every run of consecutive columns of one chunk is ONE slice of its device matrix, cut by index arithmetic (no per-column
    view is made or inspected). ``None`` when a batch is not such a column or a chunk has no device copy."""
    from ._feature_engineering_pairs._pairs_chunk_codes import LazyCodeColumn

    runs: list = []
    for b in batches:
        if not isinstance(b, LazyCodeColumn):
            return None
        dev = b.chunk._dev
        if dev is None or type(dev).__module__.split(".", 1)[0] != "cupy" or getattr(dev, "ndim", 0) != 2:
            return None
        if runs and runs[-1][0] is dev and runs[-1][2] == b.j:
            runs[-1][2] += 1
        else:
            runs.append([dev, b.j, b.j + 1])
    return [d[:, j0:j1] for d, j0, j1 in runs], [1] * len(batches)


def _merge_adjacent_views(cp: Any, devs: "list") -> "list":
    """``devs`` with every run of column views that sit side by side in one device buffer (equal row stride and column stride, each starting where the previous one ends) replaced by one view of the run.

    A pair family arrives as one ``(n, 1)`` view per candidate, thousands of them, cut from a few chunk matrices; the family kernels build one table entry per part and the gather launches one
    pointer per part, so a run of ``w`` views is read as one part of width ``w``. The columns keep their order, so positions in the concatenation are unchanged.
    """
    out: list = []
    for d in devs:
        if out:
            a = out[-1]
            if (
                a.dtype == d.dtype
                and a.shape[0] == d.shape[0]
                and a.strides == d.strides
                and d.data.ptr == a.data.ptr + a.shape[1] * a.strides[1]
                and a.strides[1] == a.dtype.itemsize
            ):
                out[-1] = cp.ndarray((int(a.shape[0]), int(a.shape[1] + d.shape[1])), dtype=a.dtype, memptr=a.data, strides=a.strides)
                continue
        out.append(d)
    return out


def _observed_from_noise_gate(batches: Sequence[Any], y: np.ndarray) -> "Optional[np.ndarray]":
    """The observed MI of every one-column batch as the noise gate already computed it for the chunk the columns come from, or ``None`` (every column must be a lazy column of a chunk whose
    resident codes the noise gate scored against these labels). The same kernel produced the numbers, so they are the values ``_FamilyOnDevice.observed`` would compute and copy.
    """
    try:
        from ._batch_mi_noise_gate_bits import labels_key, recall_observed
        from ._feature_engineering_pairs._pairs_chunk_codes import LazyCodeColumn

        if not all(
            isinstance(b, LazyCodeColumn) for b in batches
        ):  # an isinstance test: ``getattr`` on a ``LazyHostCodes`` batch would copy the whole array to the host
            return None
        key = labels_key(y)
        by_chunk: dict = {}
        out = np.empty(len(batches), dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
        for i, b in enumerate(batches):
            dev, j = b.chunk._dev, b.j
            if dev is None:
                return None
            vec = by_chunk.get(id(dev))
            if vec is None:
                vec = recall_observed(dev, key)
                if vec is None or int(vec.shape[0]) != int(dev.shape[1]):
                    return None
                by_chunk[id(dev)] = vec
            out[i] = vec[int(j)]
        return out
    except Exception as exc:
        log_throttle(
            logger,
            "_family_maxt_gate_device.except_65",
            logging.WARNING,
            "the noise gate's observed MI is not usable for the family gate (%s: %s); computing it",
            type(exc).__name__,
            exc,
        )
        return None


#: A family of fewer columns than this is scored as it is: the comparison and the gather launches would cost more than its repeats.
DEDUPE_MIN_COLUMNS = 32
#: The family is replaced by its distinct partitions only when they are at most this share of its columns: a smaller saving does not pay for the gather and the second layout.
DEDUPE_MAX_SHARE = 0.9
#: The (rows, columns) codes held for the comparison must stay under this many bytes (and an eighth of the free device memory).
DEDUPE_MAX_BYTES = 512 << 20


def _distinct_columns_on_device(cp: Any, devs: "list") -> "tuple[Any, np.ndarray] | None":
    """``(compact, inverse)``: the family's columns without the repeats of a partition, as one device matrix ``(n, distinct)``, and for every original column its position in it; ``None`` when too few columns repeat, the family is small or large, or the batches do not suit.

    Monotone transforms of the same operands share their code columns and a decreasing one reverses them (``_family_columns_dedupe``): such a column has the same MI under every label permutation, so
    it can neither raise the null maximum nor add chances to exceed the observed value, and the bit sets, the pack launch and the null kernel run over the distinct partitions only (80 percent of a
    pair family at 100000 rows: the null kernel 1.02 s -> 0.84 s). The comparison is the host one (``unique_columns``) on the family as ``(columns, rows)``; the batches are read in place by two
    one-launch kernels (``_family_columns_gather_cuda``) when their layout allows it, else through ``cp.concatenate``.
    """
    from ._family_columns_dedupe import unique_columns
    from ._family_columns_gather_cuda import gathered_codes, transposed_codes

    k_total = int(sum(int(d.shape[1]) for d in devs))
    if k_total < DEDUPE_MIN_COLUMNS or any(d.dtype != devs[0].dtype for d in devs):
        return None
    n = int(devs[0].shape[0])
    dtype = devs[0].dtype
    if n * k_total * int(dtype.itemsize) > min(DEDUPE_MAX_BYTES, device_room(cp) // 8):
        return None
    layout = _multi_layout(cp, list(devs), n)
    block: Any = None
    if layout is not None:
        columns_first = transposed_codes(cp, list(devs), n)
    else:
        block = devs[0] if len(devs) == 1 else cp.concatenate(devs, axis=1)
        columns_first = cp.ascontiguousarray(block.T)
    from ._family_columns_dedupe_cuda import unique_columns_device

    # compared where the codes are: only the k hashes and flags cross the bus (the host comparison copied the whole (columns, rows) matrix down)
    distinct = unique_columns_device(cp, columns_first)
    if distinct is False:
        distinct = unique_columns(cp.asnumpy(columns_first))
    del columns_first
    if distinct is None:
        return None
    keep, inverse = distinct
    if keep.shape[0] > DEDUPE_MAX_SHARE * k_total:
        return None
    if layout is not None:
        return gathered_codes(cp, list(devs), n, keep), inverse
    return cp.ascontiguousarray(block[:, cp.asarray(keep)]), inverse


def _batch_fits_row_major(d: Any, n: int, item: int) -> bool:
    """True when ``d`` has ``n`` rows, at least one column, a unit column stride and a row stride that is a whole number of ``item``-byte elements."""
    if int(d.shape[0]) != n or int(d.shape[1]) < 1:
        return False
    return int(d.strides[1]) == item and int(d.strides[0]) % item == 0


def _multi_layout(cp: Any, parts: "list", n: int) -> "tuple | None":
    """Device tables for the one-launch kernels over every batch (``pack_bins_multi``, ``colmax_multi``), or ``None`` when the batches do not suit them.

    They need one integer type that the packing module knows, row-major batches with a unit column stride (a column slice of a bigger matrix qualifies: it is read in place, with its row stride) and a row stride that is a whole number of elements. Returns ``(type name, pointers, row strides, first column of each batch, widths)``.
    """
    from ._batch_mi_noise_gate_bits import _C_TYPES

    if not parts or any(d.ndim != 2 or d.dtype != parts[0].dtype or d.dtype not in _C_TYPES for d in parts):
        return None
    item = int(parts[0].dtype.itemsize)
    if not all(_batch_fits_row_major(d, n, item) for d in parts):
        return None
    widths = np.array([int(d.shape[1]) for d in parts], dtype=np.int64)
    bstart = np.concatenate([[0], np.cumsum(widths)]).astype(np.int32)
    ptrs = np.array([int(d.data.ptr) for d in parts], dtype=np.uint64)
    ld = np.array([int(d.strides[0]) // item for d in parts], dtype=np.int64)
    return _C_TYPES[parts[0].dtype], cp.asarray(ptrs), cp.asarray(ld), cp.asarray(bstart), widths


#: words a thread of ``pack_bins_multi_wpt`` packs: the ``WPT`` default of ``_batch_mi_noise_gate_bits._PACK_SRC``
_PACK_WPT = 4


def _pack_wpt_on() -> bool:
    """Whether a family's bit sets are packed by ``pack_bins_multi_wpt`` (``_PACK_WPT`` words a thread, one px atomic a bin a thread; default) or the kept
    ``pack_bins_multi`` (a word a thread, one px atomic a bin a word; ``MLFRAME_PACK_WPT=0``).

    GTX 1050 Ti (66 C, 1746 MHz), 100000 rows, 180 int8 columns in 30 batches, 10 bins: 1495 us a call against 1806 us (2 words 1535, 8 1516, 16 1613, 32 1811);
    atomic transactions 227562 against 909666. Both read at 15% load efficiency (a lane walks the rows of its column): that, not the atomics, bounds the pack.

    Tried and not kept: staging a tile (up to 32 columns of one batch, the rows of a group of words) in shared memory first. Loads reached 95% efficiency, but on
    these 3- to 12-column batches the kernel ran 1939 to 2612 us (stage 4 to 16 KB, 128 or 256 threads, bank-skewed word blocks, four loads in flight): a block
    cannot overlap its load and pack phases, and 64 registers a thread keep occupancy near 0.4.
    """
    import os

    return os.environ.get("MLFRAME_PACK_WPT", "1").strip().lower() not in ("0", "false", "off", "no")


def _colmax_cap_on() -> bool:
    """Whether the level counts of a family and their maximum come from ``colmax_rows_cap`` (rows split over the blocks; default) or from the kept ``colmax_multi`` (a thread a
    column) and a reduction (``MLFRAME_COLMAX_CAP=0``)."""
    import os

    return os.environ.get("MLFRAME_COLMAX_CAP", "1").strip().lower() not in ("0", "false", "off", "no")


def _family_level_counts(cp: Any, parts: "list", layout: Any, n: int, k_total: int, n_y: int) -> "tuple[list, Any, Any]":
    """``(parts, n_x, cap_dev)``: the batches (made contiguous when there is no multi-batch layout), the per-column level counts ``n_x`` (int64, max code + 1) and, from the
    one-launch row-split route, their maximum on the device (``None`` otherwise)."""
    cap_dev = None
    if layout is None:
        parts = [d if d.flags.c_contiguous else cp.ascontiguousarray(d) for d in parts]  # the per-batch kernels read a contiguous matrix
    if layout is not None:
        # one launch scans every column of every batch in place (a launch, a copy and a Python call per batch before: 101545 maxima in a default fit)
        from ._batch_mi_noise_gate_bits import _pack_module as _pm

        _c_type, _ptrs, _ld, _bstart, _widths = layout
        n_x = cp.empty(k_total, dtype=cp.int64)
        if _colmax_cap_on():
            # the level counts and their maximum from one launch (the cap below then needs no reduction of its own)
            from ._column_bounds_gpu import sm_count
            from ._zeroed_workspace import zeroed_workspace

            _mod = _pm(cp, 1, n_y, _c_type)
            cap_dev = cp.empty(1, dtype=cp.int64)
            # row chunks: about 64 blocks an SM over all batches, at least 512 rows a block (100000 x 180 int8 in 30 batches: 4 an SM 1439 us, 16 852 us, 64 750 us)
            _chunks = max(1, min(-(-n // 512), -(-64 * sm_count(cp) // len(parts))))
            _chunk = (-(-n // _chunks) + 3) // 4 * 4  # a multiple of 4 rows: the word reads of a contiguous batch start on a 4-byte boundary
            _ws = zeroed_workspace(cp, "colmax_rows_cap", k_total + 1, np.uint32)
            _grid = (-(-n // _chunk), len(parts))
            _vec = _mod.get_function("colmax_rows_cap_vec")
            _vblk = block_size_for(_vec, work_items=n * k_total)
            _item = int(parts[0].dtype.itemsize)
            if _item <= 2 and all(
                1 <= int(d.shape[1]) <= _vblk and int(d.strides[0]) == int(d.shape[1]) * _item and int(d.strides[1]) == _item and int(d.data.ptr) % 4 == 0 for d in parts
            ):
                # every batch is a contiguous block of 1- or 2-byte codes on a word boundary: read a 4-byte word a lane (3.1x on 30 int8 batches, 1.8x on int16)
                _vec(_grid, (_vblk,), (_ptrs, _bstart, np.int64(n), np.int32(k_total), np.int64(_chunk), n_x, _ws, cap_dev))
            else:
                _colmax = _mod.get_function("colmax_rows_cap")
                _blk = block_size_for(_colmax, work_items=n * k_total)
                _colmax(_grid, (_blk,), (_ptrs, _ld, _bstart, np.int32(len(parts)), np.int64(n), np.int32(k_total), np.int64(_chunk), n_x, _ws, cap_dev))
        else:
            _colmax = _pm(cp, 1, n_y, _c_type).get_function("colmax_multi")
            _blk = block_size_for(_colmax, work_items=k_total)
            _colmax(((k_total + _blk - 1) // _blk,), (_blk,), (_ptrs, _ld, _bstart, np.int32(len(parts)), np.int64(n), np.int32(k_total), n_x))
    else:
        # per-column level counts: one maximum per batch, then ONE widening and ONE increment over the concatenated vector (the per-batch ``+ 1`` and ``astype`` were two more launches per batch);
        # widening before the increment also keeps an int8 maximum of 127 from wrapping to -128
        n_x = cp.concatenate([d.max(axis=0) for d in parts]).astype(cp.int64) + 1 if k_total else cp.zeros(0, dtype=cp.int64)
    return parts, n_x, cap_dev


def _pack_family_group(cp: Any, parts: "list", layout: Any, starts: np.ndarray, cap: int, n_y: int, n: int, words: int, g0: int, g1: int) -> "tuple[Any, Any]":
    """``(bits, px)`` of the family's columns ``g0:g1``: their ``(cap, words, kg)`` bit sets and ``(kg, cap)`` level counts, packed in one launch over every batch (``layout``)
    or a launch per batch it touches."""
    from ._batch_mi_noise_gate_bits import _C_TYPES, _pack_module, pack_tiles

    kg = g1 - g0
    bits = cp.empty((cap, words, kg), dtype=cp.uint64)
    px = cp.zeros((kg, cap), dtype=cp.int64)
    if layout is not None:
        # every batch of the group in ONE launch: the group's columns are the threads, the batch of each found by binary search; 101591 launches of 3 to 10 threads each before
        _wpt = _PACK_WPT if _pack_wpt_on() else 1  # words a thread packs (the bin counts reach px once per WPT words)
        for _b0, _capt in pack_tiles(cap):  # a column of more than PACK_TILE_BINS bins is packed one bin tile per launch
            _pack_multi = _pack_module(cp, cap, n_y, layout[0], _b0, _capt).get_function("pack_bins_multi_wpt" if _wpt > 1 else "pack_bins_multi")
            _bb = block_size_for(_pack_multi, work_items=kg)
            _pack_multi(
                ((kg + _bb - 1) // _bb, -(-words // _wpt)),
                (_bb,),
                (layout[1], layout[2], layout[3], np.int32(len(parts)), np.int64(n), np.int32(words), np.int32(g0), np.int32(kg), bits, px),
            )
    else:
        for codes, p0, p1 in zip(parts, starts[:-1], starts[1:]):
            lo, hi = max(g0, int(p0)), min(g1, int(p1))
            if lo >= hi:
                continue
            width = hi - lo
            for _b0, _capt in pack_tiles(cap):
                pack_bins = _pack_module(cp, cap, n_y, _C_TYPES[codes.dtype], _b0, _capt).get_function("pack_bins")
                bins_block = block_size_for(pack_bins, work_items=width)
                pack_bins(
                    ((width + bins_block - 1) // bins_block, words),
                    (bins_block,),
                    (
                        codes,
                        np.int64(n),
                        np.int32(codes.shape[1]),
                        np.int32(lo - int(p0)),
                        np.int32(width),
                        np.int32(words),
                        np.int32(kg),
                        np.int32(lo - g0),
                        bits,
                        px,
                    ),
                )
    return bits, px


class _FamilyOnDevice:
    """The column bit sets of one family on the device, with the observed-MI and null-maximum evaluations over them."""

    def __init__(self, cp: Any, devs: "list", y: np.ndarray, n_y: int) -> None:
        from ._batch_mi_noise_gate_bits import _BUDGET_CAP_BYTES, _C_TYPES, MAX_BINS
        from ._family_maxt_cuda_bits import null_kernel_applies
        from ._family_maxt_null_v2_njit import xlogx_table

        self.cp, self.y, self.n_y = cp, y, int(n_y)
        n = int(devs[0].shape[0])
        if any(int(d.shape[0]) != n for d in devs):
            raise _NotApplicableError("batches of different length")
        if int(y.shape[0]) != n:
            raise _NotApplicableError("labels and candidate codes differ in length")
        # The batches are packed one by one at a column offset: concatenating them first copied the whole (n, k) code matrix (57 MB a call, 22 ms; 2.4 GB over a default fit) only so that one launch could read it.
        parts = [d if d.dtype in _C_TYPES else d.astype(cp.int64) for d in devs]
        k_total = int(sum(int(d.shape[1]) for d in parts))
        self.n, self.k_total = n, k_total
        layout = _multi_layout(cp, parts, n) if n > 0 and k_total > 0 else None
        parts, n_x, cap_dev = _family_level_counts(cp, parts, layout, n, k_total, self.n_y)
        # The host needs only the largest level count (the bit-set depth): one scalar crosses the bus, not the per-column vector (the same vector was copied once per family).
        cap = (int(cap_dev.get()[0]) if cap_dev is not None else int(n_x.max())) if k_total else 0
        words = (n + 63) // 64
        if n == 0 or k_total == 0 or not 1 <= cap <= MAX_BINS or not null_kernel_applies(cp, self.n_y, words):
            raise _NotApplicableError("shape outside the bit-set kernels")
        free_bytes = device_room(cp)  # the room under this stage's pool, not the device-wide free memory (concurrent stages share the card)
        if cap * words * k_total * 8 > min(_BUDGET_CAP_BYTES, free_bytes // 3):
            raise _TooBigError("bit sets do not fit the card")
        self.cap, self.words = cap, words
        self.n_x = n_x
        table_host = xlogx_table(n)
        self.table = cp.asarray(table_host)
        counts = np.bincount(y, minlength=self.n_y)
        self.py_const = float(table_host[n] - sum(float(table_host[int(c)]) for c in counts))
        group = max(1, int(min(_BUDGET_CAP_BYTES, free_bytes // 4) // (cap * words * 8)))
        self.groups = []
        occ_all = cp.empty(k_total, dtype=cp.int16)  # occupied-level counts are at most MAX_BINS: int16 over the bus
        # One group per ``group`` columns of the whole family, however many device batches they come from: a launch per batch (hundreds of batches of a few columns) made a default fit
        # launch the null kernel and its maximum 1.2 million times; the batches are packed into a group at their column offsets instead.
        starts = np.cumsum([0, *[int(c.shape[1]) for c in parts]])
        for g0 in range(0, k_total, group):
            g1 = min(g0 + group, k_total)
            kg = g1 - g0
            bits, px = _pack_family_group(cp, parts, layout, starts, cap, self.n_y, n, words, g0, g1)
            c_a = cp.empty(kg, dtype=self.table.dtype)
            px_c = cp.ascontiguousarray(px, dtype=cp.int64)
            if _px_stats_warp_on():
                px_stats(cp, px_c, self.table, c_a, occ_all[g0:g1])
            else:
                _px_stats_kernel(cp)(px_c, self.table, np.int32(cap), c_a, occ_all[g0:g1])  # the kept thread-per-row kernel
            self.groups.append((g0, g1, bits, px, c_a))
        self.nx_occ = cp.asnumpy(occ_all).astype(np.int64)

    def _parts(self, cls_host: np.ndarray):
        """The ``(B, kg)`` MI block of every column group against the ``B`` label bit-set rows of ``cls_host``."""
        from ._family_maxt_cuda_bits import family_null_launcher

        cp = self.cp
        b = int(cls_host.shape[0])
        cls = cp.asarray(cls_host)
        const_b = cp.full(b, self.py_const, dtype=self.table.dtype)
        launch = family_null_launcher(cp, self.n_y, self.words, self.table, cls, self.n, self.cap, b)
        widths = [hi - lo for lo, hi, _bits, _px, _c_a in self.groups]
        flat = cp.empty(b * sum(widths), dtype=self.table.dtype)  # one backing buffer; each group's (b, kg) block is a contiguous slice of it
        offsets = np.concatenate([[0], np.cumsum(widths)]).astype(np.int64)
        parts = [flat[b * int(offsets[g]) : b * int(offsets[g + 1])].reshape(b, kg) for g, kg in enumerate(widths)]
        for (lo, hi, bits, px, c_a), part in zip(self.groups, parts):
            launch(bits, self.n_x[lo:hi], c_a, px, const_b, hi - lo, part)
            yield part

    def observed(self) -> np.ndarray:
        """The plug-in MI of every column against the original labels (host double precision)."""
        from ._family_maxt_null_v2_njit import label_bitsets_from_index

        cls = label_bitsets_from_index(self.y, np.arange(self.n, dtype=np.int32)[None, :], self.n_y, self.words)
        cp = self.cp
        from ._batch_mi_noise_gate_bits import crit_scores_to_host

        # carried in the criterion dtype like the noise gate's copy of the same values (one copy serves both), and the null maxima are rounded alike: ties in double stay ties
        return np.concatenate([crit_scores_to_host(cp, p[0]) for p in self._parts(cls)])

    def null_max(self, m: int, rng: np.random.Generator) -> np.ndarray:
        """The next ``m`` null maxima over every column of the family (host double precision), the permutations drawn from ``rng`` exactly as the host gate draws them."""
        from ._family_maxt_gate import _budgeted_perm_block, _permutation_block
        from ._family_maxt_null_v2_njit import label_bitsets_from_index

        out = np.empty(int(m), dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
        block = _budgeted_perm_block(256, self.n)
        cp = self.cp
        for start in range(0, int(m), block):
            mm = min(block, int(m) - start)
            cls = label_bitsets_from_index(self.y, _permutation_block(rng, self.y, mm), self.n_y, self.words)
            best = None
            for part in self._parts(cls):
                top = part.max(axis=1)
                best = top if best is None else cp.maximum(best, top)
            from ._batch_mi_noise_gate_bits import crit_scores_to_host

            out[start : start + mm] = crit_scores_to_host(cp, best)  # rounded like the observed values they are compared with: a tie in double stays a tie
        return out


def _halve_block(block: "list") -> "tuple[list, list]":
    """The column slices of ``block`` cut into two lists of about equal width (a slice that straddles the cut is split)."""
    half = sum(int(d.shape[1]) for d in block) // 2
    head: list = []
    tail: list = []
    seen = 0
    for d in block:
        k = int(d.shape[1])
        take = max(0, min(k, half - seen))
        if take:
            head.append(d[:, :take])
        if take < k:
            tail.append(d[:, take:])
        seen += k
    return head, tail


def _each_fitting(cp: Any, block: "list", y: np.ndarray, n_y: int, fn: Callable[[Any], Any]) -> list:
    """``fn(family)`` for the family of ``block``, in column order; a block whose bit sets no longer fit (the card gave some of its room away since the width was chosen) is scored as two halves,
    each from a fresh family and the same permutation stream, so the answer is the elementwise combination the whole block would give. Each family is dropped before the next is built.
    """
    try:
        fam = _FamilyOnDevice(cp, block, y, n_y)
        try:
            out = [fn(fam)]  # ``fn`` replays a copy of the permutation stream, so a retry after running out of memory draws the same permutations
        finally:
            del fam
        return out
    except (_TooBigError, cp.cuda.memory.OutOfMemoryError) as exc:
        if sum(int(d.shape[1]) for d in block) < 2:
            raise
        if not isinstance(exc, _TooBigError):
            cp.get_default_memory_pool().free_all_blocks()
        log_throttle(logger, "family_gate.block_split", logging.WARNING, "device family gate: a block of %d columns no longer fits the card (%s); scoring it in two halves", sum(int(d.shape[1]) for d in block), type(exc).__name__)
        head, tail = _halve_block(block)
        return _each_fitting(cp, head, y, n_y, fn) + _each_fitting(cp, tail, y, n_y, fn)


class _ChunkedFamily:
    """A family whose bit sets do not fit the card together, scored in blocks of columns: the same observed values and null maxima as one :class:`_FamilyOnDevice`, without the codes leaving the device.

    The null maximum of the family is the maximum over its columns for each permutation, so it is the elementwise maximum of the blocks' null maxima under the same permutations: every block replays
    the permutation stream from the same generator state, and the caller's generator is left where one block left it. A block's bit sets live only while it is scored (they are packed again by
    the next call), so the card holds one block at a time."""

    def __init__(self, cp: Any, devs: "list", y: np.ndarray, n_y: int) -> None:
        from ._batch_mi_noise_gate_bits import _BUDGET_CAP_BYTES

        self.cp, self.y, self.n_y = cp, y, int(n_y)
        self.n = int(devs[0].shape[0])
        words = (self.n + 63) // 64
        cap = int(max(int(cp.concatenate([d.max(axis=0) for d in devs]).max()) + 1, 1))
        free_bytes = device_room(cp)  # the room under this stage's pool, not the device-wide free memory (concurrent stages share the card)
        per_column = cap * words * 8
        width = int(min(_BUDGET_CAP_BYTES, free_bytes // 3) // per_column)
        if width < 1:
            raise _NotApplicableError("one column's bit sets do not fit the card")
        self.blocks: list = []  # lists of device column slices, each at most ``width`` columns
        cur: list = []
        room = width
        for d in devs:
            c0, k = 0, int(d.shape[1])
            while c0 < k:
                take = min(room, k - c0)
                cur.append(d[:, c0 : c0 + take])
                c0 += take
                room -= take
                if room == 0:
                    self.blocks.append(cur)
                    cur, room = [], width
        if cur:
            self.blocks.append(cur)
        observed, occupied = [], []
        for block in self.blocks:
            for obs, occ in _each_fitting(cp, block, y, n_y, lambda fam: (np.asarray(fam.observed()), np.asarray(fam.nx_occ))):
                observed.append(obs)
                occupied.append(occ)
        self._observed: np.ndarray = np.concatenate(observed)
        self.nx_occ = np.concatenate(occupied)

    def observed(self) -> np.ndarray:
        """Observed MI of every column, in column order."""
        return self._observed

    def null_max(self, m: int, rng: np.random.Generator) -> np.ndarray:
        """The next ``m`` null maxima over every column: the elementwise maximum of the blocks' maxima under the same permutations; ``rng`` advances as one block advances it."""
        import copy

        best = None
        first_state = None
        def null_of(fam: Any) -> "tuple[np.ndarray, Any]":
            """The null maxima of one family under a copy of the permutation stream, and where that copy ended."""
            replay = copy.deepcopy(rng)
            return fam.null_max(m, replay), replay.bit_generator.state

        for block in self.blocks:
            for part, state in _each_fitting(self.cp, block, self.y, self.n_y, null_of):
                if first_state is None:
                    first_state = state
                best = part if best is None else np.maximum(best, part)
        if first_state is not None:
            rng.bit_generator.state = first_state
        return best if best is not None else np.empty(0, dtype=np.float64)  # Intentional float64: null maxima


def _build_family(cp: Any, devs: "list", y: np.ndarray, n_y: int) -> Any:
    """The family on the device: whole when its bit sets fit the card, in column blocks otherwise."""
    try:
        return _FamilyOnDevice(cp, devs, y, n_y)
    except (_TooBigError, cp.cuda.memory.OutOfMemoryError):  # best-effort: a family too big for one card is built in column blocks, the same sets and the same gate
        return _ChunkedFamily(cp, devs, y, n_y)


@oom_resilient
def family_pass_batches_device(batches: Sequence[Any], y_codes: np.ndarray, alpha: float, n_perm: int, seed: int, decide: "Optional[Sequence[bool]]" = None) -> "Optional[list]":
    """Family-wise pass flags of resident device batches (see ``family_pass_batches``), or ``None`` when the device path does not apply. ``decide`` limits the exact test to the batches whose flag is read."""
    merged = _merged_device_codes(batches)
    devs = None if merged is not None else _device_codes(batches)
    uploaded = None
    if merged is None and devs is None:
        # host integer code batches: one upload of the family (2000 columns x 5000 rows of int8 is 10 MB) instead of the host permutation gate (about 120 s a pair at 5000 rows)
        uploaded = _uploaded_host_family(batches)
        if uploaded is None:
            return None
        merged = uploaded
    try:
        import cupy as cp

        from ._family_maxt_gate import _analytic_triage_core, _permutation_pass_flags_with

        y = np.ascontiguousarray(np.asarray(y_codes, dtype=np.int64).ravel())
        n_y = int(y.max()) + 1
        if merged is not None:
            devs, widths = merged
        else:
            assert devs is not None  # ``_device_codes`` answered where ``_merged_device_codes`` did not
            widths = [int(d.shape[1]) for d in devs]
            devs = _merge_adjacent_views(cp, devs)
        starts = np.cumsum([0, *widths])
        _xlog.annotate(family_gate="device", family_columns=int(starts[-1]), family_batches=len(widths), family_rows=int(devs[0].shape[0]), family_labels=int(n_y), codes_residency="host-uploaded" if uploaded is not None else "device")
        deduped = _distinct_columns_on_device(cp, devs)
        inverse = None
        if deduped is None:
            fam = _build_family(cp, devs, y, n_y)
        else:
            compact, inverse = deduped
            fam = _build_family(cp, [compact], y, n_y)  # the null runs over the distinct partitions; the observed values and the triage below still cover every column
        observed = _observed_from_noise_gate(batches, y)
        if observed is None:
            observed = fam.observed()
            if inverse is not None:
                observed = observed[inverse]
        n_batches = len(widths)
        # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
        # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
        observed_max = np.zeros(n_batches, dtype=np.float64)  # Intentional float64: statistic vector
        filled = np.flatnonzero(np.asarray(widths) > 0)
        if filled.size:
            # Intentional float64: the observed maxima are the double precision statistics the host null compares against
            observed_max[filled] = np.maximum.reduceat(np.asarray(observed, dtype=np.float64), starts[filled])  # one segmented max, not a slice and a max per batch (thousands of one-column batches)
        flags = np.zeros(n_batches, dtype=np.bool_)
        wanted = np.ones(n_batches, dtype=np.bool_) if decide is None else np.asarray(decide, dtype=np.bool_)
        status = _analytic_triage_core(fam.n, fam.nx_occ, y, n_y, observed, starts, alpha, inverse)
        if status is None:
            flags[:] = True
            if wanted.any():
                flags[wanted] = _permutation_pass_flags_with(fam.null_max, observed_max[wanted], alpha, n_perm, seed)
            return [bool(f) for f in flags]
        flags[status > 0] = True
        gray = status == 0
        flags[gray & ~wanted] = True  # not read by the caller: left as it was
        gray &= wanted
        if gray.any():
            flags[gray] = _permutation_pass_flags_with(fam.null_max, observed_max[gray], alpha, n_perm, seed)
        return [bool(f) for f in flags]
    except _NotApplicableError as exc:
        _xlog.annotate(family_gate="host", family_gate_reason=str(exc))
        log_throttle(logger, "_family_maxt_gate_device.not_applicable", logging.WARNING, "device family gate does not apply (%s); the host gate runs", exc)
        return None
    except Exception as exc:  # any device failure: the host gate gives the decisions
        reraise_oom(exc)
        logger.warning("device family gate failed (%s: %s); the host gate runs", type(exc).__name__, exc)
        return None
