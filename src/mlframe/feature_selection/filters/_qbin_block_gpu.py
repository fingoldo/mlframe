"""Equi-frequency bin codes of a BLOCK of resident columns in one pass: the batched twin of ``_mi_greedy_cmi_fe_binning._sync_free_qbin_codes``.

The per-column binner launches about fifteen small kernels and a full sort for every column (233 ms for 100 columns x 100000 rows, a plain ``cp.sort`` of the whole block takes 77 ms). Here one ``cp.sort(axis=0)`` orders every column,
the quantile edges are taken for all columns together with the same lerp the per-column binner uses (so each edge is the same number), the duplicate / min / max edges are marked ``+inf`` as there, and a code is the number of kept edges that are
``<= x``, which is exactly what ``searchsorted(side="right")`` on the sorted kept edges returns. Same edges, same comparison, so the codes are bit-identical to the per-column binner for every column shape.

``resident_qbin_codes_block`` is the content-cached entry point: columns whose codes are already cached are served from the cache, the rest are binned together.
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

from ._fe_gpu_vram import current_memory_pool

import logging
import threading
from collections.abc import Sequence

import numpy as np
from mlframe.feature_selection.filters._device_sort_safe import device_argsort, device_sort  # noqa: F401  (thrust aborts the process on a short pool)
from typing import Any
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

#: Columns compared with the edge table at once; the (rows, edges, columns) boolean temporary is the peak.
_COMPARE_COLUMNS = 16
_SORT_BYTES_PER_ROW_COLUMN = 24


def sync_free_qbin_codes_block(cp: Any, xd: Any, nbins: int, edge_double: bool = False, two_class: bool = True, out_dtype: Any = None) -> "Any":
    """Resident int64 codes ``(k, n)`` of the rows of the resident float matrix ``xd`` ``(k, n)`` (one column per row, contiguous); row ``j`` equals ``_sync_free_qbin_codes(cp, xd[j], nbins)``.
    ``two_class=False`` gives a column with at most two distinct edges the single code 0 (the host kernel's rule with ``two_class=False``) instead of the threshold at its upper edge.
    ``out_dtype`` int8 / int16 writes the codes in that type from the counting kernel (the same values; at most ``nbins`` + 1 edges are counted), without the int64 block and its cast.
    """
    k, n = int(xd.shape[0]), int(xd.shape[1])
    # the quantiles as np.quantile's reference forms them (linspace(0, 1) is i * step): linspace(0, 100) / 100 rounds 1/3 and 2/3 differently and moved some edges
    qs = cp.linspace(0.0, 1.0, int(nbins) + 1)
    pos = qs * (n - 1)
    lo = cp.floor(pos).astype(cp.int64)
    hi = cp.minimum(lo + 1, n - 1)
    frac = (pos - lo)[None, :]
    picked = _order_statistics_rows(cp, xd, n, int(nbins))
    if picked is not None:
        xlo, xhi = picked
    else:
        xs = device_sort(xd, axis=1)
        xlo = xs[:, lo]
        xhi = xs[:, hi]
        del xs
    if edge_double:  # the numpy path interpolates the edges of a single-precision column in double: the order statistics are exact in both
        # Intentional float64: edges in double precision, as the host binning
        xlo, xhi = xlo.astype(cp.float64), xhi.astype(cp.float64)
    diff = xhi - xlo
    e = cp.where(frac >= 0.5, xhi - diff * (1 - frac), xlo + diff * frac)  # (k, nbins + 1), ascending per row
    dup = cp.zeros(e.shape, dtype=bool)
    dup[:, 1:] = e[:, 1:] == e[:, :-1]
    emin = e[:, 0:1]
    emax = e[:, -1:]
    has_interior = cp.any((e > emin) & (e < emax), axis=1, keepdims=True)
    excl = (e == emin) | dup | (has_interior & (e == emax))
    if not two_class:  # no edge strictly inside: one class, every edge excluded
        excl = excl | ~has_interior
    kept = cp.where(excl, cp.inf, e)
    narrow = out_dtype is not None and np.dtype(out_dtype) in (np.dtype(np.int8), np.dtype(np.int16)) and int(nbins) + 1 <= np.iinfo(np.dtype(out_dtype)).max
    out = cp.empty((k, n), dtype=np.dtype(out_dtype) if narrow else cp.int64)
    if narrow and kept.dtype == cp.float64 and xd.dtype == cp.float32 and _f32_count_enabled():  # Intentional float64: the kept edges are double
        # a float32 value x satisfies e <= (double)x exactly when x >= the least float32 not below e: the edges are rounded up once and every comparison is single precision (consumer
        # cards run double at 1/32 of the single rate; this count was 11.5 ms of 27 at 335 x 100000 on a GTX 1050 Ti), the same codes
        _count_kernel_f32_edges(cp, np.dtype(out_dtype))(cp.ascontiguousarray(xd), _edges_rounded_up_f32(cp, kept), np.int64(n), np.int32(kept.shape[1]), out, size=k * n)
        return out
    if narrow and kept.dtype == cp.float64 and xd.dtype in (cp.float32, cp.float64):  # Intentional float64: the quantile-bin block kernel reads float32 or float64 columns
        _count_kernel_narrow(cp, np.dtype(out_dtype))(cp.ascontiguousarray(xd), cp.ascontiguousarray(kept), np.int64(n), np.int32(kept.shape[1]), out, size=k * n)
        return out
    if narrow:
        out = cp.empty((k, n), dtype=cp.int64)
    if kept.dtype == cp.float64 and xd.dtype in (cp.float32, cp.float64):  # Intentional float64: the quantile-bin block kernel reads float32 or float64 columns
        # one thread per value counts the kept edges <= x (the comparison in double precision, as the broadcast below does after its cast): the same integer,
        # without the (columns, edges, rows) boolean temporary and its reduction
        _count_kernel(cp)(cp.ascontiguousarray(xd), cp.ascontiguousarray(kept), np.int64(n), np.int32(kept.shape[1]), out, size=k * n)  # Intentional float64: the kept edges are double
        return out
    for c0 in range(0, k, _COMPARE_COLUMNS):
        c1 = min(k, c0 + _COMPARE_COLUMNS)
        x = xd[c0:c1].astype(kept.dtype, copy=False)
        counts = (kept[c0:c1, :, None] <= x[:, None, :]).sum(axis=1)
        out[c0:c1] = cp.where(cp.isnan(x), kept.shape[1], counts)  # NaN sorts after every edge, as searchsorted(side='right') gives
    return out


def _order_statistics_rows(cp, xd, n: int, nbins: int):
    """``(xs[:, lo], xs[:, hi])`` of the row-sorted ``xd`` ``(k, n)`` for the quantile positions of ``linspace(0, 1, nbins + 1)``, selected by the radix kernels
    (the values a sort would put there, in the input dtype) instead of sorting every row; ``None`` when the select does not apply (the caller sorts).
    The ranks are formed on the host with the device expression's formula, so no value is read back; ``MLFRAME_QBIN_BLOCK_RADIX=0`` keeps the sort."""
    import os

    if os.environ.get("MLFRAME_QBIN_BLOCK_RADIX", "1").strip() == "0" or xd.dtype not in (cp.float32, cp.float64) or not xd.flags.c_contiguous or n < 1:  # Intentional float64: the quantile-bin block kernel reads float32 or float64 columns
        return None
    try:
        from ._gpu_resident_select import launch_radix_f32_select
        from ._gpu_resident_select_kernels import _RADIX_SELECT_MAXR, _RADIX_STATIC_SHARED_BYTES, _get_radix_select_kernel, _resolve_radix_threads

        pos = np.linspace(0.0, 1.0, nbins + 1) * (n - 1)  # the same positions as the device expression above
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, n - 1)
        uniq = np.unique(np.concatenate([lo, hi]))
        R = int(uniq.size)
        shmem = R * 256 * 4
        limit = int(cp.cuda.Device().attributes.get("MaxSharedMemoryPerBlock", 48 * 1024))
        if R > _RADIX_SELECT_MAXR or shmem > limit - _RADIX_STATIC_SHARED_BYTES:
            return None
        k = int(xd.shape[0])
        osv = cp.empty((R, k), dtype=xd.dtype)
        ranks_g = cp.asarray(uniq, dtype=cp.int64)
        if xd.dtype == cp.float32:
            launch_radix_f32_select(cp, xd, n, k, ranks_g, R, osv, _resolve_radix_threads(n), shmem)
        else:
            _get_radix_select_kernel(False)((k,), (_resolve_radix_threads(n),), (xd, np.int64(n), np.int32(k), ranks_g, np.int32(R), osv), shared_mem=shmem)
        row = {int(r): i for i, r in enumerate(uniq)}
        lo_rows = cp.asarray([row[int(v)] for v in lo], dtype=cp.int64)
        hi_rows = cp.asarray([row[int(v)] for v in hi], dtype=cp.int64)
        return osv[lo_rows].T, osv[hi_rows].T
    except Exception as exc:
        log_throttle(logger, "_qbin_block_gpu.except_95", logging.INFO, "radix order statistics for the qbin block not used (%s: %s); sorting", type(exc).__name__, exc)
        return None


_COUNT_KERNELS: dict = {}
_COUNT_KERNELS_LOCK = threading.Lock()


def _count_kernel(cp):
    """Elementwise kernel: ``out[j, i]`` = number of ``kept[j, :]`` entries ``<= (double) x[j, i]``."""
    with _COUNT_KERNELS_LOCK:
        kern = _COUNT_KERNELS.get("k")
        if kern is not None:
            return kern
        kern = cp.ElementwiseKernel(
            "raw X x, raw float64 kept, int64 n, int32 ne",  # Intentional float64: the quantile-bin block kernel reads float32 or float64 columns
            "raw int64 out",
            """
            const long long j = i / n;
            const double v = (double)x[i];
            long long c = 0;
            if (isnan(v)) c = ne; else for (int t = 0; t < ne; ++t) c += (kept[j * ne + t] <= v) ? 1 : 0;   // NaN sorts after every edge, as searchsorted(side='right') gives
            out[i] = c;
            """,
            "qbin_count_kept_edges",
        )
        _COUNT_KERNELS["k"] = kern
    return kern


def _count_kernel_narrow(cp, dtype: Any):
    """:func:`_count_kernel` writing int8 / int16 codes (``dtype``): a twelfth or a quarter of the int64 block's memory traffic and no cast afterwards."""
    ctype = {np.dtype(np.int8): "signed char", np.dtype(np.int16): "short"}[np.dtype(dtype)]
    key = "narrow_" + ctype
    cname = ctype.replace(" ", "_")  # the C type as a kernel-name suffix
    with _COUNT_KERNELS_LOCK:
        kern = _COUNT_KERNELS.get(key)
        if kern is not None:
            return kern
        kern = cp.ElementwiseKernel(
            "raw X x, raw float64 kept, int64 n, int32 ne",  # Intentional float64: the kept edges are double
            "raw O out",
            """
            const long long j = i / n;
            const double v = (double)x[i];
            int c = 0;
            if (isnan(v)) c = ne; else for (int t = 0; t < ne; ++t) c += (kept[j * ne + t] <= v) ? 1 : 0;
            out[i] = (O)c;
            """,
            "qbin_count_kept_edges_" + cname,
        )
        _COUNT_KERNELS[key] = kern
    return kern


def _f32_count_enabled() -> bool:
    """On unless ``MLFRAME_QBIN_F32_COUNT=0`` (the double-precision count kernel then runs)."""
    import os

    return os.environ.get("MLFRAME_QBIN_F32_COUNT", "1").strip() != "0"


def _edges_rounded_up_f32(cp, kept):
    """The least float32 not below each double edge of ``kept`` (contiguous): ``e <= (double)x`` iff ``r(e) <= x`` for every float32 ``x``; an edge past the float32 range rounds to +inf, as it compares."""
    k32 = kept.astype(cp.float32)
    below = k32.astype(cp.float64) < kept  # Intentional float64: the comparison against the double edge decides the rounding
    return cp.ascontiguousarray(cp.where(below, cp.nextafter(k32, cp.float32(cp.inf)), k32))


def _count_kernel_f32_edges(cp, dtype: Any):
    """:func:`_count_kernel_narrow` for a float32 block with the edges rounded up to float32 (:func:`_edges_rounded_up_f32`): the same counts with single-precision comparisons."""
    ctype = {np.dtype(np.int8): "signed char", np.dtype(np.int16): "short"}[np.dtype(dtype)]
    key = "f32_" + ctype
    cname = ctype.replace(" ", "_")  # the C type as a kernel-name suffix
    with _COUNT_KERNELS_LOCK:
        kern = _COUNT_KERNELS.get(key)
        if kern is not None:
            return kern
        kern = cp.ElementwiseKernel(
            "raw float32 x, raw float32 kept, int64 n, int32 ne",
            "raw O out",
            """
            const long long j = i / n;
            const float v = x[i];
            int c = 0;
            if (isnan(v)) c = ne; else for (int t = 0; t < ne; ++t) c += (kept[j * ne + t] <= v) ? 1 : 0;
            out[i] = (O)c;
            """,
            "qbin_count_kept_edges_f32_" + cname,
        )
        _COUNT_KERNELS[key] = kern
    return kern


def _block_columns(cp, n_rows: int, n_cols: int) -> int:
    """Columns per sort launch that the memory pool can still hold (at least 1)."""
    try:
        pool = current_memory_pool(cp)
        free_device = int(cp.cuda.runtime.memGetInfo()[0]) + int(pool.free_bytes())
        limit = int(pool.get_limit())
        room = free_device if limit <= 0 else min(free_device, max(0, limit - int(pool.used_bytes())))
    except Exception as exc:
        log_throttle(logger, "_qbin_block_gpu.except_133", logging.INFO, "qbin block: free memory unknown (%s); small blocks", exc)
        return 8
    from ._device_budget import fit_items

    return fit_items(room, _SORT_BYTES_PER_ROW_COLUMN * max(1, n_rows), n_cols, slack=4.0)


def resident_qbin_codes_block(columns: Sequence[np.ndarray], nbins: int, dtype: Any) -> "list | None":
    """Resident int64 codes of each host column of ``columns``, same values and same code cache as ``resident_qbin_codes`` column by column; ``None`` when the device path fails (the caller keeps its per-column loop)."""
    import cupy as cp

    from . import _fe_resident_operands as ro
    from ._mi_greedy_cmi_fe_binning import _sync_free_qbin_codes

    hosts = [np.ascontiguousarray(np.asarray(c)) for c in columns]
    if not hosts or ro._disabled() or len({h.shape for h in hosts}) != 1 or hosts[0].ndim != 1:
        return None
    n = int(hosts[0].shape[0])
    sigs = [(h.shape, h.dtype.str, ro._content_hash_memoized(h), int(nbins), str(dtype)) for h in hosts]
    codes: list = [None] * len(hosts)
    hit_at: list = []
    hit_dev: list = []
    with ro._FE_RESIDENT_OPERANDS_LOCK:
        for i, sig in enumerate(sigs):
            dev = ro._FE_RESIDENT_QBIN_CODES.get(sig)
            if dev is not None:
                ro._FE_RESIDENT_QBIN_CODES.move_to_end(sig)
                hit_at.append(i)
                hit_dev.append(dev)
    if hit_dev:
        # the cached narrow codes of every hit widen in one stack + one cast (a cast launch per column before); each hit is a row of the widened block
        widened = cp.stack(hit_dev).astype(cp.int64) if len(hit_dev) > 1 else hit_dev[0].astype(cp.int64)[None, :]
        for r, i in enumerate(hit_at):
            codes[i] = widened[r]
    miss = [i for i, c in enumerate(codes) if c is None]
    if not miss:
        return codes
    try:
        step = _block_columns(cp, n, len(miss))
        for s0 in range(0, len(miss), step):
            part = miss[s0 : s0 + step]
            if len(part) == 1:
                block = _sync_free_qbin_codes(cp, cp.asarray(hosts[part[0]], dtype=dtype), int(nbins))[None, :]
            else:
                xd = cp.asarray(np.stack([hosts[i] for i in part], axis=0), dtype=dtype)
                block = sync_free_qbin_codes_block(cp, xd, int(nbins))
                del xd
            narrow = block.astype(cp.int16) if int(nbins) <= 32767 else block
            with ro._FE_RESIDENT_OPERANDS_LOCK:
                # rows of the blocks, not per-column copies (two copy launches a column before): the caller keeps every column of the block for the whole step, and the narrow block is a quarter of the
                # width of the int64 one
                for j, i in enumerate(part):
                    codes[i] = block[j]
                    ro._FE_RESIDENT_QBIN_CODES[sigs[i]] = narrow[j]
                    if len(ro._FE_RESIDENT_QBIN_CODES) > ro._MAX_QBIN_CODE_ENTRIES:
                        ro._FE_RESIDENT_QBIN_CODES.popitem(last=False)
            del block, narrow  # the rows above keep their blocks alive
    except Exception:
        log_throttle(logger, "_qbin_block_gpu.except_179", logging.WARNING, "batched device quantile binning failed; per-column path", exc_info=True)
        return None
    return codes


def group_mi_block_gpu(columns: Sequence[np.ndarray], y_codes: np.ndarray, nbins: int, frame: Any = None, names: "Sequence[Any] | None" = None) -> "np.ndarray | None":
    """``MI(qbin(column); y_codes)`` of every host column of ``columns`` (finite, not constant) in one device pass, as ``_cheap_mi_with_y`` computes it per column: numpy's linear-interpolated interior edges, ``searchsorted(side="right")`` codes, plug-in MI in nats.

    One ``cp.sort(axis=1)`` of the block gives every column's edges and one fused kernel bins, histograms and scores all columns. ``None`` when the device path fails or the (bins x y classes) tile does not fit, so the caller keeps its per-column loop. ``frame`` and ``names`` (column ``j`` is ``frame[names[j]]``) let the block come from the frame store.
    """
    try:
        import cupy as cp

        from ._fe_batched_mi import binned_mi_from_values_gpu
        from ._fe_gpu_batch._devices import crit_float_dtype

        y = np.ascontiguousarray(y_codes, dtype=np.int64)
        n = int(y.size)
        k = len(columns)
        if k == 0 or n < 2 or int(nbins) < 2:
            return None
        from ._device_blocks import first_block, run_column_blocks

        dt = crit_float_dtype()
        y_dev = cp.asarray(y)
        n_cls = int(y.max()) + 1
        pos = cp.asarray(np.linspace(0.0, 1.0, int(nbins) + 1)[1:-1]) * (n - 1)
        lo = cp.floor(pos).astype(cp.int64)
        hi = cp.minimum(lo + 1, n - 1)

        def block_mi(c0: int, c1: int) -> "np.ndarray | None":
            """The MI of the columns ``c0:c1`` (one sort, one fused kernel); columns are independent, so blocks join into the one-pass result."""
            # the block is gathered as an (n, block) matrix (a row-wise copy for the columns of one frame matrix, see ``stack_columns``) and transposed on the device: one contiguous row per column
            xd = None
            if frame is not None and names is not None:
                from ._fe_frame_device_store import frame_matrix

                xd = frame_matrix(frame, list(names[c0:c1]), dt, rows=True)  # the frame store's columns, one row each
            if xd is None:
                xd = cp.ascontiguousarray(cp.asarray(stack_columns(list(columns[c0:c1])), dtype=dt).T)
            xs = device_sort(xd, axis=1)
            xlo = xs[:, lo]
            edges = cp.ascontiguousarray((xlo + (xs[:, hi] - xlo) * (pos - lo)[None, :]).T)  # (nbins - 1, block)
            del xs
            mi = binned_mi_from_values_gpu(None, edges, y_dev, int(nbins), n_cls, x_cm=xd)
            return None if mi is None else np.asarray(mi, dtype=np.float64)  # Intentional float64: MI statistic vector

        pieces = run_column_blocks(cp, k, first_block(cp, n, k, int(np.dtype(dt).itemsize), 5), block_mi)
        if any(p is None for p in pieces):
            return None
        joined: np.ndarray = np.concatenate(pieces)
        return joined
    except Exception:
        log_throttle(logger, "_qbin_block_gpu.except_210", logging.WARNING, "batched device group MI failed; per-column path", exc_info=True)
        return None


__all__ = ["group_mi_block_gpu", "resident_qbin_codes_block", "sync_free_qbin_codes_block"]
