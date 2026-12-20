"""Device twin of the per-column quantile edges of ``per_feature_edges`` (partition scheme, quantile, a count rule that depends on the row count only).

The default MRMR binning (quantile partition, ``rice_capped``) gives every finite column the same bin count, and the host builds the inner edges of each column on its own: the distinct values and counts,
a radix sort and numpy's linear quantiles, one column per pool thread (45 s of a 500000 x 1000 fit, the GPU idle). Here a block of columns goes up as float32, ONE 64-bit radix sort (``column | value bits |
row id``) orders every column of the block, and only the order statistics the edges read (two per quantile) and the distinct count of each column come back. The order statistics come from a radix select
(``_quantile_select_gpu``: four histogram passes a column, no sort; ``MLFRAME_QUANTILE_SELECT=0`` keeps the sort). The edges are made on the host from those order
statistics with numpy's own ``_lerp`` arithmetic (the host builder's ``_quantiles_of_sorted_njit``), so they are the host edges to the last bit. A column the plain recipe does not cover (at most
``low_card_cap`` distinct values: midpoint edges; repeated quantiles: de-duplication and the sparse-dominance fallback) is built by the host builder, so the result is the host's list for every column.
Host or device is chosen by the kernel-tuning entry ``partition_edges_backend`` (work = rows x columns).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
from .._device_budget import fit_items

from .._device_sort_safe import releases_cached_blocks
from .._fast_host_ops import put_columns, take_columns
from .._fe_frame_device_store import device_block_rows

from ._partition_codes_gpu import edge_codes_rows_device
from .._ktc_fallback import host_device_sweep, ktc_device_chooser, rows_fallback
from .._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

__all__ = ["partition_edges_device", "partition_edges_device_chosen", "quantile_order_stats_device"]

#: device bytes per cell of a block: float32 values, 64-bit keys and their sorted copy, the gathered order statistics.
_BYTES_PER_CELL = 64
#: cells (rows x columns) from which the device takes the frame before a sweep has run.
DEVICE_FALLBACK_ROWS = 4_000_000
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [200_000, 1_000_000, 4_000_000, 16_000_000, 64_000_000]
_SWEEP_COLS = 100
_SALT = 2  # 2: the radix select replaced the sort, the device side of the crossover moved


def _lerp_edges(lower: np.ndarray, upper: np.ndarray, t: np.ndarray) -> np.ndarray:
    """numpy's linear-quantile interpolation (``_lerp``) of the order statistics ``lower`` / ``upper`` at the fractions ``t``, in double precision: ``(b, q)`` arrays in, ``(b, q)`` edges out."""
    diff = upper - lower
    return np.asarray(np.where(t >= 0.5, upper - diff * (1.0 - t), lower + diff * t))


def _block_rows(cp: Any, arr: np.ndarray, rows_in: "np.ndarray | None", j0: int, j1: int) -> Any:
    """The columns ``j0:j1`` of ``arr`` as a device ``(columns, rows)`` matrix, one contiguous row per column: the frame store's columns when ``arr`` is a registered frame matrix, else the upload."""
    dev = device_block_rows(arr[:, j0:j1])
    if dev is not None:
        return dev
    return cp.asarray(rows_in[j0:j1]) if rows_in is not None else cp.ascontiguousarray(cp.asarray(take_columns(arr, slice(j0, j1))).T)


def _codes_staging(n: int, width: int) -> "np.ndarray | None":
    """A flat page-locked int8 buffer of ``n * width`` bytes for the codes of a block on their way to the host, ``None`` when page-locked memory is not available (the copy then goes
    through a new pageable array)."""
    try:
        from mlframe.utils.cupy_pinned import empty_pinned

        return empty_pinned(int(n) * int(width), np.int8)
    except Exception as exc:  # audit-exempt: broad_except_swallow -- no page-locked memory: the pageable copy gives the same bytes, logged at debug level
        reraise_oom(exc)
        logger.debug("pinned staging for the codes unavailable (%s: %s)", type(exc).__name__, exc)
        return None


def _sorted_order_stats(cp: Any, device_sort: Any, xd: Any, n: int, row_bits: int, lo_d: Any, hi_d: Any, mask_low: Any, distinct: np.ndarray, j0: int, j1: int) -> "tuple[np.ndarray, np.ndarray]":
    """The sort path of one block: ONE 64-bit radix sort (``column | value bits | row id``) of the ``(b, n)`` rows ``xd``; writes the exact distinct counts into ``distinct[j0:j1]`` and returns the
    ``(lower, upper)`` order statistics (double) of every quantile."""
    b = j1 - j0
    bits = (xd + cp.float32(0.0)).view(cp.uint32)  # + 0.0 reads -0.0 as 0.0, as the comparisons do
    flip = cp.where((bits >> 31) != 0, cp.uint32(0xFFFFFFFF), cp.uint32(0x80000000))
    key = (bits ^ flip).astype(cp.uint64)
    cols = (cp.arange(b, dtype=cp.uint64) << cp.uint64(32 + row_bits))[:, None]
    packed = device_sort((cols | (key << cp.uint64(row_bits)) | cp.arange(n, dtype=cp.uint64)[None, :]).ravel()).reshape(b, n)
    del key, cols
    ordered = packed >> cp.uint64(row_bits)  # column | value bits: equal values share it
    distinct[j0:j1] = cp.asnumpy((ordered[:, 1:] != ordered[:, :-1]).sum(axis=1)) + 1
    del ordered
    rows_lo = (packed[:, lo_d] & mask_low).astype(cp.int64)
    rows_hi = (packed[:, hi_d] & mask_low).astype(cp.int64)
    del packed
    lower = cp.take_along_axis(xd, rows_lo, axis=1).get().astype(np.float64)  # Intentional float64: numpy's interpolation is double
    upper = cp.take_along_axis(xd, rows_hi, axis=1).get().astype(np.float64)  # Intentional float64: numpy's interpolation is double
    return lower, upper


@releases_cached_blocks
@oom_resilient
def quantile_order_stats_device(arr: np.ndarray, n_bins: int, fused: "Optional[dict]" = None, low_card_cap: int = 32) -> "Optional[tuple[np.ndarray, np.ndarray]]":
    """``(full edges (k, n_bins + 1), distinct finite value counts (k,): exact up to ``low_card_cap``, a lower bound above it)`` of every column of the finite float32 matrix ``arr`` (``n_bins + 1`` linear quantiles at ``linspace(0, 100, n_bins + 1)``, as
    numpy gives them), or ``None`` when the device cannot take the matrix (not float32, a non-finite value, no device, no room).

    ``fused`` (a dict with the host int8 matrix ``"codes"`` (n, k) and the boolean ``"done"`` (k,)) asks for the codes of the plain columns (more than ``low_card_cap`` distinct values, distinct quantiles: their edges are the
    ones made here) while the block is still on the device: the frame then goes up once for the edges and the codes. ``done[j]`` is set where ``codes[:, j]`` was written.
    """
    try:
        import cupy as cp

        if arr.ndim != 2 or arr.dtype != np.float32 or int(arr.shape[0]) < 2 or int(n_bins) < 2:
            return None
        n, k = int(arr.shape[0]), int(arr.shape[1])
        row_bits = max(1, (n - 1).bit_length())
        from .._device_sort_safe import device_room, device_sort
        from ._quantile_select_gpu import SELECT_BYTES_PER_CELL, order_stats_select, select_applies

        q = np.linspace(0.0, 100.0, n_bins + 1) / 100.0
        v = q * (n - 1)
        lo = np.floor(v).astype(np.int64)
        t = v - lo  # a quantile at the last position has t = 0, so the interpolation is the maximum itself, as numpy's
        lo = np.minimum(lo, n - 1)
        hi = np.minimum(lo + 1, n - 1)
        ranks = np.unique(np.concatenate([lo, hi]))
        use_select = select_applies(n, int(ranks.shape[0]), int(low_card_cap))
        lo_at, hi_at = np.searchsorted(ranks, lo), np.searchsorted(ranks, hi)
        free = device_room(cp)  # the room under THIS stage's pool limit (concurrent stages share the card; a device-wide free count over-asks and WDDM then pages the device into host commit)
        col_block = fit_items(free, n * (SELECT_BYTES_PER_CELL if use_select else _BYTES_PER_CELL), k, slack=3.4)
        if not use_select and 32 + row_bits + max(1, (col_block - 1).bit_length()) > 64:
            col_block = max(1, 1 << (64 - 32 - row_bits))
        rows_in = arr.T if (arr.flags.f_contiguous and not arr.flags.c_contiguous) else None
        full = np.empty((k, n_bins + 1), dtype=np.float64)  # Intentional float64: the edges are double, as the host builder's
        distinct = np.empty(k, dtype=np.int64)
        lo_d, hi_d = cp.asarray(lo), cp.asarray(hi)
        mask_low = cp.uint64((1 << row_bits) - 1)
        staging = _codes_staging(n, min(col_block, k)) if fused is not None else None
        for j0 in range(0, k, col_block):
            j1 = min(k, j0 + col_block)
            b = j1 - j0
            xd = _block_rows(cp, arr, rows_in, j0, j1)  # (b, n), one contiguous row per column
            # the select flags a non-finite column itself (distinct -1); the sort path checks the block first
            got = order_stats_select(cp, xd, ranks, int(low_card_cap)) if use_select else None
            if got is None and not bool(cp.isfinite(xd).all()):
                return None
            if got is not None:
                if bool((got[1] < 0).any()):
                    return None
                vals, distinct[j0:j1] = got
                lower = vals[:, lo_at].astype(np.float64)  # Intentional float64: numpy's interpolation is double
                upper = vals[:, hi_at].astype(np.float64)  # Intentional float64: numpy's interpolation is double
            else:
                lower, upper = _sorted_order_stats(cp, device_sort, xd, n, row_bits, lo_d, hi_d, mask_low, distinct, j0, j1)
            part = _lerp_edges(lower, upper, t[None, :])
            full[j0:j1] = part
            if fused is not None:
                plain_b = (distinct[j0:j1] > low_card_cap) & (np.diff(part, axis=1) > 0.0).all(axis=1)
                if plain_b.any():
                    sel = np.flatnonzero(plain_b)
                    rows_d = xd if sel.size == b else xd[cp.asarray(sel)]
                    codes_t = edge_codes_rows_device(cp, rows_d, np.ascontiguousarray(part[sel, 1:-1]), np.int8)  # (rows, columns), as the host matrix takes them
                    # through one page-locked buffer: a fresh pageable array a block was a staged copy plus its page faults (0.68 s for the 60 blocks of 100000 x 10000, 0.36 s pinned)
                    host = codes_t.get(out=staging[: codes_t.size].reshape(codes_t.shape)) if staging is not None else codes_t.get()
                    put_columns(fused["codes"], j0 + sel, host)  # numpy's fancy column assignment was 0.33 s a block
                    fused["done"][j0 + sel] = True
                    del rows_d, codes_t
        return full, distinct
    except Exception as exc:  # no device / out of memory: the host builder answers
        reraise_oom(exc)
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logger, "partition_edges_gpu_unavailable", logging.WARNING, "device partition edges unavailable (%s: %s); the host builder runs", type(exc).__name__, exc)
        return None


def _count_of(rule: str, n: int, cap: int, alpha: float) -> "int | None":
    """The bin count of a count rule that depends on the finite row count only (``rice_capped``, ``sturges``), else ``None``."""
    from .._adaptive_nbins import rice_capped_nbins, sturges_nbins

    if rule == "rice_capped":
        return int(rice_capped_nbins(n, alpha, cap))
    if rule == "sturges":
        return int(min(sturges_nbins(n), int(cap)))
    return None


def partition_edges_device(arr: np.ndarray, kwargs: dict, fused: "Optional[dict]" = None) -> "Optional[list]":
    """The list of inner bin edges per column of the finite float32 matrix ``arr`` as ``per_feature_edges`` gives it for the quantile partition, built on the device where the plain recipe applies and by the
    host builder for the other columns; ``None`` when the call is not of this kind (another scheme or rule, other keyword arguments, not float32) or the device declines.

    ``fused`` (an empty dict) asks for the codes of the plain columns in the same pass: it is filled with ``"codes"`` (the int8 (rows, columns) matrix) and ``"done"`` (the columns whose codes are in it), left empty when
    the bin count does not fit int8."""
    if kwargs.get("partition") != "quantile" or arr.dtype != np.float32 or arr.ndim != 2:
        return None
    known = {"partition", "count_rule", "nbins_cap", "fixed_nbins", "low_card_cap", "qs_alpha", "max_adaptive_nbins"}  # max_adaptive_nbins bounds the schemes that pick their own count; the partition builder never reads it
    if any(key not in known for key in kwargs):
        return None
    n = int(arr.shape[0])
    n_bins = _count_of(str(kwargs.get("count_rule")), n, int(kwargs.get("nbins_cap", 48)), float(kwargs.get("qs_alpha", 0.30)))
    if n_bins is None or n_bins < 2 or not partition_edges_device_chosen(n * int(arr.shape[1])):
        return None
    low_card_cap = int(kwargs.get("low_card_cap", 32))
    fused_try: "Optional[dict]" = None
    if fused is not None and n_bins <= 127:
        fused_try = {"codes": np.empty(arr.shape, dtype=np.int8), "done": np.zeros(int(arr.shape[1]), dtype=bool)}
    got = quantile_order_stats_device(arr, n_bins, fused_try, low_card_cap)
    if got is None:
        return None
    if fused is not None and fused_try is not None:
        fused.update(fused_try)
    full, distinct = got
    plain = (distinct > low_card_cap) & (np.diff(full, axis=1) > 0.0).all(axis=1)  # distinct quantiles: no de-duplication, no sparse-dominance fallback
    out: list = [None] * int(arr.shape[1])
    from .._adaptive_nbins_columns import _compute_col_edges_uncached

    for j in range(int(arr.shape[1])):
        if plain[j]:
            out[j] = np.ascontiguousarray(full[j, 1:-1])
        else:
            out[j] = _compute_col_edges_uncached(np.ascontiguousarray(arr[:, j]), "partition", "quantile", kwargs, None, low_card_cap)[0]
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _sweep_inputs(dims: dict) -> tuple:
    """``(frame matrix, kwargs)``: ``dims["n_samples"]`` cells as 100 standard-normal float32 columns."""
    n = max(500, int(dims["n_samples"]) // _SWEEP_COLS)
    return (np.random.default_rng(0).standard_normal((n, _SWEEP_COLS)).astype(np.float32), {"partition": "quantile", "count_rule": "rice_capped", "nbins_cap": 48, "fixed_nbins": 10})


def _sweep_host(arr: np.ndarray, kwargs: dict) -> np.ndarray:
    """The host builder's edges of every column as a (columns, edges) matrix."""
    from .._adaptive_nbins import per_feature_edges
    from .._adaptive_nbins_columns import clear_edge_memo

    clear_edge_memo()  # the host builder memoises each column's edges by content: a repeat of the same sweep input would time the memo (0.4 s) instead of the first edge search a fit pays (1.4 s for the same cells)
    return np.asarray(per_feature_edges(arr, y=None, method="partition", **kwargs), dtype=np.float64)  # Intentional float64: comparison matrix


def _sweep_device(arr: np.ndarray, kwargs: dict) -> np.ndarray:
    """The device edges of the same frame; a failure raises, so it is never recorded as a host time."""
    n_bins = _count_of(str(kwargs["count_rule"]), int(arr.shape[0]), int(kwargs["nbins_cap"]), 0.30)
    got = quantile_order_stats_device(arr, 2 if n_bins is None else int(n_bins))
    if got is None:
        raise RuntimeError("partition_edges_backend: the device path declined the sweep input")
    return np.asarray(got[0][:, 1:-1], dtype=np.float64)  # Intentional float64: comparison matrix


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="partition_edges_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=0.0, atol=0.0, residency=False),  # the columns live in a host frame in both cases
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="partition_edges_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("kernel_tuner spec build for partition_edges_backend failed: %s", e)
    _SPEC = None

partition_edges_device_chosen = ktc_device_chooser(__name__, "partition_edges_backend", env="MLFRAME_PARTITION_EDGES_DEVICE", pairs=False)
