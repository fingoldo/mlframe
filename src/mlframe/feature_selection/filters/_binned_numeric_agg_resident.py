"""DEVICE-BORN OOF binned-aggregate FE candidate builder + resident MI gate.

The Tier-1 ``local_mi_gate`` of the binned-numeric-aggregate FE family (``_binned_numeric_agg_fe.py:360``)
scores the OOF ``feat_df`` matrix - one column per (group, agg, kept_stat) - by ``MI(col; y)``. Under
``MLFRAME_FE_GPU_STRICT`` that scoring routes through ``_mi_classif_batch`` -> the resident plug-in MI, but the
``feat_df`` matrix is built ENTIRELY ON THE HOST in ``fit_binned_numeric_agg`` and then ``cp.asarray``-uploaded
(H2D instrumentation: ~192 MB / the #2 single-site H2D of a 300k STRICT F2 fit, attributed to
``_binned_numeric_agg_fe.py:360``). Unlike the conditional gate-grid the columns ARE derived from a SMALL,
CACHEABLE operand basis: per (group, agg) pair the only inputs are TWO raw columns (the group column + the
aggregated column), the OOF fold-id vector, and the quantile edges - all small and resident-cacheable. So the
WHOLE (n, K) candidate matrix can be built on the device from those operands, collapsing the matrix upload to
just the operand columns (uploaded once per fit via the resident-operand cache).

This mirrors the committed device-born pattern of ``_resident_candidate_mi.gate_grid_mi_resident`` (build the
candidate block on the device from resident operands; score with the SAME percentile-edge resident plug-in MI
``_plugin_mi_classif_batch_cuda_resident`` the host STRICT path already uses - NO estimator switch).

BIT-IDENTICAL OOF STRUCTURE
---------------------------
The device reconstruction reproduces ``fit_binned_numeric_agg``'s OOF construction EXACTLY:

* fold ids: generated on the HOST with the SAME ``np.random.default_rng(random_state).permutation(n)`` (cheap,
  n ints) and uploaded - byte-identical fold assignment, no device RNG.
* quantile codes: the SAME stored ``edges`` (from the recipe) via ``searchsorted(edges, gvals, 'right')`` on
  device - integer codes match the host ``np.searchsorted`` bit-for-bit (same f64 edges, same side).
* per-fold gather: per fold f, per-cell raw moments over the TRAIN rows (``fold_ids != f`` AND finite) via
  ``cp.bincount`` raw-moment accumulation, then ``per[s][codes[test]]`` gathered to the TEST rows - the SAME
  index structure as the host.
* global fallback: the SAME host-computed per-stat ``global`` (from the recipe) substituted wherever the
  per-cell stat is non-finite (empty cell) - byte-identical fallback constant + byte-identical WHERE structure.

ULP NOTE: the raw-moment math (mean/std/skew/kurt from ``cp.bincount`` raw moments) differs from numpy only at
the last ULP (the SAME approved selection-equivalent trade the host njit accumulator already documents vs numpy
``v**3`` / ``v**4``). The fold / gather / fallback STRUCTURE is bit-exact; only the per-cell stat VALUES can
differ at ~1e-12. The parity test asserts both: device feat columns == host feat columns within ~1e-10 AND the
fold-id / code / fallback-mask structure is identical.

GATE: engages ONLY under ``fe_gpu_device_born_binagg_enabled`` (DEFAULT ON under
``fe_gpu_strict_resident_enabled``, opt-out ``MLFRAME_FE_GPU_DEVICE_BORN_BINAGG=0``). On ANY cupy error / no
cupy / non-strict it returns ``None`` and the caller takes the EXACT host ``local_mi_gate`` (byte-identical
default path untouched). This module itself NEVER calls ``free_all_blocks`` (mempool teardown owns that); the only
sibling exceptions are ``_binned_numeric_agg_cands._release_device_caches`` and ``_bootstrap_rank_mi_gpu.distinct_walk_gpu``, which drop pool blocks around their own big scratch.
"""

from __future__ import annotations

from ._fe_gpu_vram import current_memory_pool

import logging
import threading
from collections.abc import Sequence
from typing import Any, Callable, Optional

import numpy as np
from collections import OrderedDict
import pandas as pd

from mlframe.utils.log_throttle import log_throttle

from ._resident_bincount import resident_bincount

logger = logging.getLogger(__name__)

__all__ = [
    "binagg_fold_ids",
    "build_binagg_oof_matrix_gpu",
    "local_mi_gate_binagg_resident",
]


def binagg_fold_ids(n: int, n_folds: int, random_state: int) -> np.ndarray:
    """The EXACT OOF fold-id vector ``fit_binned_numeric_agg`` builds (host RNG, n ints).

    Byte-identical to the host: ``fold_ids[rng.permutation(n)] = arange(n) % n_folds`` with
    ``rng = np.random.default_rng(random_state)``. Kept host-side (cheap) so the device path inherits the
    SAME fold assignment without reproducing the RNG on the GPU."""
    rng = np.random.default_rng(int(random_state))
    fold_ids = np.empty(int(n), dtype=np.int64)
    fold_ids[rng.permutation(int(n))] = np.arange(int(n)) % int(n_folds)
    return fold_ids


def _per_cell_moments_stable_gpu(cp, codes_g, v_g, n_cells: int):
    """Per-cell ``(cnt, mean, cm2, cm3, cm4)`` on the device -- the device twin of
    :func:`_per_cell_moments_stable` (host). Two ``resident_bincount`` passes: pass 1 gets ``cnt``/``mean``
    (a plain additive sum, safe from cancellation); pass 2 scatter-adds CENTERED powers
    ``(x-mean_c)**2/3/4`` directly, gathering each row's cell mean via ``mean[codes_g]`` (a known-size,
    sync-free gather -- same pattern as the OOF fold loop's existing ``per_s[codes_g]`` row lookup).
    Replaces the old raw-power ``(cnt, s1, s2, s3, s4)`` form: that form's skew/kurt derivation
    is catastrophically unstable on large-offset/small-scale columns -- see :func:`_derive_cell_stats`
    (host) for the confirmed failure mode this device twin shared (same arithmetic FORM, by design, for
    bit-parity -- which meant the same bug)."""
    nc = int(n_cells)
    cnt = resident_bincount(cp, codes_g, nc).astype(cp.float64, copy=False)  # Intentional float64: class/bin counts and frequencies feeding the MI formula
    s1 = resident_bincount(cp, codes_g, nc, weights=v_g, dtype=cp.float64)  # Intentional float64: per-cell sums feed the centred moments; a float32 accumulator is wrong in the 4th digit at an offset of 8500
    mean = s1 / cp.maximum(cnt, 1.0)
    mean_row = mean[codes_g]
    d = v_g - mean_row
    d2 = d * d
    cm2 = resident_bincount(cp, codes_g, nc, weights=d2, dtype=cp.float64)  # Intentional float64: moment accumulator
    cm3 = resident_bincount(cp, codes_g, nc, weights=d2 * d, dtype=cp.float64)  # Intentional float64: moment accumulator
    cm4 = resident_bincount(cp, codes_g, nc, weights=d2 * d2, dtype=cp.float64)  # Intentional float64: moment accumulator
    return cnt, mean, cm2, cm3, cm4


def _per_cell_moments_stable_masked_gpu(cp, codes_g, v_safe, w, n_cells: int):
    """Per-cell ``(cnt, mean, cm2, cm3, cm4)`` over ONLY the rows where ``w != 0``, computed WITHOUT
    materialising a row index (mirrors :func:`_per_cell_moments_stable_gpu`'s two-pass scheme, masked).

    The gathered form would need ``idx = cp.where(mask)`` - a blocking D2H sync to size the index. Instead
    scatter-add the FULL arrays with a 0/1 row weight ``w``: an excluded row's ``d2 * w`` contributes exactly
    ``0.0`` to its cell (floating-point identity -- ``v_safe``/``mean_row`` are both already finite, so
    ``d = v_safe - mean_row`` is finite and ``d2 * 0.0`` is exactly ``0.0``, never ``inf * 0 = nan``), so the
    moments are ULP-identical to the gathered version but no index / gather-by-mask / sync is needed.
    ``v_safe`` MUST already be finite everywhere (the caller zeroes non-finite entries once via
    ``cp.where(finite, v, 0.0)``).

    CENTERED moments are NOT additive across row subsets, so unlike the old raw-power form this masked TRAIN
    pass cannot be derived from a cached FULL pass minus a TEST pass -- it always recomputes directly on the
    masked TRAIN rows (mirrors the host OOF fold loop's identical correctness-over-the-old-optimization
    tradeoff, see ``fit_binned_numeric_agg`` in ``_binned_numeric_agg_fe.py``).
    """
    from ._cell_moments_kernel import masked_cell_moments

    fused = masked_cell_moments(cp, codes_g, v_safe, w, n_cells)
    if fused is not None:
        return fused
    return _per_cell_moments_stable_masked_scatter_gpu(cp, codes_g, v_safe, w, n_cells)


def _per_cell_moments_stable_masked_scatter_gpu(cp, codes_g, v_safe, w, n_cells: int):
    """Scatter-add form of :func:`_per_cell_moments_stable_masked_gpu` (one global-atomic launch per moment); the fallback when the fused kernels do not apply."""
    nc = int(n_cells)
    cnt = resident_bincount(cp, codes_g, nc, weights=w, dtype=cp.float64)  # Intentional float64: moment accumulator
    s1 = resident_bincount(cp, codes_g, nc, weights=v_safe * w, dtype=cp.float64)  # Intentional float64: moment accumulator
    mean = s1 / cp.maximum(cnt, 1.0)
    mean_row = mean[codes_g]
    d = v_safe - mean_row
    d2 = d * d
    cm2 = resident_bincount(cp, codes_g, nc, weights=d2 * w, dtype=cp.float64)  # Intentional float64: moment accumulator
    cm3 = resident_bincount(cp, codes_g, nc, weights=d2 * d * w, dtype=cp.float64)  # Intentional float64: moment accumulator
    cm4 = resident_bincount(cp, codes_g, nc, weights=d2 * d2 * w, dtype=cp.float64)  # Intentional float64: moment accumulator
    return cnt, mean, cm2, cm3, cm4


# cupy.fuse kernel cache (cProfile-driven): _stats_from_moments_gpu was the #1 host hotspot
# (0.588s tottime / 100 calls) - its cost is HOST issue-time for the ~10-20 small cupy elementwise launches
# it fired per call (mean, safe/m2/std, the per-stat m3/m4 chains + two cp.where guards each). Each stat's
# per-cell formula is a pure elementwise chain over the (n_cells,) moment arrays, so cupy.fuse collapses the
# WHOLE chain of a stat into ONE fused kernel launch. Each fused body is a 1:1 transcription of the exact same
# arithmetic + the same cp.where(std>1e-9)/cp.where(m2>1e-12) guards + the same cp.where(cnt>0,...,nan) empty-cell
# NaN as the pre-fusion code - the fused op order can only re-associate at the last ULP (nvcc FMA), inside the
# 1e-10 selection band. Built lazily from the passed cp (never imports cupy / never runs at import): the fuse
# decorator only traces python; the CUDA compile happens on first call with real arrays, on the parent's GPU.
_FUSED_STATS: Optional[dict] = None


def _get_fused_stats(cp) -> dict:
    """Lazily build + cache the per-stat cupy.fuse kernels from the passed ``cp``. Each kernel is a faithful
    transcription of the corresponding branch of the old per-op ``_stats_from_moments_gpu`` (same ops, same
    order, same guard thresholds), fused so a stat costs ONE launch instead of many."""
    global _FUSED_STATS
    if _FUSED_STATS is not None:
        return _FUSED_STATS
    nan = cp.nan

    @cp.fuse()
    def _mean_k(cnt, mean):
        """Fused per-cell mean pass-through with the empty-cell NaN guard."""
        return cp.where(cnt > 0, mean, nan)

    @cp.fuse()
    def _std_k(cnt, cm2):
        """Fused per-cell std from CENTERED moment ``cm2`` and count; NaN where the cell is empty."""
        safe = cp.maximum(cnt, 1.0)
        m2 = cp.maximum(cm2 / safe, 0.0)
        std = cp.sqrt(m2)
        return cp.where(cnt > 0, std, nan)

    @cp.fuse()
    def _skew_k(cnt, cm2, cm3):
        """Fused per-cell skewness from CENTERED moments ``cm2``/``cm3``; guards against a near-zero std denominator (returns 0.0 rather than a blown-up ratio), NaN where the cell is empty."""
        safe = cp.maximum(cnt, 1.0)
        m2 = cp.maximum(cm2 / safe, 0.0)
        std = cp.sqrt(m2)
        m3 = cm3 / safe
        raw = cp.where(std > 1e-9, m3 / std**3, 0.0)
        return cp.where(cnt > 0, raw, nan)

    @cp.fuse()
    def _kurt_k(cnt, cm2, cm4):
        """Fused per-cell excess kurtosis from CENTERED moments ``cm2``/``cm4``; guards against a near-zero variance denominator (returns 0.0), NaN where the cell is empty."""
        safe = cp.maximum(cnt, 1.0)
        m2 = cm2 / safe
        m4 = cm4 / safe
        raw = cp.where(m2 > 1e-12, m4 / (m2 * m2) - 3.0, 0.0)
        return cp.where(cnt > 0, raw, nan)

    _FUSED_STATS = {"mean": _mean_k, "std": _std_k, "skew": _skew_k, "kurt": _kurt_k}
    return _FUSED_STATS


def _stats_from_moments_gpu(cp, moments, stats: Sequence[str]) -> dict:
    """Per-cell ``{stat: cupy(n_cells)}`` from PRECOMPUTED CENTERED moments ``(cnt, mean, cm2, cm3, cm4)``
    (see :func:`_per_cell_moments_stable_gpu` / :func:`_per_cell_moments_stable_masked_gpu`). Split out of
    ``_per_cell_stats_gpu`` so a caller that shares one moment pass across several stats of the SAME
    (pair, fold) derives each stat from the cached moments instead of re-running the bincounts per stat
    (the launch-count monster the NVTX trace flagged: binagg was 37k GPU ops at 200k).

    FUSED: each stat is derived by a SINGLE cupy.fuse kernel (``_get_fused_stats``) that computes its whole
    per-cell chain in one launch, instead of ~2-4 separate elementwise launches per stat. No ``+1e-12``
    epsilon pad on the skew/kurt denominators (see :func:`_derive_cell_stats`, host, for why the pad itself
    was a second bug once cancellation was fixed)."""
    cnt, mean, cm2, cm3, cm4 = moments
    K = _get_fused_stats(cp)
    out: dict = {}
    for stat in stats:
        if stat == "mean":
            out[stat] = K["mean"](cnt, mean)
        elif stat == "std":
            out[stat] = K["std"](cnt, cm2)
        elif stat == "skew":
            out[stat] = K["skew"](cnt, cm2, cm3)
        elif stat == "kurt":
            out[stat] = K["kurt"](cnt, cm2, cm4)
        else:
            raise ValueError(f"binned_numeric_agg stat {stat!r} not supported")
    return out


def _per_cell_stats_gpu(cp, codes_g, v_g, n_cells: int, stats: Sequence[str]) -> dict:
    """Device twin of ``per_cell_stats_bincount``: per-cell ``{stat: cupy(n_cells)}`` from numerically-stable
    centered moments. Empty cells -> NaN (caller substitutes the global). Same arithmetic FORM as the host
    (so the WHERE structure / NaN placement is bit-identical); the moment VALUES differ only at ULP."""
    return _stats_from_moments_gpu(cp, _per_cell_moments_stable_gpu(cp, codes_g, v_g, n_cells), stats)


_OOF_GATHER_KERNEL = None


def _oof_gather_kernel(cp):
    """Lazily built elementwise kernel: out[i] = table[idx[i]] where finite, else the global fallback (one pass over the rows)."""
    global _OOF_GATHER_KERNEL
    if _OOF_GATHER_KERNEL is None:
        _OOF_GATHER_KERNEL = cp.ElementwiseKernel(
            # Intentional float64: per-bin aggregate sums/means and the values binned against float64 edges (bin assignment must match the host)
            "int64 idx, raw float64 table, float64 fallback",
            # Intentional float64: the gathered OOF column keeps the table's width (see above)
            "float64 out",
            "double v = table[idx]; out = isfinite(v) ? v : fallback;",
            "binagg_oof_gather",
        )
    return _OOF_GATHER_KERNEL


_OOF_GATHER_INTO_KERNELS: dict = {}
_OOF_GATHER_INTO_KERNELS_LOCK = threading.Lock()


def _oof_gather_into_kernel(cp, out_dtype):
    """Elementwise kernel of the gather above that writes the cast result into a caller-owned output of ``out_dtype`` (float32 or double): one launch per column
    where gather-then-assign was two (the gather, then a double -> block-dtype copy), and no double temporary per column."""
    key = cp.dtype(out_dtype).name
    with _OOF_GATHER_INTO_KERNELS_LOCK:
        kern = _OOF_GATHER_INTO_KERNELS.get(key)
        if kern is not None:
            return kern
        ctype = {"float32": "float", "float64": "double"}[key]  # Intentional float64: the statistic is computed in double
        kern = cp.ElementwiseKernel(
            # Intentional float64: the stat table and the fallback keep the table's width; only the written column takes the block dtype
            "int64 idx, raw float64 table, float64 fallback",
            f"{key} out",
            f"double v = table[idx]; out = ({ctype})(isfinite(v) ? v : fallback);",
            f"binagg_oof_gather_into_{key}",
        )
        _OOF_GATHER_INTO_KERNELS[key] = kern
    return kern


_OOF_GATHER_MULTI_SRC = r"""
// dtype-ok: Intentional float64, reviewed 2026-11-20: ``fallback`` is the per-column fallback value row, a float64 array the host builds explicitly (the gathered table values it stands in for are float64).
extern "C" __global__ void binagg_oof_gather_multi(const unsigned long long* __restrict__ idx_ptrs, const unsigned long long* __restrict__ tab_ptrs, const {REAL}* __restrict__ fallback,
                                                   const long long n, const int ncols, const long long col_stride, const long long row_stride, OUT_T* __restrict__ out) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * (long long)ncols) return;
    const int c = (int)(t / n);
    const long long i = t - (long long)c * n;
    const long long* idx = (const long long*)idx_ptrs[c];
    const {REAL}* table = (const {REAL}*)tab_ptrs[c];
    const {REAL} v = table[idx[i]];
    out[c * col_stride + i * row_stride] = (OUT_T)(isfinite(v) ? v : fallback[c]);
}
"""
_OOF_GATHER_MULTI_KERNELS: dict = {}


def kernel_oof_gather_multi(cp: Any, real: Any) -> Any:
    """``binagg_oof_gather_multi`` for the output type ``real`` (float32 or double): every column of the OOF block in one launch, each column reading its own stat table through its own row index
    (compile point of the launch and of the register-pressure registry)."""
    key = cp.dtype(real).name
    with _OOF_GATHER_INTO_KERNELS_LOCK:
        kern = _OOF_GATHER_MULTI_KERNELS.get(key)
        if kern is None:
            # Intentional float64: maps the output dtype key to its CUDA C type, both of which the caller selects
            kern = cp.RawKernel(_OOF_GATHER_MULTI_SRC.replace("OUT_T", {"float32": "float", "float64": "double"}[key]).replace("{REAL}", "double"), "binagg_oof_gather_multi")
            _OOF_GATHER_MULTI_KERNELS[key] = kern
    return kern


def _oof_gather_columns_multi(cp, block, pending: list, column_major: bool) -> None:
    """Write every column of ``block`` in ONE launch. ``pending[j]`` is ``(row_index, table, fallback)`` of block column ``j`` (all columns, in order): the value of :func:`_oof_gather_into_kernel` per
    column (``table[idx]`` where finite, else the fallback, cast to the block type), about 8000 launches fewer a fit at 100000 rows."""
    from pyutilz.performance.gpu_hw_launch import block_size_for

    ncols = len(pending)
    n = int(pending[0][0].shape[0])
    ptrs = np.empty((2, ncols), dtype=np.uint64)
    fb = np.empty(ncols, dtype=np.float64)  # Intentional float64: the fallback keeps the table's width
    for j, (row_index, table, fallback) in enumerate(pending):
        ptrs[0, j] = int(row_index.data.ptr)
        ptrs[1, j] = int(table.data.ptr)
        fb[j] = fallback
    dev = cp.asarray(np.ascontiguousarray(ptrs))  # one upload for the pointers of every column
    kern = kernel_oof_gather_multi(cp, block.dtype)
    total = n * ncols
    threads = block_size_for(kern, work_items=total)
    col_stride, row_stride = (n, 1) if column_major else (1, ncols)
    kern(((total + threads - 1) // threads,), (threads,), (dev[0], dev[1], cp.asarray(fb), np.int64(n), np.int32(ncols), np.int64(col_stride), np.int64(row_stride), block))


def _value_bytes(value: Any) -> int:
    """Bytes of the arrays in a cache value (arrays, tuples and dicts of them; other objects count zero)."""
    if hasattr(value, "nbytes"):
        return int(value.nbytes)
    if isinstance(value, (tuple, list)):
        return sum(_value_bytes(v) for v in value)
    if isinstance(value, dict):
        return sum(_value_bytes(v) for v in value.values())
    return 0


class _BytesLRU(OrderedDict):
    """A dict that keeps its values' arrays under ``budget`` bytes by dropping the least recently used entries (always keeping the newest one)."""

    _REMEASURE_EVERY = 16

    def __init__(self, budget: int) -> None:
        super().__init__()
        self._budget = int(budget)
        self._sizes: dict = {}
        self._sets = 0

    def get(self, key: Any, default: Any = None) -> Any:
        """The value of ``key``, marked as the most recently used."""
        if key in self:
            self.move_to_end(key)
            return super().__getitem__(key)
        return default

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        self.move_to_end(key)
        # Walking every cached value on each insert was quadratic in the entry count (a quarter of the family's wall at 100k rows). The size of the new value is measured once; the entries'
        # sizes are re-measured (they can grow after insertion: the pair cache holds per-fold dicts that fill later) when the running total says the budget is exceeded, and every
        # ``_REMEASURE_EVERY`` inserts.
        self._sizes[key] = _value_bytes(value)
        self._sets += 1
        if sum(self._sizes.values()) <= self._budget and self._sets % self._REMEASURE_EVERY:
            return
        self._sizes = {k: _value_bytes(v) for k, v in self.items()}
        while len(self) > 1 and sum(self._sizes.values()) > self._budget:
            old, _ = self.popitem(last=False)  # evict-ok: the entry is rebuilt from its column when asked for again
            self._sizes.pop(old, None)

    def popitem(self, last: bool = True) -> Any:
        """Remove and return an entry, keeping the size table in step."""
        key, value = super().popitem(last=last)
        self._sizes.pop(key, None)
        return key, value


def _device_cache_budget(cp: Any) -> int:
    """A fifth of the device's memory for each of the build's column caches (1 GB without device information)."""
    try:
        return int(0.2 * cp.cuda.Device().mem_info[1])
    except Exception as exc:  # no device information: a fixed budget
        logger.debug("device memory query failed (%r); using a fixed 1 GB cache budget", exc)
        return 1 << 30


def _row_cell_index(cp, code_cache: dict, gcol, fold_g, codes_g, n_cells: int):
    """Per-row flat index ``fold * n_cells + cell`` into a ``(n_folds, n_cells)`` stat table, shared by every column of the same group column."""
    key = ("rowidx", gcol)
    idx = code_cache.get(key)
    if idx is None:
        idx = fold_g * n_cells + codes_g
        code_cache[key] = idx
    return idx


def _oof_column_gather(cp, per_fold_stats: list, row_index, fallback: float):
    """The OOF column in ONE pass: row ``i`` takes the stat of its own fold's train-fold cell table at its cell code, or ``fallback`` where that cell was empty.

    Equal to the per-fold loop (:func:`_oof_column_foldloop`: gather at every row's code, select this fold's test rows, empty cell -> fallback) value for value, because every row
    belongs to exactly one fold, but it replaces ``n_folds`` rounds of gather + isfinite + two wheres over all rows by a single gather from the stacked ``(n_folds, n_cells)`` table.
    """
    table = cp.ascontiguousarray(cp.stack(per_fold_stats, axis=0))
    return _oof_gather_kernel(cp)(row_index, table.reshape(-1), float(fallback))


def _oof_column_from_table(cp, table, row_index, fallback: float):
    """The OOF column from a contiguous ``(n_folds, n_cells)`` stat table: one gather, no stacking (the table already has the fold rows in place)."""
    return _oof_gather_kernel(cp)(row_index, table.reshape(-1), float(fallback))


def _pair_fold_stat_tables(cp, codes_g, v_safe, finite_f, fold_g, n_folds: int, n_cells: int, stats: Sequence[str]) -> dict:
    """``{stat: (n_folds, n_cells) table}`` of a (group, aggregate) pair: row ``f`` is the stat of the cells over fold ``f``'s TRAIN rows (NaN where the cell is empty there).

    The moments of all folds come from two launches (``fold_cell_moments``) and every stat is one fused elementwise launch over the whole table. When the kernels do not apply (too many
    cells for shared memory, or no support) the per-fold moments are computed one fold at a time and stacked ONCE per pair."""
    from ._cell_moments_kernel import fold_cell_moments

    moments = fold_cell_moments(cp, codes_g, v_safe, finite_f, fold_g, n_folds, n_cells)
    if moments is None:
        per_fold = []
        for f in range(n_folds):
            w = cp.where(fold_g != f, finite_f, 0.0)
            per_fold.append(_per_cell_moments_stable_masked_gpu(cp, codes_g, v_safe, w, n_cells))
        moments = tuple(cp.ascontiguousarray(cp.stack([m[k] for m in per_fold], axis=0)) for k in range(5))
    return _stats_from_moments_gpu(cp, moments, stats)


def build_binagg_oof_matrix_gpu(
    cp: Any,
    X: pd.DataFrame,
    col_specs: Sequence[dict],
    fold_ids: np.ndarray,
    n_folds: int,
    column_major: bool = False,
    out_dtype: Any = None,
) -> Any:
    """Build the OOF binned-aggregate candidate matrix ON the device, one column per ``col_specs`` entry, in
    the GIVEN order. Reproduces ``fit_binned_numeric_agg``'s OOF loop on device from resident operand columns.

    ``col_specs`` is a list of per-output dicts ``{name, group_col, agg_col, stat, edges, global}`` (exactly the
    recipe fields) - the columns the host ``feat_df`` carries, in the SAME order. ``fold_ids`` is the
    host-generated OOF fold-id vector (uploaded once). Returns an (n, K) cupy matrix at ``out_dtype`` (the relaxed candidate dtype by default) whose columns are
    the device OOF reconstructions, structurally bit-identical to the host (same codes, same per-fold gather,
    same global fallback); the per-cell moment VALUES differ only at ULP.

    Operands (the two raw columns per pair, y is NOT needed here) ride through the resident-operand cache so each
    distinct raw column uploads ONCE per fit. The candidate matrix itself is device-born + transient (NOT
    cached)."""
    from ._fe_resident_operands import resident_operand

    n = len(X)
    fold_g = resident_operand(np.ascontiguousarray(fold_ids, dtype=np.int64), "binagg_foldids", dtype=np.int64)
    nf = int(n_folds)

    # Per group column the codes / n_cells are SHARED across its agg columns + stats -> compute once, keyed on
    # the group column name. Per (group, agg) the finite mask + train moments per fold are shared across its
    # stats -> compute once, keyed on (group, agg). The per-stat gather/fallback is the only per-column work.
    # the three caches are bounded in device bytes: per column they hold int64 codes (80 MB at 10 million rows) and four float64 operand arrays (about 250 MB), which on a
    # 4 GB card ran a 10M fit out of memory; an evicted entry is rebuilt from its column, so the values do not change
    budget = _device_cache_budget(cp)
    code_cache: dict = _BytesLRU(budget)  # gcol -> (codes_g, n_cells)
    pair_cache: dict = _BytesLRU(budget)  # (gcol, acol) -> (av_g, finite_g, v_safe, finite_f, per-fold moments/stat cache)
    acol_cache: dict = _BytesLRU(budget)  # acol -> (av_g, finite_g, v_safe, finite_f): the aggregated column's device operands, shared by every group column

    # Stats requested per (group, agg) pair -> derive ALL of a pair's stats from the shared per-fold moments in
    # ONE _stats_from_moments_gpu pass (was one call per (pair, fold, stat): mean/std/skew/kurt each derived by a
    # SEPARATE call, so the shared safe/mean was recomputed per stat and the std block re-ran for every one of the
    # high-moment stats). Same arithmetic (each stat's raw derivation is per-cell independent), just fewer launches.
    pair_stats: dict = {}
    for spec in col_specs:
        _sl = pair_stats.setdefault((spec["group_col"], spec["agg_col"]), [])
        if spec["stat"] not in _sl:
            _sl.append(spec["stat"])

    from ._hermite_fe_mi import relaxed_candidate_dtype as _relaxed_dt

    dt = _relaxed_dt(cp) if out_dtype is None else out_dtype
    # The block is allocated once and each candidate column is cast and written into it as it is built: collecting the float64 columns and stacking them held about three times the block at the peak (1.8 GB of a 1.9 GB pool at 100000 rows).
    n_out = len(col_specs)
    block = cp.empty((n_out, n) if column_major else (n, n_out), dtype=dt) if n_out else None
    pending: list = []  # (row_index, table, fallback) of the columns written by the one fused launch after the loop
    for out_i, spec in enumerate(col_specs):
        gcol = spec["group_col"]
        acol = spec["agg_col"]
        stat = spec["stat"]
        glob = float(spec["global"])

        cc = code_cache.get(gcol)
        if cc is None:
            # Intentional float64: per-bin aggregate sums/means and the values binned against float64 edges (bin assignment must match the host)
            # Intentional float64: group values are binned at float64, since float32 collapses nearby values onto one edge.
            gvals = np.asarray(X[gcol].to_numpy(), dtype=np.float64)
            edges = np.asarray(spec["edges"], dtype=np.float64)  # Intentional float64: bin-edge / cut vector, compared against values at full precision
            # Intentional float64: per-bin aggregate sums/means and the values binned against float64 edges (bin assignment must match the host)
            gvals_g = resident_operand(np.ascontiguousarray(gvals), ("binagg_g", gcol), dtype=cp.float64)  # Intentional float64: device operands match the host double-precision binning and accumulation
            # Intentional float64: bin-edge / cut vector, compared against values at full precision
            edges_g = resident_operand(np.ascontiguousarray(edges), ("binagg_edges", gcol), dtype=cp.float64)  # Intentional float64: device operands match the host double-precision binning and accumulation
            codes_g = cp.searchsorted(edges_g, gvals_g, side="right").astype(cp.int64)
            # n_cells from the edge count, not int(codes_g.max()) (a D2H sync): searchsorted(side="right")
            # yields codes in [0, len(edges)], so len(edges)+1 is the exact upper bound. Any trailing empty
            # cell contributes zero to every moment -> stats identical.
            n_cells = int(edges_g.size) + 1
            cc = (codes_g, n_cells)
            code_cache[gcol] = cc
        codes_g, n_cells = cc

        pc = pair_cache.get((gcol, acol))
        if pc is None:
            # the aggregated column's device operands depend on the column only, so every group column of the same aggregated column shares them
            ac = acol_cache.get(acol)
            if ac is None:
                # Intentional float64: per-bin aggregate sums/means and the values binned against float64 edges (bin assignment must match the host)
                # Intentional float64: value columns accumulate in float64, matching the host per-cell statistics.
                av = np.asarray(X[acol].to_numpy(), dtype=np.float64)
                # Intentional float64: per-bin aggregate sums/means and the values binned against float64 edges (bin assignment must match the host)
                av_g = resident_operand(np.ascontiguousarray(av), ("binagg_a", acol), dtype=cp.float64)  # Intentional float64: device operands match the host double-precision binning and accumulation
                finite_g = cp.isfinite(av_g)
                # v_safe: non-finite entries zeroed once so the masked scatter-add never forms inf*0=nan on the
                # rows excluded by the 0/1 weight (the weight already carries finite_g, so their contribution is 0).
                v_safe = cp.where(finite_g, av_g, 0.0)
                finite_f = finite_g.astype(cp.float64)  # Intentional float64: class/bin counts and frequencies feeding the MI formula
                ac = acol_cache[acol] = (av_g, finite_g, v_safe, finite_f)
            av_g, finite_g, v_safe, finite_f = ac
            _fold_stat_cache_new: dict = {}
            pc = (av_g, finite_g, v_safe, finite_f, _fold_stat_cache_new)
            pair_cache[(gcol, acol)] = pc
        av_g, finite_g, v_safe, finite_f, fold_stat_cache = pc

        # OOF: init the whole column to the global fallback, then overwrite each fold's TEST rows with the
        # train-fold per-cell stat (global where the cell was empty in train). Structurally identical to host.
        # LAUNCH-BATCHED (NVTX-driven): the fold caches are keyed so the expensive device work runs
        # ONCE per reuse unit - raw MOMENTS *and all of the pair's stats* per (pair, fold), derived in a SINGLE
        # _stats_from_moments_gpu pass shared by ALL of the pair's stat columns (was per (fold, stat): the same 5
        # bincounts re-ran for each of the pair's 4 stat columns = 4x the launches, and each per-stat call
        # re-derived the shared safe/mean + std), test indices/codes per (gcol, fold) shared by every pair of that
        # group column, train indices per (pair, fold). Values ULP-identical (same bincounts, same gathers/stat
        # arithmetic - just cached).
        # Fully sync-free OOF loop: train moments via masked scatter-add (no row index), test-row overwrite via
        # a full-length gather + elementwise select (no test index). The whole fold loop stays resident - no
        # cp.where, no per-fold D2H. A degenerate fold (no finite train rows) needs no special case: its 0/1
        # weight is all-zero, so every cell count is 0, _stats_from_moments emits NaN, and the isfinite select
        # below leaves those test rows at the global fallback - exactly the old degenerate branch.
        _pstats = pair_stats[(gcol, acol)]
        tables = fold_stat_cache.get("tables")
        if tables is None:
            tables = _pair_fold_stat_tables(cp, codes_g, v_safe, finite_f, fold_g, nf, n_cells, _pstats)
            fold_stat_cache["tables"] = tables
        row_index = _row_cell_index(cp, code_cache, gcol, fold_g, codes_g, n_cells)
        assert block is not None  # allocated before the first column is written
        if cp.dtype(dt).name in ("float32", "float64"):  # Intentional float64: the statistic is computed in double
            # the cast column goes into its place in the block by the one launch after the loop (the columns ARE the rows of the (K, n) block when column_major: nothing to transpose)
            pending.append((row_index, tables[stat].reshape(-1), glob))
            continue
        oof = _oof_column_from_table(cp, tables[stat], row_index, glob)
        if column_major:
            block[out_i] = oof  # the assignment casts to ``dt``
        else:
            block[:, out_i] = oof

    if block is None:
        return cp.empty((0, n) if column_major else (n, 0), dtype=dt)
    if pending:
        _oof_gather_columns_multi(cp, block, pending, column_major)
    return block


def _device_perms_min_rows() -> int:
    """Rows from which the binned-agg null draws its permutations on the device (``MLFRAME_BINAGG_DEVICE_PERMS_MIN_ROWS``, default 2 million; 0 always, a huge value never)."""
    import os

    raw = os.environ.get("MLFRAME_BINAGG_DEVICE_PERMS_MIN_ROWS", "2000000")
    try:
        return int(raw)
    except ValueError:
        log_throttle(logger, "binagg_device_perms_min_rows_invalid", logging.WARNING, "MLFRAME_BINAGG_DEVICE_PERMS_MIN_ROWS=%r is not an integer; using the default 2000000", raw)
        return 2_000_000


def _batched_null_max(cp: Any, mat_gpu: Any, y_gpu: Any, _yi: np.ndarray, _ymin: int, _ncls: int, nbins: int, rng: Any) -> "Optional[np.ndarray]":
    """The per-permutation maxima of :func:`_binagg_null_calibrated_floor` with every permutation scored in one launch per block (``_null_max_perm_gpu``): the same
    permutations in the same order, the same candidate edges, equal MI. ``None`` when that path does not apply or fails (the caller loops one launch per permutation)."""
    import os

    if os.environ.get("MLFRAME_BINAGG_NULL_BATCHED", "1").strip() == "0":
        return None
    try:
        from ._hermite_fe_mi import _resident_mi_candidates, _shifted_y_cached
        from ._null_max_perm_gpu import PermutationBlocks, null_max_mi_perms_gpu
        from ._unified_fe_gate import _LOCAL_GATE_NULL_PERMUTATIONS

        # the same permutations in the same order as the eager stack drew them, but one block at a time (the stack was 16 GB at 10 million rows)
        n_rows = int(_yi.size)
        rng_tag = repr(rng.bit_generator.state)  # the generator's state before any draw: equal states draw equal permutations
        if n_rows >= _device_perms_min_rows():
            # long frames: the host draw (0.6 s per permutation of 10 million rows, one thread, the device idle) is the cost of this null; the permutations are drawn on the
            # device from one seed taken from ``rng`` (0.12 s each). They are other permutations than the host stream's, so the null maxima differ by permutation noise.
            dev_rs = cp.random.RandomState(int(rng.integers(0, 2**62)))
            perms = PermutationBlocks(lambda _i: dev_rs.permutation(n_rows), _LOCAL_GATE_NULL_PERMUTATIONS)
        else:
            perms = PermutationBlocks(lambda _i: rng.permutation(n_rows), _LOCAL_GATE_NULL_PERMUTATIONS)
        try:
            _x, _is_cm, x_cm, interior = _resident_mi_candidates(mat_gpu, int(nbins), keep_dtype=True, relax_binning=True, x_is_cm=True)
            y0 = y_gpu.astype(cp.int64)
            y_shift = _shifted_y_cached(y0, int(_ymin)) if _ymin else y0
            # the caller passes a freshly seeded generator, so every block of candidates is scored against the same permutations: the packed labels are reused across blocks
            from mlframe.utils.disk_cache import hash_array_content

            labels_key = ("binagg", hash_array_content(np.ascontiguousarray(_yi)), int(_ymin), int(_ncls), n_rows >= _device_perms_min_rows(), _LOCAL_GATE_NULL_PERMUTATIONS, rng_tag)
            return null_max_mi_perms_gpu(cp, x_cm, interior, y_shift, perms, int(nbins), int(_ncls), labels_key=labels_key)
        finally:
            if perms.drawn():
                perms.drain()  # the generator advances exactly as the eager stack advanced it, whatever happened above
            # with every block taken from the packed-label cache nothing was drawn: the caller's generator is a fresh one per call (``_binagg_null_max_vector``), and
            # drawing 39 permutations only to advance it would cost what the cache saves
    except Exception as exc:
        log_throttle(logger, "binagg_batched_null_fallback", logging.WARNING, "batched binagg null failed (%s); one launch per permutation", exc)
        return None


def _binagg_null_calibrated_floor(cp: Any, mat_gpu: Any, y_gpu: Any, _yi: np.ndarray, _ymin: int, _ncls: int, nbins: int, floor: float) -> float:
    """Raise the MI noise ``floor`` to the 95th percentile of the per-permutation maximum candidate MI (:func:`_binagg_null_max_vector`)."""
    return max(float(floor), float(np.quantile(_binagg_null_max_vector(cp, mat_gpu, y_gpu, _yi, _ymin, _ncls, nbins), 0.95)))


def _binagg_null_max_vector(cp: Any, mat_gpu: Any, y_gpu: Any, _yi: np.ndarray, _ymin: int, _ncls: int, nbins: int) -> np.ndarray:
    """The per-permutation maximum candidate MI of the ``(K, n)`` block ``mat_gpu``; the permutations come from a fresh ``default_rng(0)`` on every call, so the
    element-wise ``fmax`` of the vectors of column blocks is the vector of the whole matrix.

    Family-wise calibration, identical to ``_unified_fe_gate.local_mi_gate``: y is permuted on the device and each
    permutation's maximum candidate MI is recorded (candidates are binned without the target).
    """
    from ._hermite_fe_mi import _plugin_mi_classif_batch_cuda_resident
    from ._unified_fe_gate import _LOCAL_GATE_NULL_PERMUTATIONS

    _rng = np.random.default_rng(0)
    batched = _batched_null_max(cp, mat_gpu, y_gpu, _yi, _ymin, _ncls, nbins, np.random.default_rng(0))
    if batched is not None:
        return np.asarray(batched, dtype=np.float64)  # Intentional float64: statistic vector (null max)
    # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    _null_max = np.empty(_LOCAL_GATE_NULL_PERMUTATIONS, dtype=np.float64)
    # The shuffles cross the bus a few per transfer (as many as fit a 32 MB host buffer), drawn in the same order as one per permutation.
    _step = max(1, min(_LOCAL_GATE_NULL_PERMUTATIONS, (32 << 20) // (8 * max(_yi.size, 1))))
    _perm_blk = cp.zeros((0, 0), dtype=cp.int64)
    # The candidates do not depend on the target: their working-dtype matrix and quantile edges are prepared by the first permutation and reused by the rest.
    _candidate_cache: dict = {}
    for _b in range(_LOCAL_GATE_NULL_PERMUTATIONS):
        if _b % _step == 0:
            _perm_blk = cp.asarray(np.stack([_rng.permutation(_yi.size) for _ in range(min(_step, _LOCAL_GATE_NULL_PERMUTATIONS - _b))]))
        _perm = _perm_blk[_b % _step]
        _null_max[_b] = float(
            np.nanmax(
                np.asarray(
                    _plugin_mi_classif_batch_cuda_resident(
                        mat_gpu,
                        y_gpu[_perm],
                        int(nbins),
                        y_min=_ymin,
                        n_classes=_ncls,
                        relax_binning=True,
                        keep_dtype=True,
                        x_is_cm=True,
                        candidate_cache=_candidate_cache,
                    ),
                    dtype=np.float64,  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
                )
            )
        )
    return _null_max


def _binned_column_specs(cand_cols: list, recipes: dict) -> Optional[list]:
    """Return one device-build spec per candidate column from its recipe, or ``None`` when any column lacks the recipe fields needed to rebuild it on device."""
    # Every emitted feat column MUST have a recipe carrying its operand basis; if any is missing the caller falls back to
    # the host gate (we cannot reconstruct it device-born).
    col_specs = []
    for c in cand_cols:
        r = recipes.get(c) if isinstance(recipes, dict) else None
        if not r or "group_col" not in r or "agg_col" not in r or "edges" not in r or "global" not in r:
            return None
        col_specs.append(
            {
                "name": c,
                "group_col": r["group_col"],
                "agg_col": r["agg_col"],
                "stat": r.get("stat"),
                "edges": r["edges"],
                "global": r["global"],
            }
        )
    return col_specs


def _binagg_candidate_block(cp: Any, k: int, n: int, itemsize: int) -> int:
    """Candidates per device block of the binned-aggregate gate: all of them while the ``(k, n)`` matrix takes at most a sixth of what the pool can still hand out
    (the matrix, its binned copy and the MI kernels' scratch), else fewer; ``MLFRAME_BINAGG_GATE_BLOCK`` forces a block size."""
    import os

    forced = os.environ.get("MLFRAME_BINAGG_GATE_BLOCK", "").strip()
    if forced.isdigit() and int(forced) > 0:
        return int(forced)
    try:
        pool = current_memory_pool(cp)
        free = int(cp.cuda.Device().mem_info[0]) + int(pool.free_bytes())
        limit = int(pool.get_limit() or 0)
        if limit:
            free = min(free, max(0, limit - int(pool.used_bytes())))
    except Exception as exc:
        logger.debug("binned-aggregate gate block: device memory unreadable (%r); one block of every candidate", exc)
        return max(1, int(k))
    return max(1, min(int(k), (free // 6) // max(1, int(n) * int(itemsize))))


def _binagg_device_scores(cp: Any, raw_X: pd.DataFrame, col_specs: list, y_bin: Any, n: int, n_folds: int, random_state: int, nbins: int) -> tuple:
    """``(per-block candidate MI list, per-permutation null maximum or None)`` of the binned-aggregate candidates, built and scored on the device in column blocks."""
    from ._hermite_fe_mi import _plugin_mi_classif_batch_cuda_resident
    from ._fe_resident_operands import resident_operand

    fold_ids = binagg_fold_ids(n, n_folds, random_state)
    from ._hermite_fe_mi import relaxed_candidate_dtype

    _yi = np.ascontiguousarray(np.asarray(y_bin)).astype(np.int64).ravel()
    y_gpu = resident_operand(_yi, "y_mi_classif", dtype=np.int64)
    _ymin = int(_yi.min()) if _yi.size else 0
    _ncls = (int(_yi.max()) - _ymin + 1) if _yi.size else 1
    _dt = relaxed_candidate_dtype(cp)
    block = _binagg_candidate_block(cp, len(col_specs), n, np.dtype(_dt).itemsize)
    mi_parts: list = []
    null_vec = None
    # Candidates in column blocks when the whole (K, n) matrix would not fit the pool (1M rows): each candidate's MI depends only on its column. Family-wise
    # calibration, identical to ``_unified_fe_gate.local_mi_gate``: the floor is raised to the 95th percentile of the per-permutation maximum MI over all the
    # candidates (y permuted on the device; candidates binned without the target), and that maximum is the fmax of the blocks' (the same permutations in every block).
    for s0 in range(0, len(col_specs), block):
        mat_gpu = build_binagg_oof_matrix_gpu(cp, raw_X, col_specs[s0 : s0 + block], fold_ids, n_folds, column_major=True, out_dtype=_dt)  # (k, n)
        if mat_gpu.shape[0] == 0:
            continue
        mi_parts.append(
            np.asarray(
                _plugin_mi_classif_batch_cuda_resident(mat_gpu, y_gpu, int(nbins), y_min=_ymin, n_classes=_ncls, relax_binning=True, keep_dtype=True, x_is_cm=True),
                dtype=np.float64,  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
            )
        )
        if len(col_specs) >= 2 and _yi.size > 0:
            part = _binagg_null_max_vector(cp, mat_gpu, y_gpu, _yi, _ymin, _ncls, int(nbins))
            null_vec = part if null_vec is None else np.fmax(null_vec, part)
        del mat_gpu
    return mi_parts, null_vec


def local_mi_gate_binagg_resident(
    feat_df: pd.DataFrame,
    y: Any,
    raw_X: pd.DataFrame,
    recipes: dict,
    *,
    n_folds: int = 5,
    random_state: int = 0,
    top_k: Optional[int] = None,
    nbins: int = 10,
    mad_mult: float = 3.5,
    floor: Optional[float] = None,
    reject_sink: Optional[Callable[..., None]] = None,
    cand_cols: Optional[list] = None,
    n_rows: Optional[int] = None,
) -> Optional[list]:
    """DEVICE-BORN resident twin of ``_unified_fe_gate.local_mi_gate`` for the binned-aggregate family.

    Builds the OOF ``feat_df`` matrix ON the device from the SMALL resident operand columns (collapsing the
    ~192 MB host matrix upload at ``_binned_numeric_agg_fe.py:360``) and scores per-column MI with the SAME
    percentile-edge resident plug-in MI ``_plugin_mi_classif_batch_cuda_resident`` the host STRICT path uses
    (NO estimator switch). Returns the survivor column-name list (descending MI), IDENTICAL contract to
    ``local_mi_gate``, OR ``None`` on any cupy failure / no-cupy / non-strict so the caller falls back to the
    exact host gate (byte-identical default path untouched).

    The MI noise FLOOR is computed on the host exactly as ``local_mi_gate`` does (``raw_mi_noise_floor`` over
    raw_X) - that path is the small raw matrix already routed through STRICT ``_mi_classif_batch`` and is NOT
    the collapsed upload; reproducing it host-side keeps the floor (and thus the keep/drop decision) identical."""
    try:
        import cupy as cp
    except ImportError as _exc:
        logger.debug("local_mi_gate_binagg_resident fell back to its default after %s", type(_exc).__name__)
        return None
    # ``cand_cols`` / ``n_rows`` let the DEVICE-BORN caller (binned_numeric_agg_with_recipes' recipes-only path)
    # gate WITHOUT materialising the host OOF feat_df - it fits recipes-only, gates from those recipes here, then
    # builds the OOF for the FEW survivors. When a ``feat_df`` is supplied (the host callers) both are derived
    # from it exactly as before.
    if feat_df is not None:
        if not isinstance(feat_df, pd.DataFrame) or feat_df.shape[1] == 0:
            return []
        cand_cols = [c for c in feat_df.columns if pd.api.types.is_numeric_dtype(feat_df[c])]
        n = len(feat_df)
    else:
        cand_cols = list(cand_cols or [])
        n = int(n_rows) if n_rows is not None else 0
    if not cand_cols or n <= 0:
        return []
    col_specs = _binned_column_specs(cand_cols, recipes)
    if col_specs is None:
        return None

    from ._unified_fe_gate import raw_mi_noise_floor, _coerce_y_classes

    if floor is None:
        floor = raw_mi_noise_floor(raw_X, y, nbins=nbins, mad_mult=mad_mult) if raw_X is not None else 0.0
    y_bin = _coerce_y_classes(y)

    try:
        mi_parts, null_vec = _binagg_device_scores(cp, raw_X, col_specs, y_bin, n, n_folds, random_state, nbins)
        if not mi_parts:
            return []
        cand_mi = np.concatenate(mi_parts)
        if null_vec is not None:
            floor = max(float(floor), float(np.quantile(null_vec, 0.95)))
    except Exception as _exc:
        log_throttle(logger, "binagg_resident_gate_fallback", logging.WARNING, "device-born binned-aggregate gate failed (%s: %s); using the host gate", type(_exc).__name__, _exc)
        return None

    # Keep/rank IDENTICAL to local_mi_gate: floor -> survivors -> sort by MI desc -> top_k.
    scored = [(col, float(cand_mi[j])) for j, col in enumerate(cand_cols) if np.isfinite(cand_mi[j]) and cand_mi[j] >= floor]
    if reject_sink is not None:
        for j, col in enumerate(cand_cols):
            _mi = cand_mi[j]
            if not np.isfinite(_mi) or _mi < floor:
                try:
                    reject_sink(
                        gate="marginal_uplift_floor",
                        candidate=str(col),
                        operands=None,
                        operator="unified_local_mi_gate",
                        observed=float(_mi),
                        threshold=float(floor),
                        reason=(
                            "unified local-MI abs-MAD floor: MI below med+k*MAD raw noise floor"
                            if np.isfinite(_mi)
                            else "unified local-MI gate: MI could not be computed (non-finite), candidate dropped"
                        ),
                    )
                except Exception as e:  # nosec B110 - swallow converted to debug-log, non-fatal by design
                    logger.debug("suppressed: %s", e)
                    pass
    scored.sort(key=lambda t: t[1], reverse=True)
    if top_k is not None and int(top_k) > 0:
        scored = scored[: int(top_k)]
    return [col for col, _mi in scored]
