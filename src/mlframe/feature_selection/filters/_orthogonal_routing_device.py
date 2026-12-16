"""Device twin of the cell enumeration + scoring of the conditional basis routing FE.

The host path builds every ``(source column, pre-transform, basis, degree)`` cell as its own double vector (about 90 ms per cell at 100000 rows), stacks them into one matrix and scores the
matrix. Here the pre-transformed columns of a block of source columns are uploaded once, every basis x degree is built by the batched Clenshaw kernels of ``_gpu_resident_basis``, and the cells
are scored (plug-in MI and |Pearson corr| with the target) without leaving the device. Only the per-cell scores come back; the few winning columns are rebuilt on the host by the host path, so the
engineered values and the recipes are the host ones.
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

import logging
from typing import Any, cast
from collections.abc import Sequence

import numpy as np

from ._finite_or_zero_gpu import finite_or_zero
from ._fe_usability_signal import _crit_np_dtype
from mlframe.utils.log_throttle import log_throttle
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

class LazyRoutingValues:
    """``cand_values``-like sequence whose element ``j`` is rebuilt on the host when asked for (only the winning cells are asked for)."""

    def __init__(self, X: Any, cand_meta: list) -> None:
        self._X = X
        self._meta = cand_meta

    def __getitem__(self, j: int) -> np.ndarray:
        """Host values of cell ``j`` exactly as the host enumeration builds them."""
        from ._orthogonal_routing_fe import _routing_cells_of_column

        src, pt, basis, deg = self._meta[j]
        _, values, _ = _routing_cells_of_column(self._X, src, (pt,), (basis,), (int(deg),))
        return cast("np.ndarray", values[0])

    def __len__(self) -> int:
        return len(self._meta)


def _cells_per_source(n_variants: int, n_bases: int, n_degrees: int) -> int:
    """Upper bound of the cells one source column adds."""
    return max(1, n_variants * n_bases * n_degrees)


def _resolve_pending_blocks(cp: Any, pending: list, use_corr: bool, candidate_bases: Any, degrees: Any, records: list) -> None:
    """Read the validity flags, the MI and the scores of every pending block and basis in ONE device read and append the record of each usable cell to ``records``."""
    if not pending:
        return
    deg_index = {int(d): i for i, d in enumerate(degrees)}
    widths = [int(item[4].shape[0]) for item in pending]
    # the flags, the MI and the scores of every block each joined in their own type (one launch a kind), then the kinds cast into one double buffer by the copy that joins them: a fixed
    # handful of launches and ONE read for every block and basis of the call (a cast per piece before: two launches a block and basis)
    kinds = [[item[4] for item in pending], [item[5] for item in pending]] + ([[item[6] for item in pending]] if use_corr else [])
    parts = [k[0] if len(k) == 1 else cp.concatenate(k) for k in kinds]
    flat = cp.asnumpy(cp.concatenate(parts, dtype=cp.float64, casting="unsafe"))  # Intentional float64: flags, MI and scores ride one double buffer
    total = sum(widths)
    offset = 0
    for (first_entry, bi, meta, block_entries, _u, _m, _a), w in zip(pending, widths):
        usable = flat[offset : offset + w] > 0.5
        mi = flat[total + offset : total + offset + w]
        if use_corr:
            ac = flat[2 * total + offset : 2 * total + offset + w]
            score = np.where(ac < 0.0, 0.0, ac)  # the kernel marks a degenerate column with -1
        else:
            score = mi
        offset += w
        basis = candidate_bases[bi]
        for j in np.flatnonzero(usable):
            ci, _basis, d = meta[int(j)]
            col, pt, _ = block_entries[ci]
            records.append((first_entry + ci, bi, deg_index[int(d)], col, pt, basis, int(d), float(mi[j]), float(score[j])))


def _host_pretransform_entries(X: Any, block_cols: Sequence[str], transform_variants: tuple, dt: Any) -> list:
    """``(column, pre-transform, host values)`` of every non-constant pre-transformed variant of the columns, built on the host as the host enumeration builds them."""
    from ._orthogonal_routing_fe import _pre_transform_variants_for_column

    entries: list = []
    for col in block_cols:
        pt_cache: dict = {}
        _pre_transform_variants_for_column(transform_variants, _finite_filled(X, col, dt), col, pt_cache)
        for pt, xt in pt_cache.items():
            entries.append((col, pt, xt))
    return entries


def _finite_filled(X: Any, col: str, dt: Any) -> np.ndarray:
    """The column in the criterion dtype with its non-finite values set to the mean of the finite ones (0 when none), as the host enumeration does."""
    x_raw = np.asarray(X[col].to_numpy(), dtype=dt)
    finite = np.isfinite(x_raw)
    if not finite.all():
        fill = float(np.nanmean(x_raw[finite])) if finite.any() else 0.0
        x_raw = np.where(finite, x_raw, fill).astype(dt, copy=False)
    return x_raw


def _pretransform_block_on_device(cp: Any, X: Any, block_cols: Sequence[str], transform_variants: tuple, dt: Any) -> "tuple[Any, list] | None":
    """``((n, K) device matrix, entries)`` of the non-constant pre-transformed variants of the columns, made by one fused launch from the source columns (uploaded once, not once per variant);
    ``None`` when a variant is outside the kernel or the criterion dtype is not float32. The entries are ``(column, pre-transform, None)`` in the host enumeration order.
    """
    from ._orth_pretransform_twin_gpu import PRETRANSFORM_CODE, orth_pretransform_dev, orth_pretransform_row_std

    if np.dtype(dt) != np.float32 or any(pt not in PRETRANSFORM_CODE for pt in transform_variants):
        return None
    from ._fe_frame_device_store import frame_matrix

    src = frame_matrix(X, list(block_cols), dt, rows=True)  # the frame store's columns when it holds them
    if src is not None and not bool(cp.isfinite(src).all()):
        src = None  # a column with a non-finite value takes the host fill
    if src is None:
        src = cp.asarray(np.stack([_finite_filled(X, col, dt) for col in block_cols]))
    sd = cp.asnumpy(src.astype(cp.float64).std(axis=1))  # Intentional float64: the tanh scale is the std of the column in double precision, as the host takes it
    from mlframe.utils.numeric_floors import SD_FLOOR

    ia = np.repeat(np.arange(len(block_cols), dtype=np.int32), len(transform_variants))
    code = np.tile(np.array([PRETRANSFORM_CODE[pt] for pt in transform_variants], dtype=np.int32), len(block_cols))
    scale = np.where(sd[ia] > SD_FLOOR, sd[ia], 1.0)  # the host's tanh(x) when the std is not above the floor
    block = orth_pretransform_dev(src, ia, code, scale, "float")
    del src
    keep = cp.asnumpy(orth_pretransform_row_std(block)) > 1e-12  # a constant pre-transform has no basis cells, the host skips it
    entries = [(block_cols[int(ia[k])], transform_variants[k % len(transform_variants)], None) for k in np.flatnonzero(keep)]
    if not keep.all():
        block = block[:, cp.asarray(np.flatnonzero(keep))]
    return block, entries


@oom_resilient
def routing_scores_on_device(
    X: Any,
    cols: Sequence[str],
    transform_variants: tuple,
    candidate_bases: tuple,
    degrees: tuple,
    y_arr: np.ndarray,
    nbins: int,
    routing_criterion: str,
    force: bool = False,
) -> "tuple[list, list, np.ndarray, np.ndarray] | None":
    """``(cand_cols, cand_meta, eng_mi, route_score)`` of every usable cell in the host enumeration order, or ``None`` when the device path does not apply (the host path then runs).

    A cell is usable when it is finite and not constant, like the host filter. ``eng_mi`` is the plug-in MI of the cell with ``y_arr`` and ``route_score`` its |Pearson corr| (or the MI under
    ``routing_criterion != "corr"`` / a constant target), as ``_routing_scores`` defines them.
    """
    try:
        import cupy as cp

        from ._basis_cells_ktc import use_device_cells
        from ._cell_validity_gpu import cell_validity_device
        from ._fe_gpu_batch._devices import crit_float_dtype
        from ._fe_resident_operands import resident_operand
        from ._gpu_resident_fe import _gpu_k_chunk, fe_gpu_resident_basis_mi_enabled
        from ._gpu_resident_basis import _gpu_batched_abs_corr, _gpu_detect_heavy_tail_batched, _gpu_evaluate_basis_matrix, device_bases
        from ._hermite_fe_mi import _plugin_mi_classif_batch_cuda_resident
        from ._orthogonal_routing_fe import _routing_col_name
        from .hermite_fe.shared import robust_axis_enabled as _robust_axis_enabled
    except Exception as exc:
        log_throttle(logger, "routing_device_imports", logging.DEBUG, "routing device path unavailable (%s: %s)", type(exc).__name__, exc)
        return None
    n = len(X)
    if not fe_gpu_resident_basis_mi_enabled() or not (force or use_device_cells(n, operands=(X,))):
        return None
    if any(b not in device_bases() for b in candidate_bases):
        return None  # a basis without a device port would silently lose its cells
    try:
        y_int = np.ascontiguousarray(y_arr, dtype=np.int64).ravel()
        y_gpu = resident_operand(y_int, "routing_y_int", dtype=np.int64)
        y_min = int(y_int.min())
        n_classes = int(y_int.max()) - y_min + 1
        y_f = y_int.astype(np.float64)  # Intentional float64: target statistic input
        use_corr = str(routing_criterion).lower() == "corr" and float(y_f.std()) > 1e-12
        y_f_gpu = cp.asarray(y_f)
        robust = bool(_robust_axis_enabled())
        dt = _crit_np_dtype()
        block_sources = max(1, int(_gpu_k_chunk(n)) // _cells_per_source(len(transform_variants), len(candidate_bases), len(degrees)))
        records: list = []  # (entry index, basis index, degree index, source, pre-transform, basis, degree, mi, score)
        pending: list = []  # (first entry of the block, basis index, cell meta, block entries, device validity, device MI, device score): read once after the loop
        entry_no = 0
        for b0 in range(0, len(cols), block_sources):
            built = _pretransform_block_on_device(cp, X, cols[b0 : b0 + block_sources], transform_variants, dt)
            if built is None:  # a variant outside the fused kernel, or another criterion dtype: the host builds the pre-transformed columns and uploads them stacked
                entries = _host_pretransform_entries(X, cols[b0 : b0 + block_sources], transform_variants, dt)
                if not entries:
                    continue
                M = cp.asarray(stack_columns([e[2] for e in entries]), dtype=crit_float_dtype())  # the values keep the criterion dtype (float32 by default), as the resident univariate path
            else:
                M, entries = built
                if not entries:
                    continue
            heavy = cp.asnumpy(_gpu_detect_heavy_tail_batched(cp, M)) if robust else np.zeros(M.shape[1], dtype=bool)
            for bi, basis in enumerate(candidate_bases):
                cand, meta = _gpu_evaluate_basis_matrix(cp, M, [basis] * M.shape[1], list(degrees), robust_axis=robust, heavy_host=heavy)
                if cand is None:
                    continue
                # every cell of the block is scored on the device and read with the other blocks below; an unusable cell (non-finite or constant) has its values replaced first so that it cannot disturb the
                # kernels, and its scores are dropped by the validity flags on the host
                usable_d, col_mean = cell_validity_device(cp, cand)
                sel = finite_or_zero(cp, cand)
                mi_d = _plugin_mi_classif_batch_cuda_resident(sel, y_gpu, int(nbins), y_min=y_min, n_classes=n_classes, relax_binning=True, return_device=True)
                ac_d = _gpu_batched_abs_corr(cp, sel, y_f_gpu, mu=col_mean) if use_corr else None
                pending.append((entry_no, bi, meta, entries, usable_d, mi_d, ac_d))
                del sel, cand
            entry_no += len(entries)
            del M
        _resolve_pending_blocks(cp, pending, use_corr, candidate_bases, degrees, records)
        records.sort(key=lambda r: r[:3])
        cand_cols = [_routing_col_name(r[3], r[5], r[6], r[4]) for r in records]
        cand_meta = [(r[3], r[4], r[5], r[6]) for r in records]
        eng_mi = np.array([r[7] for r in records], dtype=np.float64)  # Intentional float64: MI statistic vector
        route_score = np.array([r[8] for r in records], dtype=np.float64)  # Intentional float64: routing score vector
        return cand_cols, cand_meta, eng_mi, route_score
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "routing_device_failed", logging.WARNING, "device routing cells failed (%s: %s); using the host path", type(exc).__name__, exc)
        return None
