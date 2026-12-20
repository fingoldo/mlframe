"""Device twin of the (column, degree) cell enumeration + MI of the adaptive-degree basis FE.

The host path routes a basis per source column (``basis_route_by_signal``), builds every degree of the chosen basis as its own vector and scores the stacked matrix. Here all columns are uploaded
once, the bases are routed by the batched device router of ``_gpu_resident_basis``, every column's chosen basis x degree comes from the batched Clenshaw kernels and the plug-in MI is computed on the
device. Only the per-cell MI returns. The winning orthogonal-polynomial columns are then emitted by ``adaptive_degree_emit_on_device``: their preprocess params are fitted
on the device as the host fit records them and their values come back in the criterion dtype; the other bases are rebuilt by the host path.
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

import logging
from typing import Any, cast
from collections.abc import Sequence

import numpy as np

from mlframe.utils.log_throttle import log_throttle
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)


def _import_failure_level(exc: BaseException) -> int:
    """DEBUG when the device stack is not installed (no cupy: the host path is the expected route), WARNING otherwise: a name this package no longer exports turned
    the device path off for every fit while only a debug line said so."""
    return logging.DEBUG if isinstance(exc, ModuleNotFoundError) and (exc.name or "").split(".")[0] == "cupy" else logging.WARNING


class LazyAdaptiveValues:
    """``cand_values``-like sequence: element ``j`` is rebuilt on the host when asked for (only the winning cell of each source is)."""

    def __init__(self, X: Any, cand_to_source: list, dtype: Any) -> None:
        self._X = X
        self._cells = cand_to_source
        self._dtype = dtype

    def __getitem__(self, j: int) -> np.ndarray:
        """Host values of cell ``j``, built as ``_build_degree_candidates`` builds them."""
        from ._orthogonal_univariate_fe import _evaluate_basis_column

        src, deg, basis = self._cells[j]
        x = np.asarray(self._X[src].to_numpy(), dtype=self._dtype)
        finite = np.isfinite(x)
        if not finite.all():
            x = np.where(finite, x, float(np.nanmean(x[finite])) if finite.any() else 0.0)
        return cast("np.ndarray", _evaluate_basis_column(x, basis, int(deg)))

    def __len__(self) -> int:
        return len(self._cells)


def _mean_filled_columns(X: Any, cols: Sequence[str], dt: Any) -> list:
    """The columns of ``cols`` as ``dt`` arrays with their non-finite values replaced by the column's finite mean (0 when it has none), as the host path fills them."""
    columns = []
    for col in cols:
        x = np.asarray(X[col].to_numpy(), dtype=dt)
        finite = np.isfinite(x)
        if not finite.all():
            x = np.where(finite, x, float(np.nanmean(x[finite])) if finite.any() else 0.0)
        columns.append(x)
    return columns


def _stored_finite_block(cp: Any, X: Any, names: list, dt: Any) -> Any:
    """The ``(n, k)`` device matrix of the columns ``names`` from the frame store, or ``None`` when the store does not hold them or one has a non-finite value (the host mean fill then applies)."""
    from ._fe_frame_device_store import frame_matrix

    M = frame_matrix(X, names, dt)
    return M if M is not None and bool(cp.isfinite(M).all()) else None


@oom_resilient
def adaptive_degree_cells_on_device(
    X: Any, cols: Sequence[str], y_arr: np.ndarray, degree_range: tuple, basis: str, nbins: int
) -> "tuple[list, list, np.ndarray] | None":
    """``(cand_cols, cand_to_source, eng_mi)`` of every usable (column, degree) cell in the host order, or ``None`` when the device path does not apply.

    ``basis`` is ``"auto"`` (routed per column on the device, over the bases that have an evaluator: see ``evaluable_bases``) or a pinned basis name. A column whose routing is degenerate sends
    the whole call to the host path.
    """
    try:
        import cupy as cp

        from ._basis_cells_ktc import use_device_cells
        from ._cell_validity_gpu import cell_validity_gpu
        from ._fe_gpu_batch._devices import crit_float_dtype
        from ._fe_resident_operands import resident_operand
        from ._gpu_resident_basis import _gpu_evaluate_basis_matrix, _gpu_route_bases_batched, device_bases
        from ._gpu_resident_fe import fe_gpu_resident_basis_mi_enabled
        from ._hermite_fe_mi import _plugin_mi_classif_batch_cuda_resident
        from ._orthogonal_adaptive_degree_fe import _BASIS_CODE
        from ._orthogonal_univariate_fe import evaluable_bases
        from .hermite_fe.shared import robust_axis_enabled as _robust_axis_enabled
    except Exception as exc:
        log_throttle(logger, "adaptive_degree_device_imports", _import_failure_level(exc), "adaptive-degree device path unavailable (%s: %s)", type(exc).__name__, exc)
        return None
    n = len(X)
    if not fe_gpu_resident_basis_mi_enabled() or not use_device_cells(n, operands=(X,)):
        return None
    if basis != "auto" and basis not in device_bases():
        return None
    if basis == "auto" and any(b not in device_bases() for b in evaluable_bases()):
        return None  # a base without a device twin would be skipped by the device router while the host router scores it
    try:
        dt = crit_float_dtype()
        columns = _mean_filled_columns(X, cols, dt)
        robust = bool(_robust_axis_enabled())
        y_int = np.ascontiguousarray(y_arr, dtype=np.int64).ravel()
        y_f = y_int.astype(np.float64)  # Intentional float64: target statistic input
        if basis == "auto" and (n < 30 or float(y_f.std()) < 1e-12):
            return None  # the host router falls back to the moment router there
        y_route = cp.asarray(y_f) if basis == "auto" else None
        y_gpu = resident_operand(y_int, "adaptive_degree_y_int", dtype=np.int64)
        n_classes = int(y_int.max()) - int(y_int.min()) + 1
        from ._device_blocks import first_block, run_column_blocks
        from ._operand_scope_memo import operand_scope

        def block_cells(lo: int, hi: int) -> "list | None":
            """``(column, degree, basis, MI)`` of the usable cells of the columns ``lo:hi`` (columns numbered as in ``cols``), or ``None`` when a routing is degenerate."""
            M = _stored_finite_block(cp, X, list(cols[lo:hi]), dt)
            if M is None:
                M = cp.asarray(stack_columns(columns[lo:hi]), dtype=dt)
            with operand_scope(M):  # the evaluation of the chosen bases reuses the heavy-tail verdict and the statistics the routing took of the same block
                if basis == "auto":
                    chosen = _gpu_route_bases_batched(cp, M, y_route, list(evaluable_bases()), tuple(degree_range), robust_axis=robust)
                    if any(c is None for c in chosen):
                        return None
                else:
                    chosen = [basis] * (hi - lo)
                cand, meta = _gpu_evaluate_basis_matrix(cp, M, chosen, list(degree_range), robust_axis=robust)
            if cand is None:
                return None
            usable, _col_mean = cell_validity_gpu(cp, cand)
            keep = np.flatnonzero(usable)
            if keep.size == 0:
                return []
            mi = np.asarray(
                _plugin_mi_classif_batch_cuda_resident(
                    cand if keep.size == cand.shape[1] else cand[:, cp.asarray(keep)],
                    y_gpu,
                    int(nbins),
                    y_min=int(y_int.min()),
                    n_classes=n_classes,
                    relax_binning=True,
                ),
                dtype=np.float64,  # Intentional float64: MI statistic vector
            )
            return [
                (lo + meta[int(j)][0], meta[int(j)][2], meta[int(j)][1], float(mi[pos])) for pos, j in enumerate(keep)
            ]  # (column, degree, basis, MI): meta rows are (column, basis, degree)

        # the columns go through in column blocks sized from the room under the pool (``first_block``: every column makes ``multiple`` device columns of the cell matrix), a block that still runs out is halved
        multiple = (len(list(evaluable_bases())) if basis == "auto" else 1) * max(1, len(degree_range)) + 6
        pieces = run_column_blocks(cp, len(columns), first_block(cp, n, len(columns), np.dtype(dt).itemsize, multiple), block_cells)
        if any(p is None for p in pieces):
            return None
        found = [c for p in pieces for c in p]
        if not found:
            return [], [], np.empty(0, dtype=np.float64)  # Intentional float64: MI statistic vector
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(
            logger,
            "adaptive_degree_device_failed",
            logging.WARNING,
            "device adaptive-degree cells failed (%s: %s); using the host path",
            type(exc).__name__,
            exc,
        )
        return None
    degree_pos = {int(d): i for i, d in enumerate(degree_range)}
    cells = [(ci, degree_pos[int(d)], cols[ci], int(d), b, mi_v) for ci, d, b, mi_v in found]
    cells.sort(key=lambda r: r[:2])  # host order: source column, then degree
    cand_cols = [f"{c[2]}__{_BASIS_CODE.get(c[4], c[4])}{c[3]}" for c in cells]
    cand_to_source = [(c[2], c[3], c[4]) for c in cells]
    eng_mi = np.array([c[5] for c in cells], dtype=np.float64)  # Intentional float64: MI statistic vector
    return cand_cols, cand_to_source, eng_mi


@oom_resilient
def adaptive_degree_emit_on_device(X: Any, items: "Sequence[tuple]") -> "dict | None":
    """``{name: (values, params)}`` of the emitted columns ``items`` (``(name, source, basis, degree)``) built on the device, or ``None`` when the device path does not apply; an item whose
    basis has no device fit is left out of the result (the caller builds it on the host).

    The host emission fits each source on the double-precision axis one column at a time (two medians of the heavy-tail check per column, nine quantiles for rbf / sigmoid). Here the sources of a
    column block come from the frame store at the criterion dtype and the fit statistics are batched reductions. The orthogonal polynomials get the params their host fit records
    (``_basis_fit_device``), their replay and the one-hot Clenshaw cell; fourier / rbf / sigmoid / pade get the params and the cell of ``nonpoly_block_gpu``. One copy brings the block back.
    Values come in the criterion dtype; a replay of the recipe recomputes them from the same params.
    """
    try:
        import cupy as cp

        from ._basis_cells_ktc import use_device_cells
        from ._fe_gpu_batch._devices import crit_float_dtype
        from ._basis_fit_device import PREPROCESS_FAMILY, fit_apply_device
        from ._gpu_resident_basis import _clenshaw_basis_block_gpu
        from .hermite_fe.shared import MAX_CENTRE_DEGREE, NONPOLY_BASES
        from .hermite_fe.shared import nonpoly_block_gpu
        from ._gpu_resident_fe import fe_gpu_resident_basis_mi_enabled
        from .hermite_fe.shared import robust_axis_enabled as _robust_axis_enabled
    except Exception as exc:
        log_throttle(logger, "adaptive_degree_emit_imports", _import_failure_level(exc), "adaptive-degree device emission unavailable (%s: %s)", type(exc).__name__, exc)
        return None
    # every degree of the polynomial bases has a cell; rbf / sigmoid stop at their last centre and the others start at degree one, as on the host
    items = [
        it
        for it in items
        if it[2] in PREPROCESS_FAMILY or (it[2] in NONPOLY_BASES and 1 <= int(it[3]) and (it[2] in ("fourier", "pade") or int(it[3]) <= MAX_CENTRE_DEGREE))
    ]
    n = len(X)
    if not items or n < 8 or not fe_gpu_resident_basis_mi_enabled() or not use_device_cells(n, operands=(X,)):
        return None
    try:
        dt = crit_float_dtype()
        robust = bool(_robust_axis_enabled())
        from ._device_blocks import first_block, run_column_blocks

        def block_values(lo: int, hi: int) -> list:
            """``[(name, values, params)]`` of the items ``lo:hi``."""
            part = items[lo:hi]
            srcs = [it[1] for it in part]
            M = _stored_finite_block(cp, X, srcs, dt)
            if M is None:
                M = cp.asarray(stack_columns(_mean_filled_columns(X, srcs, dt)), dtype=dt)
            K = len(part)
            out = cp.empty((K, n), dtype=dt)
            params: list = [None] * K
            poly = [j for j, it in enumerate(part) if it[2] in PREPROCESS_FAMILY]
            if poly:
                Z, pp = fit_apply_device(
                    cp,
                    M if len(poly) == K else cp.ascontiguousarray(M[:, cp.asarray(np.asarray(poly, dtype=np.int64))]),
                    [part[j][2] for j in poly],
                    robust,
                    dt,
                )
                at = {j: pos for pos, j in enumerate(poly)}
                groups: dict = {}
                for j in poly:
                    params[j] = pp[at[j]]
                    groups.setdefault((part[j][2], int(part[j][3])), []).append(j)
                for (basis, deg), idx in groups.items():
                    z_sel = cp.asarray(np.asarray([at[j] for j in idx], dtype=np.int64))
                    out[cp.asarray(np.asarray(idx, dtype=np.int64))] = _clenshaw_basis_block_gpu(cp, Z[:, z_sel], basis, [deg]).T
                del Z
            other: dict = {}
            for j, it in enumerate(part):
                if it[2] not in PREPROCESS_FAMILY:
                    other.setdefault((it[2], int(it[3])), []).append(j)
            for (basis, deg), idx in other.items():  # fourier / rbf / sigmoid / pade: the device fit of the basis, one degree per column
                sel = cp.asarray(np.asarray(idx, dtype=np.int64))
                built = nonpoly_block_gpu(cp, cp.ascontiguousarray(M[:, sel]), basis, [deg], with_params=True)
                if built is None:  # the basis has no cell of this degree: the host path builds these columns
                    raise ValueError(f"{basis} has no device cell of degree {deg}")
                cells, _spec, pp = built
                out[sel] = cells.T
                for j, p_j in zip(idx, pp):
                    params[j] = p_j
            del M
            rows = cp.asnumpy(out)
            return [(it[0], rows[j], params[j]) for j, it in enumerate(part)]

        pieces = run_column_blocks(cp, len(items), first_block(cp, n, len(items), max(np.dtype(dt).itemsize, 4), 6), block_values)
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(
            logger,
            "adaptive_degree_emit_failed",
            logging.WARNING,
            "device adaptive-degree emission failed (%s: %s); building the columns on the host",
            type(exc).__name__,
            exc,
        )
        return None
    return {name: (vals, pp) for piece in pieces for name, vals, pp in piece}
