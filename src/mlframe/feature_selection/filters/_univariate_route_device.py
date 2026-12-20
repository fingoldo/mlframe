"""Batched device routing of the columns of the univariate basis generator.

``_generate_univariate_basis_features_impl`` chose the basis of every column on the host, one column at a time (``basis_route_by_signal``: a fit and a one-hot evaluation per candidate basis and degree).
With eight candidate bases that is the largest host cost of the stage. The columns that pass the generator's own filters (finite, not an integer-coded group key, no unlabeled pool) are uploaded as one
block and routed by the batched device router; a column the device cannot route is left out of the result, and the host router decides it exactly as before.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Sequence

import numpy as np
from mlframe._finite import all_finite

from mlframe.utils.log_throttle import log_throttle
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)


def _routable_columns(X: Any, cols: Sequence[str], cols_auto: bool) -> "tuple[list[str], list[np.ndarray]] | None":
    """``(eligible names, their host columns)`` read from the frame's single numeric block in one parallel pass (two numpy / njit calls per column before, each taking the interpreter
    lock back under the other stage threads); ``None`` when the frame is not one block of the criterion dtype (the caller then tests the columns one by one)."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    from ._fe_usability_signal import _crit_np_dtype
    from ._mrmr_fingerprints import _single_block_matrix
    from ._orthogonal_univariate_fe._orth_extra_basis_fe import _FOURIER_INT_AS_CAT_MAX_CARD, _routable_columns_njit

    M = _single_block_matrix(X)
    if M is None or M.dtype != np.dtype(_crit_np_dtype()):
        return None  # the int-as-cat test reads the column in the criterion dtype: another dtype keeps the per-column cast
    pos = {c: j for j, c in enumerate(X.columns)}
    idx = np.asarray([pos[c] for c in cols], dtype=np.int64)
    ok = np.zeros(idx.size, dtype=np.bool_)
    with parallel_kernel_entry():
        _routable_columns_njit(M, idx, bool(cols_auto), int(_FOURIER_INT_AS_CAT_MAX_CARD), ok)
    keep = np.flatnonzero(ok)
    return [cols[t] for t in keep.tolist()], [M[:, int(idx[t])] for t in keep.tolist()]


def _native_column(series: Any) -> np.ndarray:
    """The column as a host array of its own floating dtype (float32 stays float32); other dtypes become float32 only when exact there is not required, i.e. never double precision by default."""
    a = np.asarray(series.to_numpy())
    return a if a.dtype.kind == "f" else a.astype(np.float32)


def _upload_columns(cp: Any, columns: list, dtype: Any, frame: Any = None, names: "list | None" = None) -> Any:
    """The ``(n, k)`` device matrix of the host columns; with ``frame`` and ``names`` (column ``j`` is ``frame[names[j]]``) the frame store's device columns when it holds them (nothing crosses the bus).

    The columns are copied as the rows of one host block (a contiguous copy each, no strided ``column_stack`` write), uploaded in one transfer and transposed on the device: two launches
    for the block. Filling the device matrix column by column was one transfer and one assignment launch per column (420 transfers of 120 kB, 0.48 s of a 100000 x 100 fit). A block whose two
    device copies (with their margin) do not fit the free device memory keeps the column-by-column fill."""
    if frame is not None and names is not None:
        from ._fe_frame_device_store import frame_matrix

        dev = frame_matrix(frame, list(names), dtype)
        if dev is not None:
            return dev
    n, k = int(columns[0].shape[0]), len(columns)
    need = 2 * n * k * int(np.dtype(dtype).itemsize)
    try:
        from ._device_budget import with_margin
        from ._device_sort_safe import device_room

        fits = with_margin(need) <= device_room(cp)
    except Exception as exc:
        log_throttle(logger, "univariate_route_device_room", logging.WARNING, "device room unknown (%s: %s); column-by-column upload", type(exc).__name__, exc)
        fits = False
    if fits and k > 1:
        rows = np.empty((k, n), dtype=dtype)
        for j, col in enumerate(columns):
            rows[j] = col
        return cp.ascontiguousarray(cp.asarray(rows).T)
    out = cp.empty((n, k), dtype=dtype)
    for j, col in enumerate(columns):
        out[:, j] = cp.asarray(col)
    return out


def _block_cells(cp: Any, dev: Any, names: "list[str]", bases: "list[str]", degs: "list[int]", code: "dict[str, str]", robust: bool) -> "dict[str, dict[str, np.ndarray]]":
    """``{column: {cell name: values}}`` of the resident ``(n, k)`` block ``dev`` whose columns are ``names`` routed to ``bases``: every cell of the block is built in a few launches and read back as one ``(cells, n)`` host block."""
    from ._gpu_resident_basis import _gpu_evaluate_basis_matrix

    out: "dict[str, dict[str, np.ndarray]]" = {}
    cand, meta = _gpu_evaluate_basis_matrix(cp, dev, bases, degs, robust_axis=robust)
    if cand is None:
        return out
    host = cp.asnumpy(cp.ascontiguousarray(cand.T))  # (cells, n): every cell is a contiguous host row, no strided copy per cell
    for j, (ci, basis, deg) in enumerate(meta):
        out.setdefault(names[ci], {})[f"{names[ci]}__{code.get(basis, basis)}{deg}"] = host[j]
    return out


def _fused_cells(cp: Any, dev: Any, names: "list[str]", chosen: list, degs: "list[int]", code: "dict[str, str]", robust: bool, sink: "dict[str, dict[str, np.ndarray]]") -> None:
    """Build the cells of the routed columns of the resident routing block ``dev`` (its columns are ``names``, their bases ``chosen``, ``None`` for a column the router left out) and store the complete ones in
    ``sink``; the block is already on the device, so the cells cost no second upload. A failure other than running out of memory leaves the columns to the host builder.
    """
    keep = [j for j, b in enumerate(chosen) if b is not None]
    if not keep:
        return
    try:
        sub = dev if len(keep) == len(names) else dev[:, keep]
        built = _block_cells(cp, sub, [names[j] for j in keep], [chosen[j] for j in keep], degs, code, robust)
    except cp.cuda.memory.OutOfMemoryError:
        raise
    except Exception as exc:
        log_throttle(logger, "univariate_cells_fused_failed", logging.WARNING, "device build of the cells inside the routing block failed (%s: %s); the cells are built from a second upload", type(exc).__name__, exc)
        return
    sink.update({c: cells for c, cells in built.items() if len(cells) == len(degs)})


@oom_resilient
def route_columns_on_device(
    X: Any, cols: Sequence[str], y: Any, degrees: Sequence[int], cols_auto: bool, aux_pool: Any, cells_sink: "dict[str, dict[str, np.ndarray]] | None" = None, code: "dict[str, str] | None" = None
) -> "dict[str, str]":
    """``{column: basis}`` of the columns routed on the device; empty when the device path does not apply.

    With ``cells_sink`` (and the name ``code`` of every basis) the cells of the routed columns are built from the same resident block that routed them and stored there, so each column crosses the bus once
    for routing and cells together; the columns left out of the sink are built by ``build_cells_on_device``."""
    try:
        import cupy as cp

        from ._basis_cells_ktc import use_device_cells
        from ._fe_gpu_batch._devices import crit_float_dtype
        from ._gpu_resident_basis import _gpu_route_bases_batched, device_bases
        from ._gpu_resident_fe import fe_gpu_resident_basis_mi_enabled, fe_gpu_routing_enabled
        from ._orthogonal_univariate_fe import _is_int_as_cat_axis, evaluable_bases
        from .hermite_fe.shared import robust_axis_enabled as _robust_axis_enabled
    except Exception as exc:
        log_throttle(logger, "univariate_route_device_imports", logging.DEBUG, "device routing of the univariate columns unavailable (%s: %s)", type(exc).__name__, exc)
        return {}
    n = len(X)
    _gates = {"y_given": y is not None, "no_aux_pool": aux_pool is None}
    if all(_gates.values()):
        _gates.update(resident_basis_mi=fe_gpu_resident_basis_mi_enabled(), routing=fe_gpu_routing_enabled())
    if all(_gates.values()):
        _gates["device_cells"] = use_device_cells(n, operands=(X,))
    if not all(_gates.values()):
        log_throttle(logger, "univariate_route_device_gate", logging.INFO, "device routing of the univariate columns declined by gate(s) %s", [k for k, v in _gates.items() if not v])
        return {}
    bases = list(evaluable_bases())
    if any(b not in device_bases() for b in bases):
        return {}
    try:
        yv = np.asarray(y, dtype=np.float64).ravel()  # Intentional float64: target statistic input
        if n < 30 or yv.size != n or not all_finite(yv) or float(yv.std()) < 1e-12:
            return {}  # the host router falls back to the moment router there
        found = _routable_columns(X, list(cols), cols_auto)
        if found is not None:
            eligible, columns = found
        else:
            eligible, columns = [], []
            for col in cols:
                x = _native_column(X[col])
                if (cols_auto and _is_int_as_cat_axis(x)) or not all_finite(x):
                    continue
                eligible.append(col)
                columns.append(x)
        if not eligible:
            return {}
        from ._device_blocks import first_block, run_column_blocks
        from ._operand_scope_memo import operand_scope

        dt = crit_float_dtype()
        y_dev = cp.asarray(yv)
        robust = bool(_robust_axis_enabled())
        degs = tuple(int(d) for d in degrees)

        def route(lo: int, hi: int) -> list:
            """The routed bases of the columns ``lo:hi``; the cells of the routed ones are built from the same upload when a sink is given."""
            dev = _upload_columns(cp, columns[lo:hi], dt, X, eligible[lo:hi])
            with operand_scope(dev):  # the cell build of the same block reuses the heavy-tail verdict and the statistics the routing took
                routed = list(_gpu_route_bases_batched(cp, dev, y_dev, bases, degs, robust_axis=robust))
                if cells_sink is not None and code is not None:
                    _fused_cells(cp, dev, eligible[lo:hi], routed, list(degs), code, robust, cells_sink)
            return routed

        multiple = (len(bases) * max(1, len(degs))) + 4
        chosen = [b for piece in run_column_blocks(cp, len(columns), first_block(cp, n, len(columns), np.dtype(dt).itemsize, multiple), route) for b in piece]
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "univariate_route_device_failed", logging.WARNING, "device routing of the univariate columns failed (%s: %s); the host router decides", type(exc).__name__, exc)
        return {}
    return {c: b for c, b in zip(eligible, chosen) if b is not None}


@oom_resilient
def build_cells_on_device(X: Any, chosen: "dict[str, str]", degrees: Sequence[int], code: "dict[str, str]") -> "dict[str, dict[str, np.ndarray]]":
    """``{column: {cell name: values}}`` of the columns routed on the device, with the cells of every (column, degree) built there too and returned as host columns of the criterion dtype.

    Owner decision (2026-11-16): bit identity with the host cells and double precision are not required while the selected features stay the same. The host built each cell from a double precision fit axis one column at a time
    (the polynomial evaluators, and for rbf / sigmoid / pade / fourier their own njit kernels); here a block of columns is uploaded once and ``_gpu_evaluate_basis_matrix`` builds all of the block's
    cells in a few launches. The recipes of the winners are rebuilt from the cell NAMES by the host path, which replays the same function to float32 rounding. Empty when the device cannot build them.
    """
    if not chosen:
        return {}
    try:
        import cupy as cp

        from ._device_blocks import first_block, run_column_blocks, run_column_blocks_ahead
        from ._fe_gpu_batch._devices import crit_float_dtype
        from .hermite_fe.shared import robust_axis_enabled as _robust_axis_enabled

        names = list(chosen)
        dt = crit_float_dtype()
        columns = [_native_column(X[c]) for c in names]  # the host column in its own dtype; the cast to the criterion dtype happens on the device
        robust = bool(_robust_axis_enabled())
        degs = [int(d) for d in degrees]
        n = len(X)

        def load(lo: int, hi: int) -> Any:
            """The resident block of the columns ``lo:hi``."""
            return _upload_columns(cp, columns[lo:hi], dt, X, names[lo:hi])

        def block(lo: int, hi: int, dev: Any) -> "dict[str, dict[str, np.ndarray]]":
            """The cells of the columns ``lo:hi`` held in the resident block ``dev``."""
            return _block_cells(cp, dev, names[lo:hi], [chosen[c] for c in names[lo:hi]], degs, code, robust)

        multiple = len(degs) + 6
        merged: "dict[str, dict[str, np.ndarray]]" = {}
        first = first_block(cp, n, len(names), np.dtype(dt).itemsize, multiple)
        # MLFRAME_BLOCKS_AHEAD=1 loads block i + 1 on a second stream while block i runs. Measured at 100000 x 200 (whole function 0.27 to 0.29 s serial, 0.28 to 0.29 s overlapped, the same cells,
        # pool 792 against 437 MB): no gain, so the one-block-at-a-time route stays the default.
        runner = run_column_blocks_ahead if os.environ.get("MLFRAME_BLOCKS_AHEAD", "0") == "1" else (lambda c, k, b, ld, wk: run_column_blocks(c, k, b, lambda lo, hi: wk(lo, hi, ld(lo, hi))))
        for piece in runner(cp, len(names), first, load, block):
            merged.update(piece)
        return {c: cells for c, cells in merged.items() if len(cells) == len(degs)}  # a column missing a cell is left to the host path
    except Exception as exc:
        reraise_oom(exc)
        log_throttle(logger, "univariate_cells_device_failed", logging.WARNING, "device build of the univariate cells failed (%s: %s); the host builds them", type(exc).__name__, exc)
        return {}
