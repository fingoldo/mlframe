"""Basis cells of a registered engineered matrix, rebuilt on the device from the raw columns the frame store holds.

The orthogonal scorers of one fit read the same expansion of the raw columns (``{source}__{code}{degree}``): the device router builds it, it goes to the host as a frame, and every scorer then uploads its blocks
again (240 MB each at 30000 x 2000). A scorer registers its host matrix of the expansion with :func:`register_cells` (the raw frame and the engineered names); :func:`cells_block` then builds a block of its columns
with the same device evaluator that built them (``_gpu_evaluate_basis_matrix``) from the stored raw columns, so nothing but the raw columns crosses the bus, once. The built block is compared with the host
block on a sample of rows (the same probe as the frame store's) and anything that differs, or any name that does not parse, leaves the block to the upload.

The rounding and digit columns of the numeric decomposition (``{source}__round_0p1``, ``{source}__digit_2``) are elementwise functions of one raw column and are rebuilt the same way.
"""

from __future__ import annotations

import logging
import threading
import weakref
from typing import Any, Callable, Sequence

import numpy as np
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

_CELLS: "dict[int, tuple]" = {}  # id(owner of a host matrix) -> (weak reference to the owner, weak reference to the raw frame, engineered names, dtype, shape, strides, data address)
_LOCK = threading.Lock()
_SOURCES_PER_PASS = 128
_PROBE_POINTS = 257
_ELEMENTWISE = ("round", "digit")  # the kinds of cell that are an elementwise function of one raw column, not a basis degree


def _forgetter(key: int) -> "Callable[[Any], None]":
    """The weakref callback that forgets the registration ``key`` when its host matrix dies."""
    return lambda ref: _forget(key, ref)


def _forget(key: int, ref: Any) -> None:
    """Drop the registration of a collected host matrix (only when it is still the one this reference made)."""
    with _LOCK:
        ent = _CELLS.get(key)
        if ent is not None and ent[0] is ref:
            del _CELLS[key]


def register_cells(host: np.ndarray, raw_frame: Any, names: Sequence[Any]) -> None:
    """Record that column ``j`` of the host matrix ``host`` (rows, columns) is the basis cell ``names[j]`` of the columns of ``raw_frame``. A no-op unless the frame store is on and ``host`` is a float32 matrix."""
    from ._fe_frame_device_store import _enabled, _root

    if not _enabled() or host.ndim != 2 or host.dtype != np.float32 or len(names) != host.shape[1]:
        return
    root = _root(host)
    try:
        frame_ref = weakref.ref(raw_frame)
    except TypeError:  # best-effort: a frame that cannot be weakly referenced is simply not registered, its columns upload as before
        return
    key = id(root)
    entry = (weakref.ref(root, _forgetter(key)), frame_ref, tuple(names), host.dtype, host.shape, host.strides, int(host.__array_interface__["data"][0]))
    with _LOCK:
        _CELLS[key] = entry


def cells_of(block: np.ndarray) -> "tuple[Any, tuple, Any] | None":
    """``(raw frame, names, dtype)`` of the registered matrix whose whole-height column slice ``block`` is; ``None`` when ``block`` is not such a slice."""
    from ._fe_frame_device_store import _root

    if block.ndim != 2:
        return None
    root = _root(block)
    with _LOCK:
        ent = _CELLS.get(id(root))
    if ent is None or ent[0]() is not root:
        return None
    _, frame_ref, names, dtype, shape, strides, addr = ent
    frame = frame_ref()
    col_stride = int(strides[1])
    off = int(block.__array_interface__["data"][0]) - addr
    if frame is None or block.dtype != dtype or block.strides != strides or block.shape[0] != shape[0] or col_stride <= 0 or off < 0 or off % col_stride:
        return None
    c0 = off // col_stride
    return (frame, names[c0 : c0 + block.shape[1]], dtype) if c0 + block.shape[1] <= shape[1] else None


def _spec_of(raw_frame: Any, name: str) -> "tuple[str, str, Any] | None":
    """``(source, kind, parameter)`` of one engineered name: a rounding (``"round"``, the step), a digit (``"digit"``, the position) or a basis cell (the basis name, the degree); ``None`` when the name does not
    parse or its source is not a column of ``raw_frame``."""
    from ._basis_name_codes import CODE_TO_BASIS, split_engineered_name
    from ._numeric_decompose_fe import _parse_engineered_name
    from ._orthogonal_shared import parse_code_deg_with_basis

    dec = _parse_engineered_name(name)
    if dec is not None:
        kind, src, arg = dec
        return (src, "round" if kind == "numeric_rounding" else "digit", arg) if src in raw_frame.columns else None
    parts = split_engineered_name(name)
    if len(parts) != 2 or parts[0] not in raw_frame.columns:
        return None
    basis, deg = parse_code_deg_with_basis(parts[1])
    if basis is None or deg is None or basis not in CODE_TO_BASIS.values():
        return None
    return (parts[0], basis, int(deg))


def _specs(raw_frame: Any, names: Sequence[Any]) -> "list[tuple[str, str, Any]] | None":
    """The spec of every engineered name (see :func:`_spec_of`), or ``None`` when one does not parse or its source is not a column of ``raw_frame``."""
    out = []
    for nm in names:
        spec = _spec_of(raw_frame, str(nm))
        if spec is None:
            return None
        out.append(spec)
    return out


def _elementwise(cp: Any, x: Any, kind: str, arg: Any, dtype: Any) -> Any:
    """The device column of a rounding or digit cell of the raw column ``x``, as the host builds it: ``round(x / step) * step`` in the criterion dtype, ``floor(x * 10^k) mod 10`` in double precision with
    non-finite values 0."""
    if kind == "round":
        return (cp.round(x / dtype.type(arg)) * dtype.type(arg)).astype(dtype)
    v = x.astype(cp.float64) * (10.0 ** int(arg))  # Intentional float64: the host digit kernel multiplies in double precision
    f = cp.floor(v)
    return cp.where(cp.isfinite(v), f - 10.0 * cp.floor(f / 10.0), 0.0).astype(dtype)


def _build_elementwise(cp: Any, raw_frame: Any, specs: "list[tuple[str, str, Any]]", out: Any, dtype: Any) -> bool:
    """Fill the rounding and digit columns of ``out`` from the stored raw columns, ``_SOURCES_PER_PASS`` sources at a time; ``False`` when a raw column is not stored."""
    from ._fe_frame_device_store import frame_matrix

    todo = [j for j, (_s, k, _a) in enumerate(specs) if k in _ELEMENTWISE]
    sources = list(dict.fromkeys(specs[j][0] for j in todo))
    for p0 in range(0, len(sources), _SOURCES_PER_PASS):
        chunk = sources[p0 : p0 + _SOURCES_PER_PASS]
        M = frame_matrix(raw_frame, chunk, dtype)
        if M is None:
            return False
        where = {s: i for i, s in enumerate(chunk)}
        groups: "dict[tuple, list[int]]" = {}
        for j in todo:
            if specs[j][0] in where:
                groups.setdefault((specs[j][1], specs[j][2]), []).append(j)
        for (kind, arg), js in groups.items():  # one launch set per (kind, parameter) over all its columns, not one per column
            out[:, js] = _elementwise(cp, M[:, [where[specs[j][0]] for j in js]], kind, arg, np.dtype(dtype))
        del M
    return True


def _build_basis(cp: Any, raw_frame: Any, specs: "list[tuple[str, str, Any]]", out: Any, dtype: Any) -> bool:
    """Fill the basis-cell columns of ``out`` per pass of at most ``_SOURCES_PER_PASS`` (source, basis) pairs; ``False`` when the store lacks a raw column or an evaluator drops a cell."""
    from ._fe_frame_device_store import frame_matrix
    from ._gpu_resident_basis import _gpu_evaluate_basis_matrix
    from .hermite_fe.shared import robust_axis_enabled

    pairs = list(dict.fromkeys((s, b) for s, b, _d in specs if b not in _ELEMENTWISE))
    robust = bool(robust_axis_enabled())
    for p0 in range(0, len(pairs), _SOURCES_PER_PASS):
        chunk = pairs[p0 : p0 + _SOURCES_PER_PASS]
        where = {pr: i for i, pr in enumerate(chunk)}
        wanted = [(j, where[(s, b)], d) for j, (s, b, d) in enumerate(specs) if b not in _ELEMENTWISE and (s, b) in where]
        M = frame_matrix(raw_frame, [s for s, _b in chunk], dtype)
        if M is None:
            return False
        degs = sorted({d for _j, _c, d in wanted})
        cand, meta = _gpu_evaluate_basis_matrix(cp, M, [b for _s, b in chunk], degs, robust_axis=robust)
        if cand is None:
            return False
        pos = {(ci, int(d)): k for k, (ci, _b, d) in enumerate(meta)}
        if any((ci, d) not in pos for _j, ci, d in wanted):
            return False
        out[:, [j for j, _c, _d in wanted]] = cand[:, [pos[(ci, d)] for _j, ci, d in wanted]]
        del cand, M
    return True


def _build(cp: Any, raw_frame: Any, specs: "list[tuple[str, str, Any]]", dtype: Any) -> Any:
    """The ``(n, len(specs))`` device matrix of the cells; ``None`` when the store lacks a raw column or an evaluator drops a cell."""
    out = cp.empty((len(raw_frame), len(specs)), dtype=dtype)
    if any(k not in _ELEMENTWISE for _s, k, _a in specs) and not _build_basis(cp, raw_frame, specs, out, dtype):
        return None
    if any(k in _ELEMENTWISE for _s, k, _a in specs) and not _build_elementwise(cp, raw_frame, specs, out, dtype):
        return None
    return out


def _agrees(built: np.ndarray, host: np.ndarray) -> bool:
    """Whether the probe rows of the built cells equal the host ones to float32 rounding: the host cells came out of the same evaluator in another block, whose reductions round differently (3e-5 on values
    of order 10), while a wrong basis, degree or column differs by O(1) of the column's scale."""
    scale = np.nanmax(np.abs(host), axis=0, initial=0.0)
    tol = 1e-4 * np.maximum(scale, 1.0) + 1e-6
    same_nan = np.array_equal(np.isnan(built), np.isnan(host))
    return bool(same_nan and np.all(np.nan_to_num(np.abs(built - host)) <= tol[None, :]))


@oom_resilient
def cells_block(block: np.ndarray) -> Any:
    """The ``(n, w)`` device matrix of ``block``, a whole-height column slice of a registered engineered matrix, built from the stored raw columns; ``None`` (the caller uploads ``block``) when it is not such a
    slice, a raw column is not stored, or the built cells differ from the host ones on the sample of rows."""
    got = cells_of(block)
    if got is None or block.shape[1] == 0:
        return None
    raw_frame, names, dtype = got
    try:
        import cupy as cp

        specs = _specs(raw_frame, names)
        if specs is None:
            return None
        dev = _build(cp, raw_frame, specs, dtype)
        if dev is None:
            return None
        rows = np.unique(np.linspace(0, block.shape[0] - 1, min(block.shape[0], _PROBE_POINTS)).astype(np.intp))
        if not _agrees(cp.asnumpy(dev[rows]), np.asarray(block)[rows]):
            logger.debug("device cells differ from the host cells on the probe rows; the block is uploaded")
            return None
        return dev
    except Exception as exc:  # no device, out of memory, an evaluator fault: the block is uploaded  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        reraise_oom(exc)
        logger.debug("device cells not used (%s: %s)", type(exc).__name__, exc)
        return None


__all__ = ["cells_block", "cells_of", "register_cells"]
