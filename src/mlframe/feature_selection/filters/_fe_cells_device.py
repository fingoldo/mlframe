"""Basis cells of a registered engineered matrix, rebuilt on the device from the raw columns the frame store holds.

The orthogonal scorers of one fit read the same expansion of the raw columns (``{source}__{code}{degree}``): the device router builds it, it goes to the host as a frame, and every scorer then uploads its blocks
again (240 MB each at 30000 x 2000). A scorer registers its host matrix of the expansion with :func:`register_cells` (the raw frame and the engineered names); :func:`cells_block` then builds a block of its columns
with the same device evaluator that built them (``_gpu_evaluate_basis_matrix``) from the stored raw columns, so nothing but the raw columns crosses the bus, once. The built block is compared with the host
block on a sample of rows (the same probe as the frame store's) and anything that differs, or any name that does not parse, leaves the block to the upload.
"""

from __future__ import annotations

import logging
import threading
import weakref
from typing import Any, Callable, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_CELLS: "dict[int, tuple]" = {}  # id(owner of a host matrix) -> (weak reference to the owner, weak reference to the raw frame, engineered names, dtype, shape, strides, data address)
_LOCK = threading.Lock()
_SOURCES_PER_PASS = 128
_PROBE_POINTS = 257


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
    except TypeError:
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


def _specs(raw_frame: Any, names: Sequence[Any]) -> "list[tuple[str, str, int]] | None":
    """``(source, basis, degree)`` of every engineered name, or ``None`` when one does not parse or its source is not a column of ``raw_frame``."""
    from ._basis_name_codes import CODE_TO_BASIS, split_engineered_name
    from ._orthogonal_shared import parse_code_deg_with_basis

    out = []
    for nm in names:
        parts = split_engineered_name(str(nm))
        if len(parts) != 2 or parts[0] not in raw_frame.columns:
            return None
        basis, deg = parse_code_deg_with_basis(parts[1])
        if basis is None or deg is None or basis not in CODE_TO_BASIS.values():
            return None
        out.append((parts[0], basis, int(deg)))
    return out


def _build(cp: Any, raw_frame: Any, specs: "list[tuple[str, str, int]]", dtype: Any) -> Any:
    """The ``(n, len(specs))`` device matrix of the cells, built per pass of at most ``_SOURCES_PER_PASS`` (source, basis) pairs; ``None`` when the store lacks a raw column or an evaluator drops a cell."""
    from ._fe_frame_device_store import frame_matrix
    from ._gpu_resident_basis import _gpu_evaluate_basis_matrix
    from .hermite_fe.shared import robust_axis_enabled

    pairs = list(dict.fromkeys((s, b) for s, b, _d in specs))
    robust = bool(robust_axis_enabled())
    out = cp.empty((len(raw_frame), len(specs)), dtype=dtype)
    for p0 in range(0, len(pairs), _SOURCES_PER_PASS):
        chunk = pairs[p0 : p0 + _SOURCES_PER_PASS]
        where = {pr: i for i, pr in enumerate(chunk)}
        wanted = [(j, where[(s, b)], d) for j, (s, b, d) in enumerate(specs) if (s, b) in where]
        M = frame_matrix(raw_frame, [s for s, _b in chunk], dtype)
        if M is None:
            return None
        degs = sorted({d for _j, _c, d in wanted})
        cand, meta = _gpu_evaluate_basis_matrix(cp, M, [b for _s, b in chunk], degs, robust_axis=robust)
        if cand is None:
            return None
        pos = {(ci, int(d)): k for k, (ci, _b, d) in enumerate(meta)}
        if any((ci, d) not in pos for _j, ci, d in wanted):
            return None
        out[:, [j for j, _c, _d in wanted]] = cand[:, [pos[(ci, d)] for _j, ci, d in wanted]]
        del cand, M
    return out


def _agrees(built: np.ndarray, host: np.ndarray) -> bool:
    """Whether the probe rows of the built cells equal the host ones to float32 rounding: the host cells came out of the same evaluator in another block, whose reductions round differently (3e-5 on values
    of order 10), while a wrong basis, degree or column differs by O(1) of the column's scale."""
    scale = np.nanmax(np.abs(host), axis=0, initial=0.0)
    tol = 1e-4 * np.maximum(scale, 1.0) + 1e-6
    same_nan = np.array_equal(np.isnan(built), np.isnan(host))
    return bool(same_nan and np.all(np.nan_to_num(np.abs(built - host)) <= tol[None, :]))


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
    except Exception as exc:  # no device, out of memory, an evaluator fault: the block is uploaded
        logger.debug("device cells not used (%s: %s)", type(exc).__name__, exc)
        return None


__all__ = ["cells_block", "cells_of", "register_cells"]
