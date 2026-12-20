"""Per-column finiteness of the frame matrices of the selector fits in flight, shared by the stages that each scanned the whole matrix.

At 100000 x 10000 the fit-entry inf check (``finite_frame_columns``) and the honest spec (``columns_all_finite``) each made one parallel pass over the same
4 GB float32 matrix, 0.61 + 0.63 s. The first pass records its flags here and the later one picks its columns out of them. The shared column scan of a matrix
(``_frame_column_scan.matrix_scan``: counts, ``varies`` and digest lanes, made by the degenerate audit, the inf check or the full content hash, whichever reads the matrix first) is
kept here too, keyed by the matrix's memory, and its finite counts answer the flag lookups.

The memo is live only while a fit runs (``begin_fit`` / ``end_fit`` from the fit wrapper): every fit entry empties it, so a frame mutated in place between two
fits is scanned again, and outside a fit nothing is kept or served. Entries hold the matrix itself, so its ``id`` cannot be reused by another array while
the entry lives; the last fit out drops them."""

from __future__ import annotations

import threading
from typing import Any, Optional, Sequence

import numpy as np

_LOCK = threading.RLock()  # re-entrant: ``_entry`` takes it again under its callers' hold
_IN_FLIGHT = 0
_MEMO: dict = {}


def begin_fit() -> None:
    """A fit enters: empty the memo (a frame changed since an earlier fit must be scanned again) and serve it until the last fit leaves."""
    global _IN_FLIGHT
    with _LOCK:
        _IN_FLIGHT += 1
        _MEMO.clear()


def end_fit() -> None:
    """A fit leaves; the last one out drops every entry (and with them the references to the frame matrices)."""
    global _IN_FLIGHT
    with _LOCK:
        _IN_FLIGHT = max(0, _IN_FLIGHT - 1)
        if _IN_FLIGHT == 0:
            _MEMO.clear()


def cached_column_flags(base: Any, idx: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """The recorded finite flags of the columns ``idx`` (all columns when ``None``) of the matrix ``base``, or ``None``: no fit in flight, the matrix not scanned in this one, or one of
    the columns not recorded (the device inf check records the columns it read, not always the whole matrix). A recorded column scan of ``base`` answers too."""
    with _LOCK:
        if not _IN_FLIGHT:
            return None
        hit = _MEMO.get(id(base))
    if hit is not None and hit[0] is base:
        _base, flags, known = hit
        if idx is None and bool(known.all()):
            return np.asarray(flags)
        if idx is not None and bool(known[idx].all()):
            return np.asarray(flags[idx])
    scan = cached_matrix_scan(base) if isinstance(base, np.ndarray) and base.ndim == 2 else None
    if scan is None:
        return None
    fin: np.ndarray = scan.n_fin == int(base.shape[0])
    return fin if idx is None else fin[idx]


def _scan_key(M: np.ndarray) -> tuple:
    """The memo key of a matrix's column scan: its memory and layout, so another view object of the same memory (pandas hands out a new transposed view per read) finds it."""
    return ("scan", M.__array_interface__["data"][0], M.shape, M.strides, M.dtype.str)


def cached_matrix_scan(M: np.ndarray) -> Any:
    """The column scan recorded for the matrix ``M`` in the fit in flight, or ``None``."""
    with _LOCK:
        if not _IN_FLIGHT:
            return None
        hit = _MEMO.get(_scan_key(M))  # id-key-ok: the entry holds M, so the memory its key names cannot be freed and reused while the entry lives
    return None if hit is None else hit[1]


def record_matrix_scan(M: np.ndarray, scan: Any) -> None:
    """Keep the column scan of ``M`` for the fit in flight (nothing outside a fit). The entry holds ``M``, so its memory, which the key names, cannot be reused while the entry lives."""
    with _LOCK:
        if _IN_FLIGHT:
            _MEMO[_scan_key(M)] = (M, scan)


def _entry(base: np.ndarray) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """The memo entry of ``base`` (created empty when absent); the caller has checked a fit is in flight and holds ``_LOCK`` across reading and filling the entry."""
    with _LOCK:
        hit = _MEMO.get(id(base))
        if hit is None or hit[0] is not base:
            k = int(base.shape[1])
            hit = (base, np.zeros(k, dtype=np.bool_), np.zeros(k, dtype=np.bool_))
            _MEMO[id(base)] = hit
        return hit


def frame_column_flags(base: np.ndarray) -> np.ndarray:
    """``finite_columns(base)``: the recorded flags when this fit already scanned ``base``, else one parallel pass, recorded while a fit is in flight."""
    from ._fast_host_ops import finite_columns

    got = cached_column_flags(base)
    if got is not None:
        return np.array(got)
    with _LOCK:
        live = bool(_IN_FLIGHT)
    if live:  # the full content hash of the fit reads the same matrix: one column scan serves both
        from ._frame_column_scan import matrix_scan

        scan = matrix_scan(base)
        if scan is not None:
            flags: np.ndarray = scan.n_fin == int(base.shape[0])
            return flags
    flags = finite_columns(base)
    with _LOCK:
        if _IN_FLIGHT:
            _b, f, known = _entry(base)
            f[:] = flags
            known[:] = True
    return flags


def record_array_flags(arrays: "Sequence[Any]", flags: "Sequence[bool]") -> None:
    """Record ``flags[j]`` (column ``arrays[j]`` holds no NaN or infinity) for each array that is a column view of a frame matrix, the layouts ``columns_all_finite`` groups by (a column of
    a row-major matrix, or a contiguous column of a column-major one). Does nothing outside a fit."""
    from ._fast_host_ops import _column_in_fmatrix, _column_in_matrix

    with _LOCK:
        if not _IN_FLIGHT:
            return
    picked: list = []
    for a, ok in zip(arrays, flags):
        if not (isinstance(a, np.ndarray) and a.ndim == 1 and a.dtype.kind == "f"):
            continue
        w = _column_in_matrix(a)
        if w is None:
            w = _column_in_fmatrix(a)
        if w is not None:
            picked.append((w[0], w[1], bool(ok)))
    if not picked:
        return
    with _LOCK:
        if not _IN_FLIGHT:
            return
        for base, j, ok in picked:
            _b, f, known = _entry(base)
            f[j] = ok
            known[j] = True
