"""Per-column finiteness of the frame matrices of the selector fits in flight, shared by the stages that each scanned the whole matrix.

At 100000 x 10000 the fit-entry inf check (``finite_frame_columns``) and the honest spec (``columns_all_finite``) each made one parallel pass over the same
4 GB float32 matrix, 0.61 + 0.63 s. The first pass records its flags here and the later one picks its columns out of them.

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
    the columns not recorded (the device inf check records the columns it read, not always the whole matrix)."""
    with _LOCK:
        if not _IN_FLIGHT:
            return None
        hit = _MEMO.get(id(base))
    if hit is None or hit[0] is not base:
        return None
    _base, flags, known = hit
    if idx is None:
        return flags if bool(known.all()) else None
    return flags[idx] if bool(known[idx].all()) else None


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
