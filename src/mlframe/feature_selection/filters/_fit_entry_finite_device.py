"""Fit-entry finiteness scans of the raw frame on the device.

Two fit-entry checks read every raw column on the host: the +/-inf guard of ``_validate_inputs`` (0.17 s at 100000 x 1000) and the non-finite mask the include-numeric NaN guard and the
missingness FE read (0.27 s). The columns go to the frame store (:mod:`._fe_frame_device_store`), which the device stages of the fit read again, and the reductions run there; only a flag per
column and the masks of the columns that have non-finite cells come back. ``None`` from either function sends the caller to its host loop (no device, the store off or too small, a column
that does not cast)."""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_MIN_CELLS = 1 << 20  # below about a million cells the host loop is as fast as the device round trip


def _device_rows(frame: Any, names: Sequence[Any]) -> Any:
    """The ``(k, n)`` device matrix of the columns ``names`` of the pandas ``frame`` in their own dtype (stored once per fit), or ``None``."""
    if not names or not hasattr(frame, "columns") or not hasattr(frame, "iloc") or len(frame) * len(names) < _MIN_CELLS:
        return None
    by_name = dict(zip(frame.columns, frame.dtypes))  # the dtypes read once for the frame: frame[c] built a Series per column (10000 of them at 100000 x 10000)
    dtypes = {np.dtype(by_name[c]) if c in by_name else np.dtype(frame[c].dtype) for c in names}
    if len(dtypes) != 1 or next(iter(dtypes)).kind not in "fiu":
        return None
    from ._fe_frame_device_store import _enabled, frame_matrix

    if not _enabled():
        return None
    return frame_matrix(frame, list(names), rows=True)


def _column_in_colmajor_matrix(c: np.ndarray) -> "tuple[np.ndarray, int] | None":
    """``(column-major (n, K) matrix, column index)`` when the 1-D ``c`` is a contiguous column of one: a column of an F-ordered ``(n, K)`` array, or a row of a C-ordered ``(K, n)`` block (the
    layout pandas keeps its float columns in); else ``None``."""
    base = c.base
    if not (isinstance(base, np.ndarray) and base.ndim == 2 and c.ndim == 1 and base.dtype == c.dtype and c.strides[0] == c.dtype.itemsize):
        return None
    n = int(c.shape[0])
    if base.flags.f_contiguous and base.shape[0] == n:
        mat = base
    elif base.flags.c_contiguous and base.shape[1] == n:
        mat = base.T
    else:
        return None
    off = c.__array_interface__["data"][0] - base.__array_interface__["data"][0]
    step = n * c.dtype.itemsize
    if n == 0 or off < 0 or off % step or off // step >= mat.shape[1]:
        return None
    return mat, off // step


def _block_owner(M: np.ndarray) -> np.ndarray:
    """The matrix the fit memo keys the block view ``M`` of ``fe_numpy_blocks`` by: the array ``M`` views when it has ``M``'s memory and layout (the user's 2-D array of a frame built
    from one, which the device inf check records its flags under), else ``M`` (the scan memo finds any view of the same memory)."""
    base = M.base
    if (
        isinstance(base, np.ndarray)
        and base.shape == M.shape
        and base.strides == M.strides
        and base.__array_interface__["data"][0] == M.__array_interface__["data"][0]
    ):
        return base
    return M


def _finite_block_columns(frame: Any, names: Sequence[Any], target: np.dtype) -> "tuple[set, list] | None":
    """``(finite, rest)`` from the numpy blocks of a pandas frame with unique names: ``finite`` the names among ``names`` in a contiguous block of ``target`` dtype without a non-finite
    cell (one flag pass per block, no lookup or address read per column: 0.3 s of them at 10000 columns), ``rest`` the names in a strided block of ``target`` dtype (a column slice
    of a wider matrix), left to the per-column grouping. ``None`` when the frame has repeated names or no readable blocks."""
    from ._fe_frame_ops import fe_numpy_blocks
    from ._fit_finite_memo import frame_column_flags

    if not getattr(getattr(frame, "columns", None), "is_unique", False):
        return None
    blocks = fe_numpy_blocks(frame)
    if blocks is None:
        return None
    position = {c: j for j, c in enumerate(frame.columns)}
    wanted = {position[c]: c for c in names if c in position}
    finite: set = set()
    rest: list = []
    for locs, M in blocks:
        if M.dtype != target or M.ndim != 2 or M.shape[1] == 0:
            continue
        hits = [(q, wanted[j]) for q, j in enumerate(locs.tolist()) if j in wanted]
        if not hits:
            continue
        if not (M.flags.c_contiguous or M.flags.f_contiguous):
            rest.extend(c for _q, c in hits)
            continue
        fin = frame_column_flags(_block_owner(M))
        finite.update(c for q, c in hits if fin[q])
    return finite, rest


def finite_frame_columns(frame: Any, names: Sequence[Any], dtype: Any) -> set:
    """The names among ``names`` whose columns are views of one ``(n, K)`` matrix of ``dtype`` (a frame built from a 2-D array, row- or column-major, or pandas' own block) and hold no
    non-finite cell: one parallel pass over each such matrix (``finite_columns``) instead of a pass per column. The host loop then masks only the other columns: at 100000 x 10000 it read every
    column a cache line per element (40 KB apart) when the store declined the device route, and on a column-major frame it converted each column and allocated its mask, 7 s with the card idle.
    A column of another dtype or layout is not in the set (the caller's loop decides it).
    A pandas frame with unique names is read by its numpy blocks (:func:`_finite_block_columns`); the other columns are grouped by the memory and layout of the matrix they view (grouping by
    the view object read pandas' own block once per column: 300 passes over the matrix of a 300-column frame)."""
    from ._fast_host_ops import _column_in_matrix
    from ._fe_frame_ops import fe_column_values
    from ._fit_finite_memo import frame_column_flags

    target = np.dtype(dtype)
    got = _finite_block_columns(frame, names, target)
    out: set = set() if got is None else got[0]
    groups: dict = {}
    for c in names if got is None else got[1]:
        try:
            arr = fe_column_values(frame, c)
        except (KeyError, ValueError, TypeError):  # best-effort: an absent or duplicated name is left to the caller's loop
            continue
        w = _column_in_matrix(arr) if isinstance(arr, np.ndarray) and arr.dtype == target else None
        if w is None and isinstance(arr, np.ndarray) and arr.dtype == target:
            w = _column_in_colmajor_matrix(arr)
        if w is not None:
            M = w[0]
            groups.setdefault((M.__array_interface__["data"][0], M.shape, M.strides), (M, []))[1].append((c, w[1]))
    for base, members in groups.values():
        fin = frame_column_flags(base)  # recorded for the honest spec's finite pass over the same matrix
        out.update(c for c, j in members if fin[j])
    return out


def inf_and_finite_columns_device(frame: Any, names: Sequence[Any]) -> "tuple[np.ndarray, np.ndarray] | None":
    """``(has inf, all finite)``, two ``(k,)`` bool arrays over the columns ``names`` of ``frame`` from one device matrix and one copy back; ``None`` when the device route does not
    apply. The finite flags are what the honest spec's pass over the same columns computes (``_fit_finite_memo.record_array_flags`` keeps them for it)."""
    try:
        M = _device_rows(frame, names)
        if M is None:
            return None
        import cupy as cp

        both = cp.asnumpy(cp.stack([cp.isinf(M).any(axis=1), cp.isfinite(M).all(axis=1)]))
        return np.asarray(both[0]), np.asarray(both[1])
    except Exception as exc:  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        from ._oom_retry import reraise_oom

        reraise_oom(exc)
        logger.debug("device inf scan not used (%s: %s)", type(exc).__name__, exc)
        return None


def nonfinite_masks_device(frame: Any, names: Sequence[Any], dtype: Any) -> "dict | None":
    """``{name: mask}`` of the columns of ``frame`` that hold a cell which is not finite once cast to ``dtype`` (NaN, +/-inf, or a value past the dtype's range), the mask a host bool array;
    ``None`` when the device route does not apply."""
    try:
        M = _device_rows(frame, names)
        if M is None:
            return None
        import cupy as cp

        target = np.dtype(dtype)
        bad = ~cp.isfinite(M.astype(target, copy=False))  # cast first, as the host loop does: a value past the range of ``dtype`` turns into inf there too
        hit = np.flatnonzero(cp.asnumpy(bad.any(axis=1)))
        if hit.size == 0:
            return {}
        masks = cp.asnumpy(bad[cp.asarray(hit)])
        return {names[int(j)]: masks[r] for r, j in enumerate(hit.tolist())}
    except Exception as exc:  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        from ._oom_retry import reraise_oom

        reraise_oom(exc)
        logger.debug("device non-finite scan not used (%s: %s)", type(exc).__name__, exc)
        return None
