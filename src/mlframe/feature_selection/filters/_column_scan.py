"""Which columns are finite and non-constant: one pass over every column, on the host or on the device.

The binned-aggregate family tests each candidate column of a wide frame (``_auto_detect_numeric_cols``, the group pre-selection of ``_binned_agg_cheap_mi``) with ``np.isfinite(v).all()``, ``np.min(v)`` and
``np.max(v)``: three passes of numpy per column, 18 ms for a 500000-row float32 column (the numpy of this host reduces float32 at 2 GB/s), 7.4 s for 405 columns. ``scan_columns`` makes ONE pass per column and
returns ``(all finite, minimum, maximum)`` of each: on the host through a parallel numba kernel over row blocks, on the device through ``isfinite`` / ``min`` / ``max`` reductions of a stacked block of columns. The
verdicts are exact (a finite flag and two order statistics), so both backends answer alike. Host or device is chosen per call from the kernel-tuning entry ``column_scan_backend`` (work = rows x columns),
else from the ``DEVICE_FALLBACK_ROWS`` floor.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numba
import numpy as np
from numba import prange

from ._ktc_fallback import host_device_sweep, ktc_device_chooser, rows_fallback

logger = logging.getLogger(__name__)

__all__ = ["scan_columns", "finite_non_constant"]

#: rows x columns from which the device scans before a sweep has run.
DEVICE_FALLBACK_ROWS = 20_000_000
#: host bytes of one device block (the stacked copy of its columns).
_BLOCK_BYTES = 128 * 1024 * 1024
_SWEEP_COLS = 40
_SWEEP_ROWS = [_SWEEP_COLS * r for r in (10_000, 50_000, 250_000, 1_000_000)]
_SALT = 1


#: rows per block of the matrix pass.
_ROW_BLOCK = 512


@numba.njit(cache=True, nogil=True, parallel=True)
def _scan_matrix_njit(m, ok_out, lo_out, hi_out):
    """Per column of the ``(n, k)`` matrix ``m``: whether all values are finite, and the minimum and maximum of the finite ones, in one row-major pass over row blocks in parallel."""
    n, k = m.shape
    nb = (n + _ROW_BLOCK - 1) // _ROW_BLOCK
    ok = np.ones((nb, k), dtype=np.bool_)
    lo = np.full((nb, k), np.inf)
    hi = np.full((nb, k), -np.inf)
    for b in prange(nb):
        for i in range(b * _ROW_BLOCK, min(n, b * _ROW_BLOCK + _ROW_BLOCK)):
            for j in range(k):
                x = m[i, j]
                if not np.isfinite(x):
                    ok[b, j] = False
                else:
                    if x < lo[b, j]:
                        lo[b, j] = x
                    if x > hi[b, j]:
                        hi[b, j] = x
    for j in range(k):
        good = True
        mn = np.inf
        mx = -np.inf
        for b in range(nb):
            good = good and ok[b, j]
            mn = min(mn, lo[b, j])
            mx = max(mx, hi[b, j])
        ok_out[j] = good
        lo_out[j] = mn
        hi_out[j] = mx


@numba.njit(cache=True, nogil=True, parallel=True)
def _scan_column_njit(v, n_blocks):
    """``(all finite, min, max)`` of one contiguous column over ``n_blocks`` row blocks in parallel (the minimum and maximum are those of the finite values)."""
    n = v.shape[0]
    step = (n + n_blocks - 1) // n_blocks
    ok = np.ones(n_blocks, dtype=np.bool_)
    lo = np.full(n_blocks, np.inf)
    hi = np.full(n_blocks, -np.inf)
    for b in prange(n_blocks):
        for i in range(b * step, min(n, b * step + step)):
            x = v[i]
            if not np.isfinite(x):
                ok[b] = False
            else:
                if x < lo[b]:
                    lo[b] = x
                if x > hi[b]:
                    hi[b] = x
    return ok.all(), lo.min(), hi.max()


def _partition(columns):
    """``([(matrix, positions, column index of each)], other positions)``: the inputs that are column views of one C-contiguous ``(n, K)`` matrix, grouped by that matrix (a frame built from a 2-D
    array: a column is then ``K * itemsize`` bytes apart row to row and a pass down it costs a cache line an element: 15 ms for 500000 rows, 13 GB of traffic for 400 columns), and the rest. A matrix is
    scanned as a whole only when the inputs are a sizeable share of its columns."""
    groups: dict = {}
    other: list = []
    for pos, c in enumerate(columns):
        base = c.base
        if isinstance(base, np.ndarray) and base.ndim == 2 and base.flags.c_contiguous and c.ndim == 1 and base.shape[0] == c.shape[0] and base.dtype == c.dtype and c.strides[0] == base.strides[0]:
            off = c.__array_interface__["data"][0] - base.__array_interface__["data"][0]
            item = base.dtype.itemsize
            if 0 <= off and off % item == 0 and off // item < base.shape[1]:
                groups.setdefault(id(base), (base, [], []))
                groups[id(base)][1].append(pos)
                groups[id(base)][2].append(off // item)
                continue
        other.append(pos)
    kept = []
    for base, positions, idx in groups.values():
        if len(positions) * 4 >= base.shape[1]:
            kept.append((base, positions, np.asarray(idx, dtype=np.int64)))
        else:
            other.extend(positions)
    return kept, sorted(other)


def _scan_host(columns):
    """The host scan: one row-major parallel pass over each base matrix of strided column views, one parallel pass per other column."""
    k = len(columns)
    finite = np.empty(k, dtype=bool)
    lo = np.empty(k, dtype=np.float64)  # Intentional float64: the minimum and maximum of float32 and float64 columns are compared exactly
    hi = np.empty(k, dtype=np.float64)  # Intentional float64: the minimum and maximum of float32 and float64 columns are compared exactly
    groups, other = _partition(columns)
    for m, positions, idx in groups:
        f = np.empty(m.shape[1], dtype=np.bool_)
        a = np.empty(m.shape[1], dtype=np.float64)  # Intentional float64: the minimum and maximum of float32 and float64 columns are compared exactly
        b = np.empty(m.shape[1], dtype=np.float64)  # Intentional float64: the minimum and maximum of float32 and float64 columns are compared exactly
        _scan_matrix_njit(m, f, a, b)
        finite[positions], lo[positions], hi[positions] = f[idx], a[idx], b[idx]
    for j in other:
        v = np.ascontiguousarray(columns[j])
        finite[j], lo[j], hi[j] = _scan_column_njit(v, int(max(1, min(64, v.shape[0] // 65_536))))
    return finite, lo, hi


def _scan_device(columns):
    """The device scan of blocks of columns (reduced down the rows of an ``(n, b)`` block for the views of one matrix, of a stacked ``(b, n)`` block for the rest); a failure raises."""
    import cupy as cp

    k = len(columns)
    n = int(columns[0].shape[0])
    itemsize = max(int(np.dtype(c.dtype).itemsize) for c in columns)
    width = max(1, _BLOCK_BYTES // max(1, n * itemsize))
    finite = np.empty(k, dtype=bool)
    lo = np.empty(k, dtype=np.float64)  # Intentional float64: the minimum and maximum of float32 and float64 columns are compared exactly
    hi = np.empty(k, dtype=np.float64)  # Intentional float64: the minimum and maximum of float32 and float64 columns are compared exactly

    def reduce_block(block, axis, positions):
        """Reduce one uploaded block and store the answers of ``positions``."""
        fin = cp.isfinite(block)
        finite[positions] = cp.asnumpy(fin.all(axis=axis))
        lo[positions] = cp.asnumpy(cp.where(fin, block, cp.inf).min(axis=axis)).astype(np.float64)  # Intentional float64: exact comparison of ends
        hi[positions] = cp.asnumpy(cp.where(fin, block, -cp.inf).max(axis=axis)).astype(np.float64)  # Intentional float64: exact comparison of ends

    groups, other = _partition(columns)
    for m, positions, idx in groups:
        for j0 in range(0, len(positions), width):
            sel = idx[j0 : j0 + width]
            # (n, b): a row-wise copy of the wanted columns; a run of neighbouring columns is a plain slice (the advanced index of a (500000, 400) matrix took 4 s)
            part = m[:, int(sel[0]) : int(sel[-1]) + 1] if sel.size and int(sel[-1]) - int(sel[0]) + 1 == sel.size and bool((np.diff(sel) == 1).all()) else m[:, sel]
            reduce_block(cp.asarray(np.ascontiguousarray(part)), 0, positions[j0 : j0 + width])
    for j0 in range(0, len(other), width):
        pos = other[j0 : j0 + width]
        reduce_block(cp.asarray(np.stack([np.asarray(columns[p]) for p in pos])), 1, pos)
    return finite, lo, hi


def _sweep_inputs(dims: dict) -> tuple:
    """40 float32 columns of ``dims["n_samples"] / 40`` rows, a few with a NaN or a constant."""
    n = max(1000, int(dims["n_samples"]) // _SWEEP_COLS)
    rng = np.random.default_rng(0)
    cols = [rng.standard_normal(n).astype(np.float32) for _ in range(_SWEEP_COLS)]
    cols[3][n // 2] = np.nan
    cols[7][:] = 1.0
    return (cols,)


def _sweep_host(columns: Any) -> np.ndarray:
    """The host scan as one comparable matrix."""
    f, lo, hi = _scan_host(columns)
    return np.column_stack([f.astype(np.float64), lo, hi])  # Intentional float64: comparison matrix


def _sweep_device(columns: Any) -> np.ndarray:
    """The device scan as one comparable matrix."""
    f, lo, hi = _scan_device(columns)
    return np.column_stack([f.astype(np.float64), lo, hi])  # Intentional float64: comparison matrix


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="column_scan_backend",
        variant_fns=(_scan_matrix_njit, _scan_column_njit),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=0.0, atol=0.0, residency=False),  # the columns live in a host frame in both cases
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="column_scan_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("kernel_tuner spec build for column_scan_backend failed: %s", e)
    _SPEC = None

column_scan_device_chosen = ktc_device_chooser(__name__, "column_scan_backend", env="MLFRAME_COLUMN_SCAN_DEVICE", pairs=True)


def scan_columns(columns: Sequence[np.ndarray]) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """``(all finite, minimum, maximum)`` of each column of ``columns`` (equal-length 1-D arrays), on the backend the tuning entry chooses; the device falls back to the host on any failure."""
    if len(columns) == 0:
        z = np.empty(0)
        return np.empty(0, dtype=bool), z, z
    if column_scan_device_chosen(int(columns[0].shape[0]), len(columns)):
        try:
            return _scan_device(columns)
        except Exception as exc:  # no device / out of memory: the host scan answers
            from mlframe.utils.log_throttle import log_throttle

            log_throttle(logger, "column_scan_device_failed", logging.WARNING, "device column scan failed (%s: %s); the host scan runs", type(exc).__name__, exc)
    return _scan_host(columns)


def finite_non_constant(columns: Sequence[np.ndarray]) -> np.ndarray:
    """Boolean mask of the columns that are all finite and not constant (``min != max``)."""
    f, lo, hi = scan_columns(columns)
    return f & (lo != hi)
