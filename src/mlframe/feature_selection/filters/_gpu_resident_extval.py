"""Device-born external-validation candidate materialise + discretise (Phase-1 residency).

The external-validation MI sweep in ``_emit_pair_features`` builds ``out[:, e*n_ops+o] = op_o(param_a, ext_e)`` for every (external_factor x binary_op)
candidate on the HOST (``_materialise_extval_njit``, double) and then uploads the whole ``(n, K)`` float buffer to ``gpu_discretize_codes_host`` for binning - a
bulk H2D of the candidate VALUES (measured ~46 MB on the F2 1M/30k STRICT-resident fit). This module builds the SAME candidate matrix RESIDENT on the device
(double, matching the njit arithmetic op-for-op) and quantile-bins it resident, so ONLY ``param_a`` + the external-factor columns cross H2D (once, small), never
the ``(n, K)`` matrix.

SELECTION-EQUIVALENCE: the device ops are the exact double numpy bin_func semantics (see ``_extval_op_gpu``); NaN/inf are NOT scrubbed - they flow into the
resident binner exactly as the CPU path's ``nanpercentile`` (NaN-ignoring edges) + ``searchsorted`` (NaN/inf -> rightmost bin) handle them
(``_gpu_resident_discretize_codes`` is the same binner ``gpu_discretize_codes_host`` uses, verified bit-identical to ``discretize_2d_quantile_batch``). So the
codes match the host path except for GPU FP reduction order in the percentile edges (~1e-15, below the equi-frequency binner's boundary tolerance). Any
cupy/device fault returns ``None`` -> the caller keeps the exact host njit + upload path (correctness first; the device path is a residency optimisation, never
a correctness risk).
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

import threading
import weakref
import numpy as np

from ._device_power import nan_sign
from ._fe_usability_signal import _crit_np_dtype

from mlframe.utils.env_flags import env_flag
from ._oom_retry import oom_resilient, reraise_oom


def _extval_op_gpu(cp, op: int, a, b):
    """One binary op on device in double, byte-faithful to ``_materialise_extval_njit`` (``_NJIT_BINARY_OP_CODES``:
    0=mul 1=add 2=sub 3=div 4=max 5=min 6=abs_diff 7=signed 8=ratio_abs). No NaN scrub: NaN/inf propagate exactly as the numpy bin_funcs produce them (the resident
    binner routes them to the rightmost bin, as searchsorted does on the CPU)."""
    if op == 0:  # mul
        return a * b
    if op == 1:  # add
        return a + b
    if op == 2:  # sub
        return a - b
    if op == 3:  # div = _safe_div: exact x/y for y != 0, eps floor only on an exact-zero denominator
        return a / cp.where(b == 0.0, cp.asarray(1e-9, dtype=a.dtype), b)
    if op == 4:  # max = np.maximum (nan-propagating)
        return cp.maximum(a, b)
    if op == 5:  # min = np.minimum (nan-propagating)
        return cp.minimum(a, b)
    if op == 6:  # abs_diff = |a - b|
        return cp.abs(a - b)
    if op == 7:  # signed = sign(a) * |b| (nan-propagating; sign(0)=0)
        return nan_sign(cp, a) * cp.abs(b)
    # op == 8: ratio_abs = a / (|b| + 1)
    return a / (cp.abs(b) + 1.0)


_EXT_COLUMNS: dict = {}  # (ids of the external columns, n, dtype) -> (weak references to them, their resident device columns)
_EXT_COLUMNS_LOCK = threading.Lock()
_EXT_COLUMNS_MAX = 4


def _resident_operands_of(param_b_list, resident_operand, dtype):
    """The resident operands of the external columns: one block upload for the columns the cache misses (``resident_operands``), the caller's per-column ``resident_operand`` for any other uploader."""
    from ._fe_resident_operands import resident_operand as shared_operand, resident_operands

    if resident_operand is shared_operand:
        return resident_operands(param_b_list, dtype=dtype)
    return [resident_operand(pb, ("extval_ext",), dtype=dtype) for pb in param_b_list]


def _external_columns(cp, param_b_list, n, dtype, resident_operand):
    """The resident device columns ``(n,)`` of the external columns (contiguous, in ``dtype``), or ``None`` when one has the wrong length. Every candidate of a pair step validates against the
    SAME external columns: the lookups (one content probe per column, 106 per candidate before: 0.45 s of the binary 100000 x 100 pair search) run once per list of column objects. The memo keeps
    the columns the resident-operand cache already holds, not a stacked copy: a fit that cycles through more lists than it keeps (39 lists of up to 251 columns in the 100000 x 1000 fit) rebuilt a
    50 MB stack for every call, and the candidate kernel reads the columns where they are.
    """
    key = (tuple(id(pb) for pb in param_b_list), int(n), str(np.dtype(dtype)))
    with _EXT_COLUMNS_LOCK:  # one lock across the lookup, the build and the store: a second thread asking for the same list waits for the columns instead of probing them again
        hit = _EXT_COLUMNS.get(key)
        if hit is not None and all(ref() is pb for ref, pb in zip(hit[0], param_b_list)):
            return hit[1]
        cols = []
        for b in _resident_operands_of(param_b_list, resident_operand, dtype):  # the crit dtype of the candidate matrix (float32 by default)
            b = cp.ascontiguousarray(b.ravel())
            if b.shape[0] != n:
                return None
            cols.append(b)
        try:
            refs = [weakref.ref(pb) for pb in param_b_list]
        except TypeError:  # best-effort: an operand that cannot be weakly referenced is not cached; the columns are returned looked up
            return cols
        _EXT_COLUMNS[key] = (refs, cols)
        while len(_EXT_COLUMNS) > _EXT_COLUMNS_MAX:
            _EXT_COLUMNS.pop(next(iter(_EXT_COLUMNS)))  # evict-ok: memo; a miss looks the columns up again
    return cols


def _candidate_matrix(cp, pa, param_b_list, ops, n, n_ops, resident_operand, ext_range=None):
    """The ``(n, n_ext * n_ops)`` device matrix (crit dtype) of ``op_o(pa, ext_e)`` (ext-outer / op-inner), or ``None`` when an external column has the wrong length. ``ext_range`` ``(lo, hi)``
    builds the columns of the external factors ``lo`` to ``hi`` only (a slice of the one list of all of them, so a block adds no entry to its memo).

    The fused kernel computes all cells in one launch (``MLFRAME_EXTVAL_FUSED=0`` selects the per-column cupy loop).

    bench-attempt-rejected (2026-08-03): batching across ext factors via one (n, n_ext) stacked matrix + broadcasting (pa[:, None] op B) per op -- reducing
    n_ext*n_ops single-column kernel launches to n_ops broadcast launches -- was measured 0.85x (SLOWER) on n=1.62M/n_ext=20/n_ops=9 (2529ms -> 2967ms, warm,
    best-of-10): the stack itself costs n_ext column-assignment launches and the broadcast op does more elementwise work per launch. The fused kernel avoids both.
    """
    cols = _external_columns(cp, param_b_list, n, pa.dtype, resident_operand)
    if cols is None:
        return None
    if ext_range is not None:
        cols = cols[int(ext_range[0]) : int(ext_range[1])]
    if env_flag("MLFRAME_EXTVAL_FUSED", True):
        from ._gpu_resident_extval_fused import fused_extval_candidates_from_columns, fused_extval_candidates_staged

        ops_dev = cp.asarray(ops, dtype=cp.int32)
        staged = fused_extval_candidates_staged(cp, pa, cols, ops_dev)
        return staged if staged is not None else fused_extval_candidates_from_columns(cp, pa, cols, ops_dev)
    bs = list(cols)
    out_dev = cp.empty((n, len(bs) * n_ops), dtype=pa.dtype)
    for _e, b in enumerate(bs):
        _base = _e * n_ops
        for _o in range(n_ops):
            out_dev[:, _base + _o] = _extval_op_gpu(cp, int(ops[_o]), pa, b)
    return out_dev


def _codes_of(cp, out_dev, nbins: int, cd: np.dtype) -> Any:
    """The device codes of the candidate columns ``out_dev`` in ``cd`` (the finite binner, or the NaN-aware one when a column holds a NaN), or ``None`` when a column needs the host binner."""
    from ._gpu_resident_discretize import _gpu_resident_discretize_codes  # same binner as gpu_discretize_codes_host

    from ._device_finite import all_finite

    if bool(all_finite(cp, out_dev)):  # one reduction launch
        codes_dev = _gpu_resident_discretize_codes(out_dev, int(nbins), out_dtype=cd)  # the binner writes the code dtype: no cast launch after it
    else:
        # The host binner takes the quantile edges over the non-NaN rows of a column; the finite-path device binner takes them over all rows (NaN sorted last), which turns upper edges NaN and gives a different contingency
        # table. A NaN-aware device binner reproduces the host codes exactly (a missing external factor is the usual cause); an infinite value or a column with fewer than two numbers still goes to the host binner.
        from ._gpu_nan_quantile_codes import quantile_codes_with_nan_columns

        codes_dev = quantile_codes_with_nan_columns(out_dev, int(nbins))
        if codes_dev is None:
            return None
    return codes_dev.astype(cp.dtype(cd), copy=False) if codes_dev.dtype != cd else codes_dev


def _blocked_host_codes(cp, pa, param_b_list, ops, n: int, n_ops: int, nbins: int, cd: np.dtype, resident_operand) -> "Optional[np.ndarray]":
    """The ``(n, n_ext * n_ops)`` host codes built a block of external factors at a time on the device, for a candidate matrix the free VRAM cannot hold whole: each block's candidates are made and
    binned on the device and only its codes come back. A column is binned on its own, so the codes are those of the whole matrix. ``None`` when not even one factor fits or a column needs the
    host binner (the caller's host path then runs, as for the whole matrix)."""
    from ._device_blocks import first_block, run_column_blocks

    n_ext = len(param_b_list)
    block = first_block(cp, n, n_ext, n_ops * np.dtype(pa.dtype).itemsize, 4)  # the candidates, the binner's sort and edges, the codes
    if block < 1:
        return None
    out = np.empty((n, n_ext * n_ops), dtype=cd)
    failed: list[Any] = []

    def work(lo: int, hi: int) -> None:
        """Make, bin and copy back the candidates of the external factors ``lo`` to ``hi``."""
        if failed:
            return
        cand = _candidate_matrix(cp, pa, param_b_list, ops, n, n_ops, resident_operand, ext_range=(lo, hi))
        codes = None if cand is None else _codes_of(cp, cand, nbins, cd)
        del cand
        if codes is None:
            failed.append(lo)
            return
        out[:, lo * n_ops : hi * n_ops] = cp.asnumpy(codes)

    run_column_blocks(cp, n_ext, block, work)
    if failed:
        return None
    log_throttle(logger, "extval_blocked", logging.INFO, "gpu_materialise_extval_codes_host: the (n=%d, K=%d) candidates were made and binned on the device in blocks of %d external factors", n, n_ext * n_ops, block)
    return out


@oom_resilient
def gpu_materialise_extval_codes_host(
    param_a: np.ndarray, param_b_list: Sequence[np.ndarray], op_codes: np.ndarray, nbins: int,
    *, dtype: Any = np.int8, defer_host_fill: bool = False, param_a_dev: Any = None,
) -> Optional[np.ndarray]:
    """Device twin of ``_materialise_extval_njit`` + discretise. Materialises ``out[:, e*n_ops+o] = op_o(param_a, param_b_list[e])`` RESIDENT in double
    (ext-outer/op-inner order, matching the njit column layout), quantile-bins it resident, and returns the ``(n, K)`` host codes of ``dtype``. The candidate VALUES
    never cross H2D - only ``param_a`` + the external-factor columns upload (once, small). Returns ``None`` on any cupy/device fault (caller keeps the host path).
    ``op_codes`` are the ``_NJIT_BINARY_OP_CODES`` in bin_func-registry order (the SAME array the njit kernel walks). ``defer_host_fill=True`` (the caller feeds the
    codes straight to the resident noise gate) returns an unfilled host buffer with the device codes registered for in-place consumption instead of copying them
    back. ``param_a_dev`` is ``param_a`` already on the device (``param_a`` itself may then be ``None``), which skips the copy back and re-upload of the survivor
    column."""
    # Codes live in [0, nbins-1]; the default int8 is C signed char (-128..127) so nbins>128 wraps the top bins negative. A dtype/nbins contract violation is a
    # programming error, not a device fault - raise it BEFORE the cupy try (which swallows to None) so it surfaces instead of masquerading as a GPU-miss.
    _cd = np.dtype(dtype)
    if np.issubdtype(_cd, np.integer) and np.iinfo(_cd).max < int(nbins) - 1:
        raise ValueError(f"dtype {_cd} cannot represent codes up to nbins-1={int(nbins) - 1} (max={np.iinfo(_cd).max})")
    try:
        import cupy as cp
        from ._fe_resident_operands import resident_operand  # content-keyed device cache (dedups repeated operands)
        from ._gpu_resident_fe import (
            _stash_deferred_host_fill,
            _stash_resident_codes,
            fe_gpu_defer_host_codes_enabled,
            fe_gpu_resident_codes_enabled,
        )
    except ImportError as _exc:
        logger.debug("gpu_materialise_extval_codes_host fell back to its default after %s", type(_exc).__name__)
        return None
    try:
        # param_a + each external-factor column ride the content-keyed resident cache: the SAME ext-factor
        # content reused across pairs uploads ONCE (dedup), and each is a f64 device array here.
        _real = _crit_np_dtype()
        pa = resident_operand(param_a, ("extval_pa",), dtype=_real).ravel() if param_a_dev is None else param_a_dev.astype(_real, copy=False).ravel()
        n = int(pa.shape[0])
        _ops = np.asarray(op_codes).ravel()
        n_ops = int(_ops.shape[0])
        n_ext = len(param_b_list)
        if n == 0 or n_ops == 0 or n_ext == 0:
            return None
        K = n_ext * n_ops
        # Cushion-check BEFORE the (n, K) candidate matrix: without it, a device pool already pinned at its limit (e.g. by the resident-operand cache) fails this call's
        # allocation on EVERY (base, external-factor-set) pair with the SAME OutOfMemoryError, each attempt paying cupy's own allocator work for a request that cannot
        # succeed until something else frees VRAM (the exact pattern fixed in perm_null_residue_mis_resident). One cheap memGetInfo here skips straight to the host path.
        from ._fe_gpu_vram import fe_gpu_has_vram_cushion

        if not fe_gpu_has_vram_cushion(n * K * np.dtype(_real).itemsize):
            # the whole matrix does not fit: blocks of external factors, the codes coming back to the host (the host path would build an (n, K) double buffer and upload it to bin it)
            blocked = _blocked_host_codes(cp, pa, param_b_list, _ops, n, n_ops, int(nbins), _cd, resident_operand)
            if blocked is None:
                log_throttle(logger, "extval_vram_cushion", logging.INFO, "gpu_materialise_extval_codes_host: no VRAM cushion for the (n=%d, K=%d) candidates; using the host path", n, K)
            return blocked
        out_dev = _candidate_matrix(cp, pa, param_b_list, _ops, n, n_ops, resident_operand)
        if out_dev is None:
            return None
        codes_dev = _codes_of(cp, out_dev, int(nbins), _cd)
        if codes_dev is None:
            log_throttle(logger, "extval_nonfinite_candidates", logging.INFO, "gpu_materialise_extval_codes_host: infinite or near-empty candidate columns (n=%d, K=%d); using the host binner", n, K)
            return None
        if defer_host_fill and fe_gpu_resident_codes_enabled() and fe_gpu_defer_host_codes_enabled():
            # The codes stay RESIDENT: the noise gate consumes the device copy in place (take_resident_codes) and never reads the host array, so the
            # (n, K) D2H is skipped. ``out`` is UNFILLED; a host-reading consumer (analytic / CPU / non-resident gate) fills it on demand via
            # ensure_host_codes_filled, with exactly the bytes the eager D2H below would have produced.
            out = np.empty((n, K), dtype=_cd)
            _stash_resident_codes(out, codes_dev)
            _stash_deferred_host_fill(out, codes_dev)
            return out
        return np.asarray(cp.asnumpy(codes_dev))
    except Exception as e:
        reraise_oom(e)
        log_throttle(logger, "extval_device_failed", logging.WARNING, "device-resident extval materialise+discretize failed, the host njit + upload path is used: %s", e)
        try:
            import cupy as _cp

            if isinstance(e, _cp.cuda.memory.OutOfMemoryError):
                from ._fe_gpu_vram import note_gpu_oom

                note_gpu_oom()  # arm the shared cooldown even though the cushion check above passed - a race against another allocation can still OOM here.
        except Exception:  # nosec B110 - best-effort cooldown note, never let it mask the original failure
            logger.debug("GPU out-of-memory cooldown note failed", exc_info=True)
        return None


__all__ = ["gpu_materialise_extval_codes_host"]
