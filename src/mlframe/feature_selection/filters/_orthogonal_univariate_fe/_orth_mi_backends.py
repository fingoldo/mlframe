"""Batch MI(X_j; y) backends for the orthogonal-basis FE selectors.

Two interchangeable implementations - the sklearn ``mutual_info_score`` reference loop and the numba/cupy batch dispatcher routed through
``hermite_fe.plugin_mi_classif_batch_dispatch`` - plus the import-time backend chooser (`_select_mi_backend` / `_MI_BACKEND`) and the public
``_mi_classif_batch`` entry point the orth-FE family and many sibling modules import.
"""
from __future__ import annotations

from mlframe.system import host_memory
from typing import TYPE_CHECKING, Any, Optional, cast

import functools
import logging

import numpy as np
from mlframe.feature_selection.filters._fast_host_ops import finite_columns as _finite_columns  # column finiteness without an X-sized boolean temporary

from mlframe.utils.log_throttle import log_throttle
from mlframe._numba_parallel_guard import parallel_kernel_entry
from .._oom_retry import oom_resilient, reraise_oom

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


def contingency_mi_nats(a: np.ndarray, b: np.ndarray) -> float:
    """Plug-in mutual information (nats) of two label vectors: ``sum_ij p_ij log(p_ij / (p_i p_j))`` over their contingency table (what ``sklearn.metrics.mutual_info_score`` returns, 0.0 for an empty input)."""
    if a.size == 0:
        return 0.0
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    ia = ia.ravel()
    ib = ib.ravel()
    nb = int(ib.max()) + 1
    table = np.bincount(ia * nb + ib, minlength=(int(ia.max()) + 1) * nb).reshape(-1, nb).astype(np.float64)  # Intentional float64: counts and logs accumulate in double
    n = table.sum()
    row = table.sum(axis=1, keepdims=True)
    col = table.sum(axis=0, keepdims=True)
    mask = table > 0
    outer = (row @ col)[mask]
    return float(max(0.0, np.sum(table[mask] / n * np.log(table[mask] * n / outer))))


def _mi_classif_batch_sklearn(X: np.ndarray, y: np.ndarray, *, nbins: int = 10) -> np.ndarray:
    """Per-column quantile-bin + plug-in mutual information reference path (the name is historical: it called ``sklearn.metrics.mutual_info_score`` once; ``contingency_mi_nats`` is the same number).

    Kept as the fallback when numba is unavailable AND when the caller explicitly opts out via ``MLFRAME_NUMBA_MI=0``. Returns MI in nats.
    """
    _n, p = X.shape
    # Intentional float64: MI output vector accumulated per column and returned f64 (output contract for the ranking).
    mis = np.zeros(p, dtype=np.float64)
    for j in range(p):
        col = X[:, j]
        finite = np.isfinite(col)
        if not finite.any():
            mis[j] = 0.0
            continue
        col_f = col[finite]
        try:
            edges = np.quantile(col_f, np.linspace(0.0, 1.0, nbins + 1)[1:-1])
            edges = np.unique(edges)
            if edges.size == 0:
                mis[j] = 0.0
                continue
            binned = np.searchsorted(edges, col_f)
            mis[j] = contingency_mi_nats(binned, y[finite])
        except Exception as e:
            # 0.0 is MRMR's never-select score, so substituting it would silently delete this column from the ranking.
            logger.warning(
                "contingency MI failed for column %d (dtype=%s, %d of %d values finite): %s: %s", j, col.dtype, int(finite.sum()), col.shape[0], type(e).__name__, e
            )
            raise
    return mis


def _orth_mi_gpu_enabled(*, n: int | None = None, p: int | None = None) -> bool:
    """STRICT-GPU full-coverage mode: route the orth-FE batch MI through the resident-GPU plugin-MI so the whole FE path runs on the device (MLFRAME_FE_GPU_STRICT /
    MLFRAME_CMI_GPU). Default OFF -> njit dispatcher. STRICT is a diagnostic FULL-GPU mode (every gateable kernel on the device for nsys GPU-load profiling), not a
    wall-optimised default - the per-call H2D of host-built candidates is paid here; the wall win needs born-on-device candidates.

    ``n``/``p`` (optional): the calling batch's own (rows, cols) shape, forwarded to ``fe_gpu_strict_enabled``
    so the STRICT/AUTO decision is size-aware for THIS call. Omit to preserve the shape-blind default."""
    import os as _os
    if _os.environ.get("MLFRAME_CMI_GPU", "") == "1":
        return True
    try:
        from .._fe_gpu_strict import fe_gpu_strict_enabled
        return bool(fe_gpu_strict_enabled(n=n, p=p))
    except Exception as e:
        logger.warning("_orth_mi_gpu_enabled: fe_gpu_strict_enabled() check failed, staying on the njit dispatcher: %s", e)
        return False


def _fe_edge_binning_enabled() -> bool:
    """Whether the CPU orth-MI uses PERCENTILE-EDGE binning (``MLFRAME_FE_EDGE_BINNING``, default OFF -> the legacy RANK binning). Edge matches the GPU twin on tied
    columns too (full CPU==GPU), but on tie-bearing fixtures it perturbs a razor-edge redundancy decision (the over-drop pin), so it is gated until the
    redundancy/admission gate is hardened to absorb a sub-noise MI perturbation. See gate-hardening."""
    import os as _os
    return _os.environ.get("MLFRAME_FE_EDGE_BINNING", "").strip().lower() in ("1", "true", "on", "yes")


def _retry_mi_column_blocks(X_dense, y_i64, nbins, dense_cols, mis, _n, _dt, e, rank_binning: bool = False) -> None:
    """Retry a failed batch MI slice in column blocks sized to the RAM budget: streamed, then GPU per block, then CPU dispatch, and sklearn only for a block that still fails.
    ``rank_binning``: the caller asked for rank binning, so the edge-binned streamed and GPU block paths are skipped."""
    from ..hermite_fe import plugin_mi_classif_batch_dispatch

    logger.warning(
        "_mi_classif_batch_numba: batch dispatch failed for a %d-col slice (%s: %s); retrying in column blocks.",
        dense_cols.size, type(e).__name__, e,
    )
    _blk = _mi_chunk_cols_for(_n)
    _streamed = None if rank_binning else _streamed_block_mi(X_dense, y_i64, nbins, _dt)
    if _streamed is not None:
        mis[dense_cols] = _streamed
        _blk = 0  # every block already scored by the streamed path
    _gpu_mi = None if (_streamed is not None or rank_binning) else _block_mi_gpu_fn()
    for _a in range(0, dense_cols.size, _blk) if _blk > 0 else ():
        _sel = dense_cols[_a : _a + _blk]
        _Xb = X_dense[:, _a : _a + _blk]
        if _gpu_mi is not None:
            try:
                mis[_sel] = _gpu_mi(_Xb, y_i64, nbins)
                continue
            except Exception as _gpu_exc:
                log_throttle(logger, "orth_mi.gpu_block_failed", logging.WARNING, "GPU block MI failed for a column block (%s: %s); using the CPU dispatch for it.", type(_gpu_exc).__name__, _gpu_exc)
        try:
            mis[_sel] = plugin_mi_classif_batch_dispatch(_Xb, y_i64, nbins, rank_binning=rank_binning)
        except Exception as _exc:
            log_throttle(logger, "orth_mi.streamed_block_failed", logging.WARNING, "streamed MI block failed, using sklearn for it: %s", _exc)
            mis[_sel] = _mi_classif_batch_sklearn(_Xb, y_i64, nbins=nbins)


def _mi_classif_batch_numba(X: np.ndarray, y: np.ndarray, *, nbins: int = 10, rank_binning: bool = False) -> np.ndarray:
    """Numba prange batch MI(X_j; y) for classification.

    Defers to ``plugin_mi_classif_batch_dispatch`` from ``hermite_fe``, which routes (n, k) to the njit prange kernel (CPU, argsort equi-frequency RANK binning) or
    cupy batch kernel (GPU) via the kernel tuning cache. Bench at p=200 n=2000: ~6ms vs ~317ms for the per-column sklearn loop (~53x speedup).

    BINNING CHOICE: the CPU default stays RANK binning. The GPU STRICT-residency twin ``_plugin_mi_classif_batch_cuda_resident`` uses PERCENTILE-EDGE binning, and
    its bit-faithful CPU twin ``_fe_edge_mi.plugin_mi_classif_batch_edge_njit`` is proven equal to it to ~1e-9 on continuous AND tied columns
    (``test_fe_edge_mi_parity``). Edge and rank agree bit-for-bit on tie-free data; they diverge where a run of equal values crosses a bin boundary (rank puts
    it in the bin where it starts, edge in the bin above the edge it equals). It is TEMPTING to switch this default to edge so the CPU and GPU FE paths bin identically - but doing so regresses the
    canonical OVER-DROP pin (``test_private_raw_a_kept_alongside_engineered_multi_seed``, seeds 1-4): on that fixture the ~1e-12 rank-vs-edge MI perturbation, even
    on continuous data, is enough to push a SPURIOUS cross-signal form ``mul(qubed(a),cbrt(c))`` over the redundancy admission gate, which then drops the genuine
    private-signal raw ``a`` (verified by causality A/B). The GPU-edge path has the same latent fragility. True CPU==GPU identity therefore needs the
    redundancy/admission gate HARDENED with a tolerance band (so a sub-noise MI perturbation cannot flip the decision), tracked separately; until then the CPU
    default keeps rank to avoid the quality regression, and the edge twin is reserved for the FE batcher path where both backends bin edge-identically. See
    ``_fe_mi_contract``.

    Handles partial-NaN columns by masking to the finite subset per column, matching ``_mi_classif_batch_sklearn`` semantics. An all-NaN column or a column where
    every value collapses to a single bin returns 0.0.

    ``rank_binning``: when the caller explicitly requested RANK binning (the STRICT/rank-resident GPU path in ``_mi_classif_batch`` was requested but not taken -
    e.g. its own ``fe_gpu_strict_enabled(n, p)`` shape floor blocked it), this function must NOT silently substitute the ``_orth_mi_gpu_enabled`` EDGE-binned GPU
    path below: that gate returns True unconditionally whenever ``MLFRAME_CMI_GPU=1`` (a diagnostic full-GPU-coverage env flag, NOT shape-gated), so a caller
    requesting rank binning at a shape below the STRICT floor (e.g. n=50000, p=1 - common for the pairwise-modular combiner's per-column MI) silently got
    edge-binned MI instead, diverging from the CPU/GPU rank-resident paths by as much as ~6%% on tie-heavy integer columns (found via
    test_sf2_combiner_baseline_and_residue_mi_byte_identical). When ``rank_binning=True`` this skips the edge-binned GPU branch and routes straight to the
    RANK-binned CPU dispatcher (``plugin_mi_classif_batch_dispatch`` -> ``_quantile_bin_njit``, itself fixed the same day to use a stable sort so its tie order
    matches ``cp.argsort``'s - see that function's docstring), so ``rank_binning=True`` is now an HONORED contract end-to-end instead of being silently dropped once
    past the outer STRICT gate.
    """
    with parallel_kernel_entry():
        from .._fe_usability_signal import _crit_np_dtype
        _dt = _crit_np_dtype()  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default); hoisted so _dt is bound on every branch
        from ..hermite_fe import plugin_mi_classif_batch_dispatch

        _n, p = X.shape
        y_i64 = np.ascontiguousarray(y, dtype=np.int64)
        # Intentional float64: MI output vector accumulated per column and returned f64 (output contract for the ranking).
        mis = np.zeros(p, dtype=np.float64)
        # Partition columns into "all-finite" (bulk path) and "partial-NaN" (per-column fallback). In the hybrid_orth_mi_fe production path the source frames are
        # nan-filled upstream so partial_idx is empty and everything goes through the single batch dispatch call.
        finite_per_col = _finite_columns(X)
        dense_cols = np.where(finite_per_col)[0]
        partial_cols = np.where(~finite_per_col)[0]

        if dense_cols.size:
            # When EVERY column is finite (the production nan-filled path), the ``X[:, dense_cols]`` fancy-index is a full (n, p) gather COPY that reproduces X verbatim -
            # skip it and hand the (already-contiguous) frame straight to the batch kernel. On a 40k x 200 all-finite frame this setup dropped 3109ms -> 212ms (~14.6x) across
            # 23 calls; the gather copy was the entire self-time. Partial-NaN columns still take the real gather below.
            _path = _mi_path_for(_n, int(dense_cols.size), _dt, rank_binning)
            # the streamed and column-block paths take the matrix one column block at a time, in any layout: a column-major matrix is not first copied whole into
            # row-major order (1.2 GB at 100000 rows x 3000 columns of float32); the batch paths below still get a row-major copy
            if dense_cols.size == p:
                X_dense = X if _path in ("streamed", "cpu_blocks") else np.ascontiguousarray(X)
            else:
                X_dense = np.ascontiguousarray(X[:, dense_cols])
            _routed = False
            if _path == "streamed":
                _streamed = _streamed_block_mi(X_dense, y_i64, nbins, _dt)
                if _streamed is not None:
                    mis[dense_cols] = _streamed
                    _routed = True
            elif _path == "cpu_blocks":
                _routed = _cpu_column_blocks_mi(X_dense, y_i64, nbins, mis, dense_cols)
            if not _routed:
                X_dense = np.ascontiguousarray(X_dense)
                try:
                    if (not rank_binning) and _orth_mi_gpu_enabled(n=int(_n), p=int(dense_cols.size)):
                        # Full-residency GPU path -> the FE batcher: VRAM-budget column-chunked, CP-SAT-packed across heterogeneous GPUs (multi_gpu_fe_batch_mi collapses to one device on
                        # a 1-GPU host). Same resident edge-binned plug-in MI as the prior direct _plugin_mi_classif_batch_cuda_resident call, so selection is unchanged vs the
                        # pre-batcher STRICT path; it only adds VRAM-chunking
                        # + multi-GPU. The CPU default branch below stays RANK binning (see the docstring).
                        from .._fe_gpu_batch import multi_gpu_fe_batch_mi
                        from .._fe_gpu_batch._devices import fe_gpu_f32_enabled
                        # X_dense is the FINITE-filtered dense subset (finite_per_col) -> scrub=False skips cupy's full-array nan scan (~12% of the GPU MI wall) that would otherwise be a
                        # pure no-op cost here. f32 opt-in (MLFRAME_FE_VRAM_F32): ~2.2x faster, selection-equivalent (Spearman rank 1.0).
                        # Intentional float64: GPU f64 MI path: cupy/numpy buffers feeding the f64 MI kernels, dtype contract kept (kernel refactor deferred).
                        _gpu_dt = np.float32 if (fe_gpu_f32_enabled() or X_dense.dtype == np.float32) else np.float64  # a float32 matrix is scored as such: no host up-cast to double and half the upload
                        mis[dense_cols] = multi_gpu_fe_batch_mi(X_dense, y_i64, nbins, scrub=False, dtype=_gpu_dt)
                    elif _fe_edge_binning_enabled():
                        from .._fe_edge_mi import plugin_mi_classif_batch_edge_njit
                        mis[dense_cols] = plugin_mi_classif_batch_edge_njit(X_dense, y_i64, nbins)
                    else:
                        mis_dense = plugin_mi_classif_batch_dispatch(X_dense, y_i64, nbins, rank_binning=rank_binning)
                        mis[dense_cols] = mis_dense
                except Exception as e:
                    logger.warning("batched MI path failed (%s: %s); retrying in column blocks", type(e).__name__, e)
                    # If the batch path fails for any reason (cupy import error, kernel tuning miss, etc.), fall back to sklearn for the affected slice rather than poisoning the
                    # whole call.
                    #
                    # BUG FOUND AND FIXED (incidental to a profiling cycle): this except was previously silent -- no logging at all (the WARN now comes from _retry_mi_column_blocks
                    # below) -- so when the numba/GPU dispatch call fails, the ~53x-slower sklearn loop kicks in for that slice with zero diagnostic trail. Confirmed live via a
                    # 2M-row cProfile (combo `c0056_f76bf491`) that caught `_mi_classif_batch_sklearn` costing 149.3s cumtime across 23 calls (~12% of a 1271s run) with no indication
                    # of WHY the fast path was skipped that often. WARN (visible, not silent) with the exception type/message so a future profiling cycle can tell "GPU
                    # contention/OOM" from "a genuine kernel-dispatch regression" instead of re-discovering this fallback blind every time. OOM on the full slice (the (n, cols)
                    # float64 batch and its intermediates exceed the memory limit) is not a kernel fault: the MI of each column is independent, so the same numba dispatch runs on
                    # column blocks sized to the RAM budget, with identical values. Only a single column that still fails goes to the sklearn reference.
                    _retry_mi_column_blocks(X_dense, y_i64, nbins, dense_cols, mis, _n, _dt, e, rank_binning=rank_binning)

        if partial_cols.size:
            _mi_partial_nan_columns(X, y_i64, nbins, partial_cols, mis, rank_binning=rank_binning)
        return mis


def _mi_partial_nan_columns(X: np.ndarray, y_i64: np.ndarray, nbins: int, partial_cols: np.ndarray, mis: np.ndarray, rank_binning: bool = False) -> None:
    """Score the partial-NaN columns one at a time (mask to the finite rows, then the batch dispatch, rank-binned when ``rank_binning``); writes into ``mis``."""
    from ..hermite_fe import plugin_mi_classif_batch_dispatch

    # Partial-NaN columns get the per-column path (mask + sklearn). The production hybrid path nan-fills before calling MI so this branch is essentially dead code in
    # practice; keep it for API parity.
    for j in partial_cols:
        col = X[:, j]
        finite = np.isfinite(col)
        if not finite.any():
            mis[j] = 0.0
            continue
        col_f = np.ascontiguousarray(col[finite].reshape(-1, 1))
        y_f = np.ascontiguousarray(y_i64[finite])
        try:
            mis[j] = float(
                plugin_mi_classif_batch_dispatch(col_f, y_f, nbins, rank_binning=rank_binning)[0],
            )
        except Exception as e:
            # Same reasoning as the sklearn loop: scoring the column 0.0 would silently delete it from the ranking.
            logger.warning(
                "plugin_mi_classif_batch_dispatch failed for column %d (dtype=%s, %d of %d values finite): %s: %s",
                j, col.dtype, int(finite.sum()), col.shape[0], type(e).__name__, e,
            )
            raise


# Module-import-time decision: which backend does ``_mi_classif_batch`` use?
# - ``MLFRAME_NUMBA_MI=0``  -> force sklearn loop reference
# - ``MLFRAME_NUMBA_MI=1``  -> force numba batch (raises at first call if numba missing)
# - unset / any other value -> auto: numba batch when ``hermite_fe.plugin_mi_classif_batch_dispatch``
#   imports cleanly (the standard case in this repo), sklearn otherwise.
# Cached because hybrid_orth_mi_fe calls _mi_classif_batch twice per fit and the dispatcher decision is constant per process.
def _select_mi_backend() -> str:
    """Resolve the ``_mi_classif_batch`` backend: ``MLFRAME_NUMBA_MI`` env override, else auto-detect via a trial import of the numba dispatcher, falling back to sklearn."""
    import os as _os
    flag = _os.environ.get("MLFRAME_NUMBA_MI", "").strip().lower()
    if flag in ("0", "false", "off", "no"):
        return "sklearn"
    if flag in ("1", "true", "on", "yes"):
        return "numba"
    # auto: try-import the numba dispatcher; on failure (e.g. numba absent in a stripped-down install) fall back to sklearn rather than crashing at first call.
    try:
        from ..hermite_fe import plugin_mi_classif_batch_dispatch  # noqa: F401
        return "numba"
    except ImportError as e:
        # Genuinely no numba dispatcher available (e.g. a stripped-down install without numba) -- the sklearn reference loop is the correct, only-viable fallback here.
        logger.debug("_select_mi_backend: numba dispatcher import failed, falling back to the sklearn backend: %s", e)
        return "sklearn"
    except Exception as e:
        # BUG FOUND AND FIXED (incidental to a profiling cycle): the prior bare ``except Exception`` here caught EVERY exception the trial import could raise, including a
        # transient device/driver fault surfaced while importing ``hermite_fe`` (which probes CUDA availability at import time) -- unrelated to whether the CPU njit
        # dispatcher itself works. Because this function's result is cached ONCE per process into the module-level ``_MI_BACKEND`` (see the comment above this function),
        # a single transient hiccup silently downgraded the ENTIRE process to the sklearn reference loop for its whole lifetime -- confirmed live via a 2M-row cProfile
        # (combo `c0094_5637be0a`) that caught `_mi_classif_batch_sklearn` costing 161.8s cumtime / 19 calls (~8.5s/call) on a heavily GPU-contended run, while a clean
        # process import resolves `_MI_BACKEND` to `"numba"` correctly. A non-ImportError failure here says nothing about the CPU njit path; WARN (visible, not
        # debug-buried) and default to `"numba"` rather than permanently paying a ~100x-slower fallback for an unrelated, transient fault. Set MLFRAME_NUMBA_MI=0 to force
        # sklearn explicitly if that is genuinely desired.
        logger.warning(
            "_select_mi_backend: numba dispatcher trial import raised a non-ImportError (%s: %s) -- likely "
            "a transient device/driver fault unrelated to the CPU njit dispatcher; defaulting to 'numba' "
            "rather than permanently downgrading this process to the sklearn reference loop. Set "
            "MLFRAME_NUMBA_MI=0 to force sklearn explicitly.",
            type(e).__name__, e,
        )
        return "numba"


_MI_BACKEND = _select_mi_backend()


@functools.cache
def _device_error_classes() -> tuple:
    """Exception classes of a genuine cupy/device fault (plus LinAlgError); registration of the optional cupy ones is best-effort.

    Memoised: the answer is fixed for the life of the process (cupy either imports or it does not), and an absent cupy made every MI call
    pay a failing import (about 7 ms on this host) before it reached the CPU kernel.
    """
    _dev_errs: list = [np.linalg.LinAlgError]
    try:
        import cupy as _cp_e

        _dev_errs.append(_cp_e.cuda.runtime.CUDARuntimeError)
        _dev_errs.append(_cp_e.cuda.memory.OutOfMemoryError)
        from cupy_backends.cuda.libs import cusolver as _cusolver_e
        _dev_errs.append(getattr(_cusolver_e, "CUSOLVERError", None))
        from cupy_backends.cuda.libs import cublas as _cublas_e
        _dev_errs.append(getattr(_cublas_e, "CUBLASError", None))
    except Exception as _e_dev_errs:  # nosec B110 - optional dependency import guard
        logger.debug("Could not register cupy device-error classes (%s); GPU-specific errors won't be distinguished from generic failures", _e_dev_errs)
    return tuple(e for e in _dev_errs if isinstance(e, type) and issubclass(e, BaseException))

def _resident_labels(y: Any, cp: Any) -> tuple:
    """Device label vector plus ``(y_min, n_classes)`` for the resident plug-in MI: a device ``y`` is used in place (min/max read in ONE bounded D2H); a host fit-constant ``y`` rides the content-keyed resident cache and its min/max come from the host."""
    if isinstance(y, cp.ndarray):
        # DEVICE-BORN y (Phase-1 residency): a resident caller (the conditional gate's rank-prune, threading a DEVICE-sliced label vector) hands an already-resident cupy
        # y -> use it in place, so the per-split y subset never crosses H2D at the y_mi_classif site (the 14+10 distinct hi/lo subsamples the gate loop uploaded). y_min /
        # n_classes read on-device (bounded scalar D2H).
        yd = y.astype(cp.int64, copy=False).ravel()
        if yd.size:
            _ymin, _ymax = (int(_v) for _v in cp.asnumpy(cp.stack([yd.min(), yd.max()])))  # one D2H
            _ncls = _ymax - _ymin + 1
        else:
            _ymin = 0
            _ncls = 1
    else:
        _yi = np.ascontiguousarray(np.asarray(y)).astype(np.int64).ravel()
        from .._fe_resident_operands import resident_operand
        yd = resident_operand(_yi, "y_mi_classif", dtype=np.int64)
        # y is a fit-constant: derive y_min / n_classes on the HOST (cheap O(n) pass) and pass them down so the resident plug-in skips the per-call GPU cp.min + cp.max +
        # stack reduction (nsys's #1 cuLaunchKernel source on this STRICT MI path, hit by every gate-grid / pairwise / perm-null / chunked caller). Same data -> identical
        # min/max -> bit-identical bincount layout and MI.
        _ymin = int(_yi.min()) if _yi.size else 0
        _ncls = (int(_yi.max()) - _ymin + 1) if _yi.size else 1
    return yd, _ymin, _ncls

def _strict_resident_mi(X: Any, y: Any, nbins: int, rank_binning: bool, return_device: bool = False) -> Any:
    """GPU-STRICT resident plug-in MI of a candidate batch; None when STRICT is off, cupy / the strict module is absent, or a genuine device fault occurred (caller runs the CPU path). ``return_device``:
    the ``(K,)`` MI vector stays on the device (double) for a caller that scores several blocks and reads them together."""
    # bench-attempt-rejected (2026-06-23, GTX 1050 Ti, F2 100k MRMR wall /loop "drive CPU share -> 0"):
    # tried routing this CPU njit batch-MI (the #1 mlframe CPU-compute kernel: cProfile tottime 3.05s of a 34.8s warm F2 100k fit, 157 calls via
    # plugin_mi_classif_batch_dispatch, callers = _conditional_gate_fe best_existing_op_mi / _gate_grid_mi ~2.1s + _pairwise_modular_fe._mi 0.35s + _unified_fe_gate,
    # each building a FRESH host candidate matrix one-shot) to its GPU twin _plugin_mi_classif_batch_cuda. ISOLATED A/B (fresh-host-array, WITH H2D) at n=100k showed
    # GPU ~2-3x FASTER (k=14 45.8->20.1ms, k=5 28.5->8.1ms, k=30 106->39ms) - but END-TO-END is a LOSS: MLFRAME_MI_BACKEND=cuda (forces every batch dispatch to GPU)
    # measured 34.8s -> 36.0s wall. The per-call H2D of each freshly-built host matrix + GPU contention with the already-resident pair kernels eats the isolated
    # speedup (the classic "isolated-kernel microbench lies" trap; see plugin_mi_classif_batch_dispatch ground-truth note). Selection WAS byte-identical under the
    # force (F2 100k recipe hash 962a4c7b / produced e92339f7 both match njit - the percentile-edge GPU binning is selection-equivalent here despite ~1e-4 ULP MI
    # drift), so the ONLY blocker is the wall regression. A real win needs the candidate matrices GPU-RESIDENT (eliminating the per-call H2D the microbench omits) -
    # the matrix-native FE replatform, tracked separately; a dispatch flag alone cannot win. residency-blocker quantified (MRMR FE wall /loop iter14 - "complete
    # end-to-end GPU residency for the dominant CPU MI"): the FE-PAIR path is ALREADY fully resident (verified: 47/47 _dispatch_batch_mi_with_noise_gate calls hit
    # take_resident_codes -> batch_mi_with_noise_gate_cuda_- resident with device codes in place, 0 H2D), so the pair-MI is NOT the remaining CPU cost. The #1 CPU
    # kernel _plugin_mi_classif_batch_njit (2.94s tottime / 34.7s wall, 157 calls) is UNROUTABLE to a resident
    # GPU MI for TWO independent structural reasons, measured this iter:
    #   (1) NO DEVICE CODES TO HAND OFF. Every one of the 157 candidate matrices is built on the HOST with
    #       numpy (best_existing_op_mi: u*v / u-v / u/(|v|+eps) / u+v / stack.max|min|sum via np.column_stack;
    #       _gate_grid_mi / cheap_conditional_gate_scan likewise). The candidates were NEVER on the GPU, so
    #       there is no resident handoff to extend - "residency" presupposes device data this path doesn't
    #       have. Making it resident = porting the host numpy candidate GENERATION to cupy, a far larger change
    #       than the pair path's (which already binned on-device).
    #   (2) CALL SHAPE IS BELOW THE GPU CROSSOVER even at ZERO transfer cost. Measured k-distribution of the
    #       157 calls (warm F2 100k seed-7): k=1 x96 (0.33s, the partial-NaN per-column fallback), k<=18 x53
    #       (1.15s, 21.7ms/call), k<=40 x4 (0.29s), k>40 x4 (1.17s: k=306 x1, k=527 x2, k=80 x1). The resident
    #       GPU MI crossover on this HW is k>=100 @ n=100k (see _gpu_resident_fe BENCH). So 153/157 calls
    #       (1.77s of the 2.94s) are sub-crossover - a per-call GPU launch+sync would LOSE on them regardless
    #       of H2D. Only the 4 large-k calls (1.17s, 40%) are GPU-favorable, and those are exactly the
    #       host-built orth-univariate candidates of (1) AND the shapes the flag-route A/B above already
    #       benched to a 34.8->36.0s end-to-end LOSS (per-call H2D + same-GPU contention with the resident pair
    #       kernels). NET: there is no resident-MI win available here; the only lever would be a from-scratch
    #       cupy candidate-generation replatform of the orth-univariate FE families (the matrix-native FE work,
    #       tracked separately), and even then only the ~4 large-k calls could win. The 2.94s is irreducible
    #       CPU on this path absent that replatform. cProfile remainder (34.7s wall): _plugin_mi 2.94s,
    #       gpu_materialise_discretize_codes_host 1.12s (GPU launch/sync, already resident), _pair_combo_mi
    #       1.03s, permutation-null/CMI njit ~1.9s (orchestration), the rest one-time JIT + cuda driver.
    # FULL GPU-RESIDENCY (STRICT). Priority #1 is that the FE path runs entirely on the GPU with no CPU MI compute. Under MLFRAME_FE_GPU_STRICT the batch MI routes to
    # the resident GPU plug-in kernel (host candidate matrix -> device once -> resident percentile-edge binning + plug-in MI), so EVERY _mi_classif_batch caller
    # (gate-grid, pairwise-modular, perm-null, unified-gate, chunked) becomes GPU. Selection-equivalent to the CPU njit (percentile-edge vs rank binning; recipe-hash
    # byte-identical in the bench-note force-test). Falls back to the CPU njit on any GPU failure / when STRICT is off (the default path stays byte-for-byte the numba
    # batch). Launches rise (priority #2) but residency is the goal.
    # Narrow device-fault set (FIX1): the prior broad ``except Exception: pass`` here SWALLOWED the ValueError that ``_assert_codes_in_range`` raises on a -1 /
    # out-of-range code, silently degrading a genuine OOB (illegal-address) bug to the CPU njit and DEFEATING the guard added in 6c127567. Catch only genuine
    # cupy/device faults below so a true device error still falls back to CPU, while a ValueError/IndexError (real OOB / logic bug) propagates to surface.
    _DEV_ERRS = _device_error_classes()
    _strict_on = False
    try:
        from .._fe_gpu_strict import fe_gpu_strict_enabled

        import cupy as cp

        # A candidate matrix that is ALREADY on the device skips the per-call work floor: that floor guards the H2D + launch cost of a small host
        # matrix, but here the only cost of declining is copying the whole matrix back to run the CPU kernel.
        if fe_gpu_strict_enabled() if isinstance(X, cp.ndarray) else fe_gpu_strict_enabled(n=int(X.shape[0]), p=int(X.shape[1]) if X.ndim > 1 else 1):
            _strict_on = True
            from mlframe.feature_selection.filters.hermite_fe.shared import plugin_mi_classif_batch_cuda_resident as _plugin_mi_classif_batch_cuda_resident

            # RESIDENT-INPUT fast path: a device-born caller may hand an ALREADY-RESIDENT cupy candidate matrix (built on device from the resident raw operands) - use it
            # as-is so it never re-crosses H2D at this :311 site. (It also fixes a latent crash: np.asarray on a cupy array raises, so the host path below must NOT run for a
            # device input.) Host ndarray inputs take the exact prior upload path.
            _keep_f32 = _strict_mi_keeps_float32(X)
            if _keep_f32:
                # A float32 candidate matrix stays float32 on the device: the radix select, the transpose and the copy no longer widen it to double (about half of a 500-candidate gate pass).
                # The order statistics are float32 ones (selection-equivalent, not bit-identical, to the double path; ``MLFRAME_STRICT_MI_F32=0`` restores it).
                from .._fe_frame_device_store import upload_block

                Xd = X if isinstance(X, cp.ndarray) else (upload_block(cp, X, 0, int(X.shape[1])) if X.ndim == 2 else cp.asarray(np.ascontiguousarray(X)))  # the frame store's columns when X is a registered frame matrix
            elif isinstance(X, cp.ndarray):
                # Intentional float64: GPU f64 MI path: cupy/numpy buffers feeding the f64 MI kernels, dtype contract kept (kernel refactor deferred).
                Xd = X.astype(cp.float64, copy=False)
            else:
                # Intentional float64: GPU f64 MI path: cupy/numpy buffers feeding the f64 MI kernels, dtype contract kept (kernel refactor deferred).
                from .._device_upload_f64 import upload_as_float64

                Xd = upload_as_float64(cp, X)  # Intentional float64: the strict-resident MI kernels take float64 operands
            if Xd.ndim == 1:
                Xd = Xd[:, None]
            # X is the per-candidate batch (transient, device-bound only for this call) -> NOT cached. y is a FIT-CONSTANT re-uploaded on every gate-grid / pairwise /
            # perm-null / chunked call (H2D instrumentation: 54x / 86 MB on a 250k F2 strict fit). Read it from the resident operand cache keyed on the y array identity +
            # content fingerprint so it is uploaded ONCE per fit (selection-equivalent: same int64 labels, just not re-uploaded).
            yd, _ymin, _ncls = _resident_labels(y, cp)
            if rank_binning and _keep_f32:
                Xd = Xd.astype(cp.float64)  # Intentional float64: the rank-binned gate MI route reads double
                _keep_f32 = False
            # GATE MI rank route: when the caller is the conditional gate (rank_binning=True) AND the resident opt-in is on, bin by argsort equi-frequency RANK so the STRICT
            # gate MI byte-matches the CPU njit rank MI on the gate's heavily-tied columns (edge would lump tied zeros into one bin -> lower MI). Returns None on any GPU
            # failure -> the exact CPU njit rank path below. The FE-candidate path leaves rank_binning=False so the radix-edge resident MI is untouched.
            if rank_binning:
                try:
                    from .._gpu_strict_fe import fe_gpu_strict_resident_enabled
                    _resident_on = fe_gpu_strict_resident_enabled()
                except Exception as e:
                    log_throttle(logger, "gpu_strict.resident_probe", logging.WARNING, "the resident-GPU eligibility probe failed (%s), using the non-resident path", e)
                    _resident_on = False
                if _resident_on:
                    from .._gpu_resident_rank_bin import plugin_mi_classif_batch_rank_cuda_resident

                    _rank_mi = plugin_mi_classif_batch_rank_cuda_resident(Xd, yd, int(nbins), y_min=_ymin, n_classes=_ncls)
                    if _rank_mi is not None:
                        # Intentional float64: GPU f64 MI path: cupy/numpy buffers feeding the f64 MI kernels, dtype contract kept (kernel refactor deferred).
                        return cp.asarray(_rank_mi, dtype=cp.float64) if return_device else np.asarray(_rank_mi, dtype=np.float64)
            # Intentional float64: GPU f64 MI path: cupy/numpy buffers feeding the f64 MI kernels, dtype contract kept (kernel refactor deferred).
            if return_device:
                return cp.asarray(_plugin_mi_classif_batch_cuda_resident(Xd, yd, int(nbins), y_min=_ymin, n_classes=_ncls, keep_dtype=_keep_f32, return_device=True), dtype=cp.float64)  # Intentional float64: MI statistic vector
            return np.asarray(_plugin_mi_classif_batch_cuda_resident(Xd, yd, int(nbins), y_min=_ymin, n_classes=_ncls, keep_dtype=_keep_f32), dtype=np.float64)
    except (ImportError, *_DEV_ERRS) as _strict_exc:  # _DEV_ERRS is runtime-filtered to actual BaseException subclasses just above
        if _strict_on:
            log_throttle(
                logger, "orth_mi.strict_resident_failed", logging.WARNING,
                "STRICT resident MI failed (%s: %s); the CPU njit batch scores this call", type(_strict_exc).__name__, _strict_exc,
            )  # cupy/strict-module absent OR a genuine device fault -> exact CPU njit below.
        # NOTE (FIX1): ValueError / IndexError are intentionally NOT caught here - a -1 / out-of-range
        # code raised by _assert_codes_in_range (illegal-address guard) must surface, not degrade to CPU.
    return None


def _strict_mi_keeps_float32(X: Any) -> bool:
    """Whether the strict-resident MI of the candidate matrix ``X`` keeps float32 operands: the matrix is float32 (host or device), the criterion dtype is relaxed (the default) and ``MLFRAME_STRICT_MI_F32`` is not 0."""
    import os

    if os.environ.get("MLFRAME_STRICT_MI_F32", "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    if getattr(X, "dtype", None) != np.float32 and "float32" not in str(getattr(X, "dtype", "")):
        return False
    try:
        from .._fe_gpu_batch._devices import crit_dtype_relaxed

        return bool(crit_dtype_relaxed())
    except Exception as exc:
        logger.warning("_strict_mi_keeps_float32: crit_dtype_relaxed unavailable (%s); double operand", exc)
        return False

#: Device bytes the resident MI holds per element of a candidate block at its peak: the block, its column-major copy and the select / sort scratch (float32 candidates; float64 ones are charged by ``itemsize``).
_STRICT_MI_BYTES_PER_ELEMENT_FACTOR = 6


def _strict_resident_vector(X: Any, y: Any, nbins: int, rank_binning: bool) -> Optional[np.ndarray]:
    """``_strict_resident_mi`` as the optional host vector the block scorer returns (``None``: the caller's CPU path)."""
    result: Optional[np.ndarray] = _strict_resident_mi(X, y, nbins, rank_binning)
    return result


def _strict_mi_in_room_blocks(X: Any, y: Any, nbins: int, rank_binning: bool) -> Optional[np.ndarray]:
    """The resident MI of ``X``, scored in column blocks sized from the room of the pool the thread allocates from when the whole matrix would not fit it (inside a stage slot the room is a few hundred MB): each column's
    MI depends on that column and the labels only, so the blocks give the values of one call. A matrix that fits is scored in one call, as before; ``None`` (the caller's CPU path) when a block fails.
    """
    if X.ndim < 2 or int(X.shape[1]) < 2:
        return _strict_resident_vector(X, y, nbins, rank_binning)
    try:
        import cupy as cp

        from .._fe_gpu_vram import pool_column_block

        k = int(X.shape[1])
        col_block = pool_column_block(
            cp, int(X.shape[0]), bytes_per_column_row=_STRICT_MI_BYTES_PER_ELEMENT_FACTOR * int(X.dtype.itemsize), min_block=16, fallback=k, what="strict resident MI", slack=2.0
        )
    except Exception as exc:  # no cupy or no readable pool: one call, as before
        logger.debug("strict resident MI: block width unknown (%r); one call", exc)
        return _strict_resident_vector(X, y, nbins, rank_binning)
    if col_block >= k:
        return _strict_resident_vector(X, y, nbins, rank_binning)
    parts = []
    for c0 in range(0, k, col_block):
        part = _strict_resident_mi(X[:, c0 : c0 + col_block], y, nbins, rank_binning, return_device=True)
        if part is None:
            return None
        parts.append(part)
    import cupy as cp

    return np.asarray(cp.asnumpy(cp.concatenate(parts)), dtype=np.float64)  # Intentional float64: MI statistic vector, one read for every block


#: A host candidate matrix is looked up in the per-column MI memo only from this many cells: below it the hash of the columns costs more than the upload it can save.
_COLUMN_MEMO_MIN_CELLS = 1_000_000


def _column_memo_keys(X: Any, y: Any, nbins: int, rank_binning: bool) -> "Optional[list]":
    """Memo keys, one per column, of a host 2-D matrix ``X`` against the host labels ``y`` (None when the matrix is not a host array, or is too small to repay the hashing).

    A column's MI depends on its values, the labels, ``nbins`` and the binning kind only, so the raw columns the fit scores again (the marginal-MI ranking of the numeric block, the noise floor of the unified
    gate, the raw baselines) share one entry; the key carries the dtype of the column and of the target."""
    if not isinstance(X, np.ndarray) or X.ndim != 2 or X.shape[0] * X.shape[1] < _COLUMN_MEMO_MIN_CELLS or not isinstance(y, np.ndarray):
        return None
    from .._fe_resident_operands import operand_signature

    y_flat = np.ascontiguousarray(y).ravel()
    y_sig = operand_signature(y_flat.astype(np.int64, copy=False) if y_flat.dtype.kind in "iub" else y_flat)  # integer labels of any width are one key
    return [("raw_col_mi", sig, y_sig, int(nbins), bool(rank_binning)) for sig in _column_signatures(X)]


_SIGNATURE_BLOCK_COLUMNS = 256  # columns per transposed block hashed at once (30 MB at 30000 rows, float32)


def _column_signatures(X: np.ndarray) -> list:
    """``operand_signature(np.ascontiguousarray(X[:, j]))`` of every column: a row-major matrix is transposed a block of columns at a time by the tiled transpose (a strided copy per column was 0.65 s of
    hashing at 30000 x 2000, the transposed block 0.21 s); the rows of the block are those contiguous columns, byte for byte."""
    from .._fe_resident_operands import operand_signature

    if X.dtype in (np.float32, np.float64):  # Intentional float64: dtype dispatch, not a cast
        # float32 / double: the 128-bit column hash read from the matrix in place (the tiled transposed blocks cost 0.9 s of a 100000 x 1000 fit over 33 calls); integers keep the exact byte hash
        from .._column_content_hash import column_hashes_host

        return [(X.dtype.str, (int(X.shape[0]),), h1, h2) for h1, h2 in column_hashes_host(X).tolist()]
    if X.flags.f_contiguous or X.shape[1] < 2:
        return [operand_signature(np.ascontiguousarray(X[:, j])) for j in range(X.shape[1])]
    from .._fast_host_ops import rows_of_columns

    out: list = []
    for c0 in range(0, X.shape[1], _SIGNATURE_BLOCK_COLUMNS):
        block = rows_of_columns([X[:, j] for j in range(c0, min(X.shape[1], c0 + _SIGNATURE_BLOCK_COLUMNS))])
        out.extend(operand_signature(block[r]) for r in range(block.shape[0]))
    return out


def _mi_classif_batch(X: np.ndarray, y: np.ndarray, *, nbins: int = 10, rank_binning: bool = False) -> np.ndarray:
    """Batch MI(X_j; y) for classification target (:func:`_mi_classif_batch_uncached`), the columns an earlier call of this fit already scored taken from the per-column memo.

    A matrix whose columns are all known never reaches the device; when some are known, the rest are scored as one block. The memo lives with the resident-operand caches and is dropped with them.
    """
    keys = _column_memo_keys(X, y, nbins, rank_binning)
    if keys is None:
        return _mi_classif_batch_uncached(X, y, nbins=nbins, rank_binning=rank_binning)
    from .._fe_resident_operands import column_mi_lookup, column_mi_store

    found = column_mi_lookup(keys)
    missing = [j for j, v in enumerate(found) if v is None]
    if missing:
        sub = X if len(missing) == X.shape[1] else np.ascontiguousarray(X[:, missing])
        fresh = np.asarray(_mi_classif_batch_uncached(sub, y, nbins=nbins, rank_binning=rank_binning)).ravel()
        if len(missing) == X.shape[1] and fresh.dtype == np.float64:  # Intentional float64: the memo stores the double-precision MI values
            column_mi_store(keys, fresh.tolist())
            return fresh
        column_mi_store([keys[j] for j in missing], fresh.tolist())
        for j, v in zip(missing, fresh.tolist()):
            found[j] = float(v)
    return np.asarray(found, dtype=np.float64)  # Intentional float64: MI output vector (output contract for the ranking)


def _mi_classif_batch_uncached(X: np.ndarray, y: np.ndarray, *, nbins: int = 10, rank_binning: bool = False) -> np.ndarray:
    """Batch MI(X_j; y) for classification target.

    ``rank_binning`` (GATE MI ONLY, default False): the STRICT-residency MI core bins by percentile EDGES, which does NOT byte-match the CPU njit RANK binning the
    conditional-gate scoring uses on heavily-tied columns (the gate_mask output ``1[c>0]*a`` is ~50% exact zeros). When ``rank_binning=True`` AND the resident
    opt-in ``MLFRAME_FE_GPU_STRICT_RESIDENT`` is on, the resident MI is computed over RANK codes (argsort equi-frequency, ``_gpu_resident_rank_bin``) so the gate
    STRICT MI matches the CPU rank MI. The FE-candidate path leaves this False -> the edge path is untouched. Falls back to the CPU njit rank path on any GPU
    failure; default flag-off is byte-for-byte unchanged regardless of this flag.

    Layer 31: routes to the numba prange batch dispatcher (``_mi_classif_batch_numba``) when available — ~53x speedup at p=200 n=2000 over the per-column sklearn
    loop, bit-equivalent to within machine epsilon (< 2e-15 across 40 seeds). Set ``MLFRAME_NUMBA_MI=0`` to force the sklearn reference if a downstream regression
    demands it.

    Idea #18 (2026-06-10) - bench-rejected, default OFF: an inverse-prior class-balanced MI was added to test whether plain plug-in MI under-RANKS
    rare-class-discriminative features under imbalance. It does NOT: balancing is a near-uniform multiplicative rescale (Kendall tau 0.989 vs plain), so it almost
    never changes the rank-based selection, and where it does (13/120 imbalanced frames) the downstream rare-class AP is a net-negative coin-flip (mean dAP
    -0.0037). Kept opt-in via ``MLFRAME_FE_IMBALANCE_MI=on`` (default ``off`` => this branch is skipped and the path is byte-for-byte the plain MI below). Full
    numbers in ``_imbalance_mi`` module docstring + the regression test ``tests/feature_selection/test_imbalance_mi.py``.
    """
    # A resident caller (row-argmax / conditional-gate scorer) may hand a genuinely 1-D candidate column (numpy or cupy) on the assumption this function reshapes it
    # to a single-column batch - true INSIDE the GPU-STRICT branch below (``if Xd.ndim == 1: Xd = Xd[:, None]``), but GPU-STRICT is off by default, in which case the
    # array fell through unreshaped to ``_mi_classif_batch_numba``'s ``_n, p = X.shape``, which assumes 2-D and raised "not enough values to unpack (expected 2, got
    # 1)" on a 1-D shape. Normalise once, unconditionally, at the single choke point instead of relying on the STRICT-only reshape.
    if X.ndim == 1:
        X = X[:, None]
    # Fast OFF short-circuit (the default): a single env read, no import / no bincount, so the common path is byte-for-byte and ~free vs plain numba.
    import os as _os
    if _os.environ.get("MLFRAME_FE_IMBALANCE_MI", "").strip().lower() in ("on", "1", "true", "yes", "auto"):
        class_w = _maybe_class_weights(y)  # opt-in only
        if class_w is not None:
            cb = _mi_classif_batch_balanced(X, y, class_w, nbins=nbins)
            if cb is not None:
                return np.asarray(cb)
    strict_mi = _strict_mi_in_room_blocks(X, y, nbins, rank_binning)
    if strict_mi is not None:
        return strict_mi
    # A RESIDENT-INPUT caller (device-born matrix or the gate / row-argmax scorer that threads a resident cupy candidate) may reach this CPU fallback on a genuine
    # device fault -> bring the operands back to host so the njit / sklearn path actually runs instead of crashing on ``np.asarray(cupy)``. Host inputs pass through.
    try:
        import cupy as _cp_fb
        if isinstance(X, _cp_fb.ndarray):
            X = _cp_fb.asnumpy(X)
        if isinstance(y, _cp_fb.ndarray):
            y = _cp_fb.asnumpy(y)
    except Exception as e:  # nosec B110 - swallow converted to debug-log, non-fatal by design
        logger.debug("suppressed: %s", e)
        pass
    if _MI_BACKEND == "numba":
        return _mi_classif_batch_numba(X, y, nbins=nbins, rank_binning=rank_binning)
    return _mi_classif_batch_sklearn(X, y, nbins=nbins)


def _mi_path_for(n: int, p: int, dtype: Any, rank_binning: bool) -> str:
    """The chooser's path (``resident`` / ``streamed`` / ``cpu_blocks``) for an ``n x p`` batch, decided from free VRAM and RAM.

    ``rank_binning`` always takes the resident path: the streamed GPU twin bins by percentile edge, so routing a rank-binning caller
    there would change its values."""
    if rank_binning:
        return "resident"
    from ._streamed_gpu_mi import choose_mi_path, _devices, _host_free_bytes
    return choose_mi_path(int(n), int(p), dtype, _devices(), _host_free_bytes())


def _cpu_column_blocks_mi(X_dense, y_i64, nbins, mis, dense_cols) -> bool:
    """Score ``X_dense`` on the CPU in column blocks sized to free host RAM, writing ``mis[dense_cols]``.

    Returns False when a block fails, so the caller runs the resident batch instead."""
    from ..hermite_fe import plugin_mi_classif_batch_dispatch
    try:
        _blk = _mi_chunk_cols_for(X_dense.shape[0])
        for _a in range(0, dense_cols.size, _blk):
            mis[dense_cols[_a : _a + _blk]] = plugin_mi_classif_batch_dispatch(X_dense[:, _a : _a + _blk], y_i64, nbins)
        return True
    except Exception as _exc:
        logger.warning("cpu column-block MI failed, using the resident batch: %s", _exc)
        return False


def _streamed_block_mi(X_dense, y_i64, nbins, dtype):
    """MI of every column of ``X_dense`` through the streamed GPU path (:func:`mi_classif_streamed`, VRAM-sized blocks), or None.

    None when no CUDA device is usable or the streamed path fails; the caller then uses the column-block CPU dispatch."""
    try:
        from ._streamed_gpu_mi import mi_classif_streamed, plan_streamed_mi, _devices, _host_free_bytes
        n, p = X_dense.shape
        plan = plan_streamed_mi(n, _devices(), _host_free_bytes(), dtype)
        if plan["width"] <= 0:
            return None
        w = int(plan["width"])
        blocks = (X_dense[:, a : a + w] for a in range(0, p, w))
        return mi_classif_streamed(blocks, y_i64, nbins=int(nbins), n_rows=n, dtype=dtype, n_cols=p)
    except Exception:
        logger.warning("streamed GPU MI unavailable for this slice; using the CPU column blocks.", exc_info=True)
        return None


@oom_resilient
def _block_mi_gpu_fn():
    """The cupy batch MI for column blocks on the OOM fallback, or None when CUDA is unavailable or globally disabled.

    The CUDA batch MI bins by rank (argsort), as the CPU path does, so the block values match the full-slice values up to
    summation rounding (checked: ~1e-9 on 1M rows). Imported lazily; a missing cupy or a disabled GPU gives None."""
    try:
        from ..hermite_fe.shared import CUDA_AVAILABLE
        from .._gpu_policy import gpu_globally_disabled
        if not CUDA_AVAILABLE or gpu_globally_disabled():
            return None
        from .._hermite_fe_mi import _plugin_mi_classif_batch_cuda
        return _plugin_mi_classif_batch_cuda
    except Exception as _exc:  # fallback: CUDA MI is optional; column blocks run on CPU when it is unavailable
        reraise_oom(_exc)
        logger.debug("GPU MI block unavailable, falling back: %s", _exc)
        return None


def _mi_chunk_cols_for(n_rows: int) -> int:
    """RAM-aware column-block width: bound the per-block double precision materialization (n_rows * cols * 8 B, plus a ~3x factor for V, V^2 and the binning transient)
    to ~10% of free RAM, capped at 1024 cols, floored at 1. A fixed COLUMN count alone is unsafe at large n (1024 cols x n=1M double precision = 8 GiB still OOMs);
    bounding the block BYTES makes the chunked scorer safe in n as well as p. Conservative 2 GiB fallback if psutil missing."""
    try:
        free = host_memory()[0]
    except Exception as e:
        logger.warning("psutil.virtual_memory() probe failed, using the conservative 2GiB default: %s", e)
        free = 2 * 1024**3
    budget = max(1, int(free * 0.10))
    by_ram = budget // (max(1, int(n_rows)) * 8 * 3)
    return int(min(1024, max(1, by_ram)))


def mi_classif_batch_chunked(X: pd.DataFrame | np.ndarray, y: np.ndarray, *, nbins: int = 10, chunk_cols: int | None = None) -> np.ndarray:
    """Column-CHUNKED ``_mi_classif_batch`` for WIDE engineered matrices.

    The FE MI-uplift scorers (univariate / pair-cross / triplet / quadruplet / adaptive-arity / mi-greedy) each materialised the FULL engineered matrix as one
    double precision array to batch-score MI - O(n * n_engineered) peak RAM that OOMs at scale (measured (16000, 20000) double precision = 2.38 GiB), worst for the
    combinatorial triplet/quadruplet cross-basis families. MI is PER-COLUMN, so scoring in column blocks is BIT-IDENTICAL to the all-at-once call at the same
    working dtype (``_crit_np_dtype()``), for any chunk size, while bounding peak extra RAM. ``chunk_cols`` defaults to a RAM-aware width (see
    ``_mi_chunk_cols_for`` - bounds the BLOCK BYTES, so it is safe at large n too, not just wide p); pass an explicit value to override. Accepts a pandas DataFrame
    (sliced via ``iloc``, so only the block is materialised) or a 2-D ndarray. Returns the (p,) per-column MI array."""
    # The block loop below stays SEQUENTIAL by design: ``_mi_classif_batch`` already parallelises across the block's columns via the numba prange batch kernel, so
    # each per-block call saturates all cores. Threading the block loop on top would OVERSUBSCRIBE the prange pool (no speedup, likely slower) - bench-rejected ; the
    # chunking is a MEMORY bound, not a missing parallelism lever.
    is_df = hasattr(X, "iloc")
    n = int(X.shape[0])
    p = int(X.shape[1])
    if chunk_cols is None:
        chunk_cols = _mi_chunk_cols_for(n)
    from .._fe_usability_signal import _crit_np_dtype
    _dt = _crit_np_dtype()  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default) - MI binning is scale-robust; f64 in strict mode
    from .._hermite_fe_mi import column_mi_memo_disabled

    with column_mi_memo_disabled():  # engineered candidates are new columns (5309 columns, 5% hit): the fingerprint pass costs more than the hits save
        return _mi_classif_batch_chunked_body(X, y, nbins, chunk_cols, is_df, p, _dt)


def _mi_classif_batch_chunked_body(X: Any, y: np.ndarray, nbins: int, chunk_cols: int, is_df: bool, p: int, _dt: Any) -> np.ndarray:
    """The block loop of :func:`mi_classif_batch_chunked`."""
    if p <= chunk_cols:
        arr = cast("pd.DataFrame", X).to_numpy(dtype=_dt) if is_df else np.asarray(X, dtype=_dt)
        return _mi_classif_batch(arr, y, nbins=nbins)
    parts = []
    for j0 in range(0, p, chunk_cols):
        if is_df:
            blk = cast("pd.DataFrame", X).iloc[:, j0 : j0 + chunk_cols].to_numpy(dtype=_dt)
        else:
            blk = np.asarray(X[:, j0 : j0 + chunk_cols], dtype=_dt)
        parts.append(_mi_classif_batch(blk, y, nbins=nbins))
        del blk
    return np.concatenate(parts)


def _maybe_class_weights(y: np.ndarray):
    """Auto-detect imbalance and return inverse-prior class weights, or ``None``.

    ``None`` => the caller falls through to the plain-MI path unchanged (balanced data, below the n_rare gate, non-discrete y, or override ``off``).
    Cheap: a single ``bincount`` + two comparisons; adds ~0 to the balanced path.
    """
    try:
        from ._imbalance_mi import compute_class_weights
        return compute_class_weights(y)
    except Exception as e:
        logger.warning("compute_class_weights failed (%s: %s) -- falling through to the plain-MI path unweighted", type(e).__name__, e)
        return None


def _mi_classif_batch_balanced(X: np.ndarray, y: np.ndarray, class_w, *, nbins: int = 10):
    """Class-balanced batch MI; mirrors ``_mi_classif_batch_numba``'s NaN handling.

    Returns ``None`` on any failure so the caller falls back to plain MI rather than poisoning the whole call.
    """
    with parallel_kernel_entry():
        try:
            from ._imbalance_mi import _class_balanced_mi_batch_njit
            from ._imbalance_mi_ktc import class_balanced_mi_auto
        except ImportError as e:
            log_throttle(logger, "orth_mi.balanced_import_failed", logging.WARNING, "_imbalance_mi import failed (%s); plain MI replaces the class-balanced MI", e)
            return None
        _n, p = X.shape
        y_i64 = np.ascontiguousarray(y, dtype=np.int64)
        # Intentional float64: class-weight operand of the MI sums; kept f64 with the f64 accumulator it feeds.
        class_w = np.ascontiguousarray(class_w, dtype=np.float64)
        # Intentional float64: MI output vector accumulated per column and returned f64 (output contract for the ranking).
        mis = np.zeros(p, dtype=np.float64)
        finite_per_col = _finite_columns(X)
        dense_cols = np.where(finite_per_col)[0]
        partial_cols = np.where(~finite_per_col)[0]
        try:
            if dense_cols.size:
                if dense_cols.size == p:
                    X_dense = np.ascontiguousarray(X)
                else:
                    X_dense = np.ascontiguousarray(X[:, dense_cols])
                mis[dense_cols] = class_balanced_mi_auto(X_dense, y_i64, class_w, nbins)
            for j in partial_cols:
                col = X[:, j]
                finite = np.isfinite(col)
                if not finite.any():
                    mis[j] = 0.0
                    continue
                col_f = np.ascontiguousarray(col[finite].reshape(-1, 1))
                y_f = np.ascontiguousarray(y_i64[finite])
                mis[j] = float(_class_balanced_mi_batch_njit(col_f, y_f, class_w, nbins)[0])
        except Exception as e:
            log_throttle(logger, "orth_mi.balanced_failed", logging.WARNING, "Class-balanced batch MI failed (%s: %s) -- caller falls back to plain MI", type(e).__name__, e)
            return None
        return mis
