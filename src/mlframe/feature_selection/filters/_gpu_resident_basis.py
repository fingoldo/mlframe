"""GPU-resident FE: prewarp/orth-basis device build (Tier E carve).

Carved VERBATIM out of ``_gpu_resident_fe.py`` (sibling re-export pattern) to bring the parent under the 1k-LOC ceiling: the GPU port of the per-operand
PRE-WARP apply + the matrix-native orth-FE basis-column evaluation (the ``_*_clenshaw_gpu`` recurrences, ``_gpu_evaluate_basis_*``,
``_gpu_route_bases_batched``, ``_gpu_apply_prewarp`` - all numpy/cupy, no parent dependency).

The analytic pair-MI / grand-fusion / dispatch block that used to live here (``gpu_pairs_fe_mi``, ``grand_fused_pair_mi[_fused]``,
``gpu_resident_pair_recipes``, ``pair_candidate_mi_dispatch``) was carved again into the sibling ``_gpu_resident_pair_mi.py`` (a carve of this carve) - it had
zero references into this file's basis-evaluation block. The gate helpers and the candidate-grid primitives stay in the PARENT and are imported below; the
parent re-exports every public/used name moved here so all ``from .._gpu_resident_fe import X`` paths still resolve byte-for-byte. No kernel-source,
dispatch-threshold, residency, or selection behavior changed.
"""
from __future__ import annotations

import os
import threading
from typing import Any

import numpy as np
from pyutilz.performance.gpu_hw_launch import block_size_for

from mlframe.feature_selection.filters._device_sort_safe import device_median, device_percentile  # thrust aborts the process on a short pool
from mlframe.feature_selection.filters._safe_scale import _REL_TOL, guarded_scale
from mlframe.utils.log_throttle import log_throttle
from mlframe.utils.numeric_floors import ROBUST_SCALE_FLOOR

from ._abs_corr_tiled_gpu import MIN_COLUMNS, abs_corr_tiled
from ._fe_gpu_batch._devices import crit_float_dtype
from ._operand_scope_memo import memoised, operand_scope, register
from ._gpu_resident_basis_kernel_src import (  # noqa: F401 - kernel sources moved to the sibling module; re-exported here for the existing importers
    _BASIS_PREPROCESS_NR_RCP_SRC,
    _BASIS_PREPROCESS_NR_SRC,
    _BASIS_PREPROCESS_SRC,
    _CLENSHAW_FWD_RCP_SRC,
    _CLENSHAW_FWD_SRC,
    _CLENSHAW_SRC,
    _COL_MEANSTD_TILED_SRC,
    _COL_MINMAX_TILED_SRC,
    _HEAVY_TAIL_STATS_TILED_SRC,
    _ROBUST_SCALE_COMBINE_SRC,
)
from .hermite_fe.shared import NONPOLY_BASES, nonpoly_block_gpu

# --- GPU port of the per-operand PRE-WARP apply (phase R1) ---------------------------------------------- Mirrors hermite_fe.apply_operand_prewarp so the
# operand-table mirror can BUILD a prewarp operand column on the device (from the resident raw input + the tiny stored spec) instead of COPYING the host-computed
# column (the 1.68 MB non-plain H2D floor). The preprocess (z-score / min-max / shift, all elementwise + a clip) and the Clenshaw polynomial recurrences below
# replicate NUMPY's chebval/legval/hermeval(He)/lagval to fp round-off (same Clenshaw algorithm + double precision op order). SELECTION-EQUIVALENCE NOTE (P2-2):
# the production HOST path (polyeval_dispatch -> njit) evaluates these three (cheb/leg/herme) by a FORWARD recurrence, which differs from numpy/GPU-Clenshaw by
# ~1e-12 at degree>=3 (laguerre is forward on both, so it is bit-consistent across device+host). So a candidate MI-RANKED on GPU-Clenshaw values and later
# REPLAYED via host-forward differs by ~1e-12 - far below any selection threshold (selection is decided on the consistent GPU values within the resident path;
# test_gpu_basis_column_parity pins the host<->GPU bound). Unifying both onto one recurrence is a FUTURE kernel change, unneeded at the default max_degree. Any
# unsupported basis / failure RAISES so the caller falls back to the host copy (never a correctness regression). fourier_adaptive (escalation only - not in the
# main operand table) is ported too for completeness.

def _cheb_clenshaw_gpu(cp, x, c):
    """Clenshaw-recurrence evaluation of a Chebyshev series with coefficients ``c`` at cupy array ``x``, matching the host ``_chebval_njit``."""
    if len(c) == 1:
        c0 = c[0]; c1 = 0.0
    elif len(c) == 2:
        c0 = c[0]; c1 = c[1]
    else:
        x2 = 2.0 * x
        c0 = c[-2]; c1 = c[-1]
        for i in range(3, len(c) + 1):
            tmp = c0
            c0 = c[-i] - c1
            c1 = tmp + c1 * x2
    return c0 + c1 * x


def _leg_clenshaw_gpu(cp, x, c):
    """Clenshaw-recurrence evaluation of a Legendre series with coefficients ``c`` at cupy array ``x``, matching the host ``_legval_njit``."""
    if len(c) == 1:
        return c[0] + 0.0 * x
    if len(c) == 2:
        c0 = c[0]; c1 = c[1]
    else:
        nd = len(c)
        c0 = c[-2]; c1 = c[-1]
        for i in range(3, len(c) + 1):
            tmp = c0
            nd = nd - 1
            c0 = c[-i] - (c1 * (nd - 1)) / nd
            c1 = tmp + (c1 * x * (2 * nd - 1)) / nd
    return c0 + c1 * x


def _herme_clenshaw_gpu(cp, x, c):
    """Clenshaw-recurrence evaluation of a (probabilists') Hermite series with coefficients ``c`` at cupy array ``x``, matching the host ``_hermeval_njit``."""
    if len(c) == 1:
        return c[0] + 0.0 * x
    if len(c) == 2:
        c0 = c[0]; c1 = c[1]
    else:
        nd = len(c)
        c0 = c[-2]; c1 = c[-1]
        for i in range(3, len(c) + 1):
            tmp = c0
            nd = nd - 1
            c0 = c[-i] - c1 * (nd - 1)
            c1 = tmp + c1 * x
    return c0 + c1 * x


def _lag_clenshaw_gpu(cp, x, c):
    """Forward-recurrence evaluation of a Laguerre series with coefficients ``c`` at cupy array ``x``. Uses the forward form (not Clenshaw) since Laguerre's Clenshaw variant was found wrong here - see the comment below."""
    # FORWARD recurrence ``out = sum_k c[k] L_k`` matching the host _lagval_njit EXACTLY (L_0=1, L_1=1-x, L_k = ((2k-1-x)L_{k-1} - (k-1)L_{k-2})/k). The prior
    # Clenshaw-style recurrence here was WRONG for Laguerre (verified: L_2(0) gave -0.5 vs the correct 1) - it was never exercised because the canonical prewarp uses
    # the chebyshev basis, so no pin caught it; the matrix-native basis parity test (test_gpu_basis_column_parity) surfaced it.
    nc = len(c)
    if nc == 0:
        return cp.zeros_like(x)
    out = cp.full(x.shape, c[0], dtype=x.dtype)
    if nc == 1:
        return out
    p_prev = cp.ones_like(x)  # L_0
    p_curr = 1.0 - x  # L_1
    out = out + c[1] * p_curr
    for k in range(2, nc):
        p_next = ((2 * k - 1 - x) * p_curr - (k - 1) * p_prev) / k
        out = out + c[k] * p_next
        p_prev = p_curr
        p_curr = p_next
    return out


_PREWARP_CLENSHAW_GPU = {
    "chebyshev": _cheb_clenshaw_gpu,
    "legendre": _leg_clenshaw_gpu,
    "hermite": _herme_clenshaw_gpu,
    "laguerre": _lag_clenshaw_gpu,
}


def device_bases() -> frozenset:
    """The bases the device builders cover: the four Clenshaw bases and the non-polynomial cells."""
    return frozenset(_PREWARP_CLENSHAW_GPU) | frozenset(NONPOLY_BASES)


_BASIS_ID = {"chebyshev": 0, "legendre": 1, "hermite": 2, "laguerre": 3}

# FUSED CLENSHAW BASIS RawKernel (launch-reduction): one launch evaluates the one-hot orthonormal basis polynomial B_d(Z) for EVERY (column, degree) of a
# preprocessed (n,m) Z block, output (n, m*nd) in the concatenate layout [deg0: all m cols][deg1: ...]. Replaces the per-degree clen() cupy chains (~nd*degree
# elementwise ops -> the measured #1 launch source _gpu_evaluate_basis_matrix). Each in-kernel recurrence reproduces _{cheb,leg,herme}_clenshaw_gpu (backward
# Clenshaw, one-hot coef) and _lag_clenshaw_gpu (forward) op-for-op in double precision -> bit-identical basis values.


# FORWARD-RECURRENCE variant (a NEW kernel beside ``clenshaw_basis``, which stays as the reference and the rollback): one thread per (row, column) cell walks the three-term recurrence ONCE up to the
# largest degree and stores every requested degree on the way, instead of one backward Clenshaw pass per (cell, degree) (about d/2 times fewer double operations; the legendre/laguerre passes divide
# per step). The values equal the Clenshaw ones up to double rounding, far below the float32 of the stored block. ``degs`` must be strictly ascending.


_CLENSHAW_FWD_KERNELS: dict = {}
_CLENSHAW_FWD_RCP_KERNELS: dict = {}
_DEGREE_RECIPROCALS: dict = {}  # (device id, length) -> the device table 1 / d (index 0 unused) of ``clenshaw_basis_fwd_rcp``
_CLENSHAW_KERNELS: dict = {}
_KERNEL_CACHE_LOCK = threading.RLock()


def _basis_factories():
    """The compile-point module of this file's kernels (imported on first use: it imports the sources from here)."""
    from . import _gpu_resident_basis_factories

    return _gpu_resident_basis_factories


def _get_clenshaw_kernel(real_t: str = "double"):
    """Lazily compile-and-cache the ``clenshaw_basis`` RawKernel for the element type ``real_t`` (``"float"`` or ``"double"``); the recurrence runs in double either way."""
    with _KERNEL_CACHE_LOCK:
        kern = _CLENSHAW_KERNELS.get(real_t)
        if kern is None:
            import cupy as cp
            kern = _basis_factories().kernel_clenshaw(cp, np.float32 if real_t == "float" else np.float64)  # Intentional float64: the device kernel is built in the data's own precision: float64 data keeps double
            _CLENSHAW_KERNELS[real_t] = kern
    return kern


def _get_clenshaw_fwd_kernel(real_t: str = "double"):
    """Lazily compile-and-cache the ``clenshaw_basis_fwd`` RawKernel for ``real_t`` (``"float"`` or ``"double"``)."""
    with _KERNEL_CACHE_LOCK:
        kern = _CLENSHAW_FWD_KERNELS.get(real_t)
        if kern is None:
            import cupy as cp
            kern = _basis_factories().kernel_clenshaw_fwd(cp, np.float32 if real_t == "float" else np.float64)  # Intentional float64: built in the data's own precision
            _CLENSHAW_FWD_KERNELS[real_t] = kern
    return kern


def _get_clenshaw_fwd_rcp_kernel(real_t: str = "double", acc: Any = None):
    """Lazily compile-and-cache the ``clenshaw_basis_fwd_rcp`` RawKernel for ``real_t`` (``"float"`` or ``"double"``) and the arithmetic dtype ``acc`` (default: the factories' ``acc_dtype``)."""
    real = np.float32 if real_t == "float" else np.float64  # Intentional float64: built in the data's own precision
    acc = np.dtype(_basis_factories().acc_dtype(real) if acc is None else acc)
    with _KERNEL_CACHE_LOCK:
        kern = _CLENSHAW_FWD_RCP_KERNELS.get((real_t, acc.str))
        if kern is None:
            import cupy as cp
            kern = _basis_factories().kernel_clenshaw_fwd_rcp(cp, real, acc)
            _CLENSHAW_FWD_RCP_KERNELS[(real_t, acc.str)] = kern
    return kern


def _degree_reciprocals(cp, top: int, acc: Any = np.float64):  # Intentional float64: the strict arithmetic type is the default
    """The device table ``1 / d`` for ``d`` up to at least ``top`` (index 0 unused), in the recurrence's arithmetic dtype ``acc`` (each the double quotient rounded once): one upload per device,
    length and type, at least 64 entries so the usual degrees share one table."""
    length = max(65, int(top) + 1)
    acc = np.dtype(acc)
    key = (int(cp.cuda.Device().id), length, acc.str)
    with _KERNEL_CACHE_LOCK:
        table = _DEGREE_RECIPROCALS.get(key)
        if table is None:
            # Intentional float64: the quotients are formed in double and rounded once to the arithmetic type
            table = cp.asarray(np.concatenate([[0.0], 1.0 / np.arange(1, length, dtype=np.float64)]).astype(acc))
            _DEGREE_RECIPROCALS[key] = table
    return table


_DEGREE_LISTS: dict = {}


def _degree_list(cp, degrees: "list[int]"):
    """The device int32 array of ``degrees``, uploaded once per device and list (the routing sweep asks the same few lists for every block)."""
    key = (int(cp.cuda.Device().id), tuple(int(d) for d in degrees))
    with _KERNEL_CACHE_LOCK:
        got = _DEGREE_LISTS.get(key)
        if got is None:
            if len(_DEGREE_LISTS) >= 64:
                _DEGREE_LISTS.pop(next(iter(_DEGREE_LISTS)))  # evict-ok: a miss re-uploads a handful of ints
            got = cp.asarray(np.asarray(key[1], dtype=np.int32))
            _DEGREE_LISTS[key] = got
    return got


def _clenshaw_fwd_rcp_on() -> bool:
    """Whether the forward block runs the reciprocal kernel (default); ``MLFRAME_CLENSHAW_FWD_RCP=0`` restores ``clenshaw_basis_fwd``, which divides per step."""
    return os.environ.get("MLFRAME_CLENSHAW_FWD_RCP", "1").strip().lower() not in ("0", "false", "off", "no")


def _clenshaw_basis_block_gpu(cp, Zg, basis, degrees):
    """Fused (n, m*nd) one-hot basis block for ``basis`` over (n,m) ``Zg``, columns ordered [degrees[0]: all m][degrees[1]: ...] (== the per-degree clen()+concatenate
    layout). Returns None for an unsupported basis (caller per-degree cupy fallback). Bit-identical to clen() per degree."""
    bid = _BASIS_ID.get(basis)
    if bid is None:
        return None
    Z = cp.ascontiguousarray(Zg.astype(crit_float_dtype(), copy=False))
    n, m = int(Z.shape[0]), int(Z.shape[1])
    nd = len(degrees)
    degs = _degree_list(cp, degrees)
    out = cp.empty((n, m * nd), dtype=crit_float_dtype())
    total = n * m * nd
    dl = [int(d) for d in degrees]
    if nd and dl[0] >= 0 and all(a < b for a, b in zip(dl, dl[1:])):
        real_t = "float" if Z.dtype == cp.float32 else "double"
        cells = n * m
        if _clenshaw_fwd_rcp_on():
            acc = _basis_factories().acc_dtype(Z.dtype)
            fwd = _get_clenshaw_fwd_rcp_kernel(real_t, acc)
            threads = block_size_for(fwd, work_items=cells)
            fwd(((cells + threads - 1) // threads,), (threads,), (Z, degs, np.int64(n), np.int32(m), np.int32(nd), np.int32(bid), out, _degree_reciprocals(cp, dl[-1], acc)))
            return out
        fwd = _get_clenshaw_fwd_kernel(real_t)
        threads = block_size_for(fwd, work_items=cells)
        fwd(((cells + threads - 1) // threads,), (threads,), (Z, degs, np.int64(n), np.int32(m), np.int32(nd), np.int32(bid), out))
        return out
    clenshaw = _get_clenshaw_kernel("float" if Z.dtype == cp.float32 else "double")
    threads = block_size_for(clenshaw, work_items=total)
    clenshaw(((total + threads - 1) // threads,), (threads,), (Z, degs, np.int64(n), np.int32(m), np.int32(nd), np.int32(bid), out))
    return out

# --- GPU port of the orth-FE basis-column evaluation (matrix-native, Piece 2) --------------------------
# Faithful cupy mirror of _orthogonal_univariate_fe._evaluate_basis_column (no-aux, no-replay path):
# the robust heavy-tail axis detection (_hermite_robust._detect_heavy_tail_numpy/_robust_scale/ _robust_lo_hi) + the per-basis preprocess (z-score / min-max /
# shift, robust + plain branches) + the one-hot Clenshaw eval (the _*_clenshaw_gpu above). Lets the orth-FE candidate matrix be built ON the device (operands
# resident) so it feeds _plugin_mi_classif_batch_cuda_resident with NO H2D - removing the np.median (robust axis) + argsort/reduce (plug-in MI) of the CPU tail.
# Constants mirror _hermite_robust (K=3, OUTER_K=10, GAP=3, MAX_FRAC=0.20). cp.median/percentile match np to fp round-off; parity is asserted by
# test_gpu_basis_column_parity (uniform/gaussian/heavytail/skewed x 4 bases). These MIRROR hermite_fe._hermite_robust._ROBUST_AXIS_* (NOT imported: the GPU module
# avoids a top-level hermite_fe import - the cycle the in-function lazy imports work around). Keep in sync; the drift is guarded by
# tests/feature_selection/gpu/test_gpu_cpu_robust_constants_in_sync.py.
_GPU_ROBUST_SCALE_FLOOR = 1e-12  # the robust scale below which a column is degenerate (mirrors hermite_fe._hermite_robust._ROBUST_SCALE_FLOOR)
_GPU_ROBUST_AXIS_K = 3.0
_GPU_ROBUST_AXIS_OUTER_K = 10.0
_GPU_ROBUST_AXIS_GAP = 3.0
_GPU_ROBUST_AXIS_MAX_FRAC = 0.20


def _batched_quantiles(cp, M, q_fracs):
    """Per-column quantiles ``(len(q_fracs), K)`` over finite (n, K) ``M``, via the sort-free radix-select machinery (``_gpu_resident_select._radix_quantiles``) -
    BIT-IDENTICAL to ``cp.percentile(M, [q*100 ...], axis=0)`` and to ``cp.median`` at q=0.5. Replaces the per-call full sort of cp.median / cp.percentile in the
    robust-scale / heavy-tail batched path (the measured #1 GPU-launch source, 672) with one select+interp launch pair. Falls back to cp.percentile on any radix
    inapplicability / error."""
    try:
        from ._gpu_resident_select import _radix_quantiles

        out = _radix_quantiles(M, q_fracs)
        if out is not None:
            return out
    except Exception as e:
        import logging
        log_throttle(logging.getLogger(__name__), "gpu_resident_basis.radix_quantiles", logging.WARNING, "radix-select quantiles failed, falling back to the sorting cp.percentile: %s", e)
    return device_percentile(M, cp.asarray([float(q) * 100.0 for q in q_fracs]), axis=0)


def _gpu_robust_scale(cp, xf, med):
    """cupy mirror of _hermite_robust._robust_scale: 1.4826*MAD, IQR/1.349 fallback, 0.0 if degenerate."""
    mad = float(device_median(cp.abs(xf - med)))
    scale = 1.4826 * mad
    if scale > ROBUST_SCALE_FLOOR:
        return scale
    q25, q75 = (float(v) for v in device_percentile(xf, cp.asarray([25.0, 75.0])))
    iqr_scale = (q75 - q25) / 1.349
    return iqr_scale if iqr_scale > ROBUST_SCALE_FLOOR else 0.0


def _gpu_detect_heavy_tail(cp, xf):
    """cupy mirror of _hermite_robust._detect_heavy_tail_numpy (the n>=3000 oracle path)."""
    if xf.size < 8:
        return False
    med = float(device_median(xf))
    scale = _gpu_robust_scale(cp, xf, med)
    if scale <= ROBUST_SCALE_FLOOR:
        return False
    dev = cp.abs(xf - med)
    thr = _GPU_ROBUST_AXIS_OUTER_K * scale
    outer_mask = dev > thr
    n_outer = int(cp.count_nonzero(outer_mask))
    if n_outer == 0 or n_outer > _GPU_ROBUST_AXIS_MAX_FRAC * xf.size:
        return False
    bulk_edge = float(dev[~outer_mask].max())
    outer_min = float(dev[outer_mask].min())
    return (outer_min / max(bulk_edge, 1e-12)) >= _GPU_ROBUST_AXIS_GAP


def _gpu_robust_lo_hi(cp, x, xf, med):
    """Robust ``[lo, hi]`` bounds around the median for basis-domain rescaling; falls back to ``[min, max]`` when the robust scale collapses to near-zero."""
    scale = _gpu_robust_scale(cp, xf, med)
    if scale <= ROBUST_SCALE_FLOOR:
        return float(cp.min(xf)), float(cp.max(xf))
    return med - _GPU_ROBUST_AXIS_K * scale, med + _GPU_ROBUST_AXIS_K * scale


def _gpu_basis_preprocess(cp, x, basis, *, robust: bool):
    """cupy mirror of the per-basis preprocess fit (_preprocess_zscore/minmax/shift). Returns z (device).
    ``robust`` is the resolved (_robust_axis_enabled() AND _gpu_detect_heavy_tail) decision from the caller."""
    xf = x[cp.isfinite(x)]
    if basis == "hermite":  # z-score
        if robust:
            center = float(device_median(xf))
            lo, hi = _gpu_robust_lo_hi(cp, x, xf, center)
            std = (hi - lo) / 6.0
            std = std if std > 1e-12 else float(guarded_scale(cp.std(xf), cp.abs(xf).max(), xp=cp))
            return cp.clip((x - center) / std, -6.0, 6.0)
        mean = float(cp.mean(x)); std = float(guarded_scale(cp.std(x), cp.abs(x).max(), xp=cp))
        return (x - mean) / std
    if basis in ("legendre", "chebyshev"):  # min-max -> [-1, 1]
        if robust:
            med = float(device_median(xf))
            lo, hi = _gpu_robust_lo_hi(cp, x, xf, med)
            span = float(guarded_scale(hi - lo, max(abs(lo), abs(hi))))
            return cp.clip(2.0 * (x - lo) / span - 1.0, -1.0, 1.0)
        lo = float(cp.min(x)); hi = float(cp.max(x)); span = float(guarded_scale(hi - lo, max(abs(lo), abs(hi))))
        return 2.0 * (x - lo) / span - 1.0
    if basis == "laguerre":  # shift to >= 0
        if robust:
            med = float(device_median(xf))
            lo, hi = _gpu_robust_lo_hi(cp, x, xf, med)
            upper = hi - lo
            return cp.clip(x - lo + 1e-9, 0.0, upper + 1e-9)
        lo = float(cp.min(x))
        return x - lo + 1e-9
    raise ValueError(f"basis {basis!r} not GPU-ported")


def _gpu_evaluate_basis_column(cp, x, basis, degree, *, robust_axis: bool):
    """Device port of _evaluate_basis_column (no-aux / no-replay path). ``x`` is an (n,) cupy double precision operand; returns the (n,) cupy double precision
    basis-column values. ``robust_axis`` = _robust_axis_enabled() (host env, passed in to avoid a per-call import). Heavy-tail is detected on-device. Raises for an
    unported basis so the caller falls back to the host _evaluate_basis_column (never a correctness loss)."""
    xf64 = x.astype(crit_float_dtype())
    use_robust = bool(robust_axis) and _gpu_detect_heavy_tail(cp, xf64[cp.isfinite(xf64)])
    z = cp.ascontiguousarray(_gpu_basis_preprocess(cp, xf64, basis, robust=use_robust), dtype=crit_float_dtype())
    clen = _PREWARP_CLENSHAW_GPU.get(basis)
    if clen is None:
        raise ValueError(f"basis {basis!r} not GPU-ported")
    coef = [0.0] * (int(degree) + 1)
    coef[int(degree)] = 1.0
    return clen(cp, z, coef)


# --- BATCHED device basis build (matrix-native Piece 3b) ----------------------------------------------- Vectorized port of the per-column
# _gpu_evaluate_basis_column: process ALL columns of a (basis, robust) group in ONE preprocess + ONE Clenshaw call per degree (axis=0 stats over the (n, g)
# submatrix), killing the per-column cupy launch overhead that made the per-column loop perf-lose at high feature count (p200). Bit-equivalent to the per-column
# path (same math, just vectorised); guarded by test_gpu_basis_column_parity's batched leg.

_ROBUST_SCALE_COMBINE_KERNELS: dict = {}


def _get_robust_scale_combine_kernel(cp, real_t: str = "double"):
    """Lazily compile-and-cache the ``robust_scale_combine`` RawKernel for the element type ``real_t`` (fuses the MAD/IQR-fallback/degenerate combine into one launch)."""
    with _KERNEL_CACHE_LOCK:
        kern = _ROBUST_SCALE_COMBINE_KERNELS.get(real_t)
        if kern is None:
            kern = _basis_factories().kernel_robust_scale(cp, np.float32 if real_t == "float" else np.float64)  # Intentional float64: the device kernel is built in the data's own precision: float64 data keeps double
            _ROBUST_SCALE_COMBINE_KERNELS[real_t] = kern
    return kern


def _mad_median(cp, M, med):
    """``median(|M - med|)`` per column (double). By default the deviations are written straight into the column-major double block the radix select reads (one tiled launch for the
    subtraction, the absolute value and the transpose); ``MLFRAME_ABSDEV_TRANSPOSE=0`` or an inapplicable layout takes ``_batched_quantiles(cp.abs(M - med))``. Same values either way."""
    from ._absdev_transpose_gpu import absdev_cm, fused_on

    if fused_on():
        try:
            dev_cm = absdev_cm(cp, M, med)
            if dev_cm is not None:
                from ._gpu_resident_select import _radix_quantiles

                q = _radix_quantiles(dev_cm, [0.5], data_is_cm=True)
                if q is not None:
                    return q[0]
        except Exception as e:  # the chain below gives the same values
            import logging
            log_throttle(logging.getLogger(__name__), "gpu_resident_basis.absdev_cm", logging.WARNING, "fused MAD deviations failed, using the subtract / abs chain: %s", e)
    return _batched_quantiles(cp, cp.abs(M - med), [0.5])[0]


def _gpu_robust_scale_batched(cp, M, med, *, q25=None, q75=None):
    """Per-column (axis=0) robust scale over finite (n, g) M: 1.4826*MAD, IQR/1.349 fallback, 0 degenerate.

    Quantiles routed through ``_batched_quantiles`` (sort-free radix-select, bit-identical to cp.median / cp.percentile) to drop the per-call full sort - the
    measured #1 GPU-launch source. ``q25`` / ``q75`` may be passed pre-computed by a caller that already extracted M's quartiles (e.g. heavy-tail folds them into
    one [0.25,0.5,0.75] radix call) to skip the redundant q25/q75 select+interp here."""
    mad = _mad_median(cp, M, med)  # median(|M-med|) per column
    if q25 is None or q75 is None:
        q = _batched_quantiles(cp, M, [0.25, 0.75])  # (2, g) == cp.percentile(M,[25,75],axis=0)
        q25, q75 = q[0], q[1]
    # FUSED combine (launch-reduction): 1.4826*MAD, IQR/1.349 fallback, 0 degenerate - one (K,) kernel vs
    # the scale + iqr + where + where chain. Same f64 ops -> bit-identical; cupy chain fallback on error.
    try:
        K = int(mad.shape[0])
        out = cp.empty(K, dtype=crit_float_dtype())
        combine = _get_robust_scale_combine_kernel(cp, "float" if out.dtype == cp.float32 else "double")
        threads = block_size_for(combine, work_items=K)
        # The kernel's element type follows the buffers actually launched (cast to the crit dtype), not the dtype ``mad`` arrived in:
        # a float64 ``mad`` under a float32 crit dtype would otherwise read the float32 vectors as doubles.
        mad_c = cp.ascontiguousarray(mad.astype(crit_float_dtype(), copy=False))
        q25_c = cp.ascontiguousarray(q25.astype(crit_float_dtype(), copy=False))
        q75_c = cp.ascontiguousarray(q75.astype(crit_float_dtype(), copy=False))
        combine(((K + threads - 1) // threads,), (threads,), (mad_c, q25_c, q75_c, np.int32(K), out))
        return out
    except Exception as e:
        import logging
        log_throttle(logging.getLogger(__name__), "gpu_resident_basis.robust_scale_kernel", logging.WARNING,
                     "robust-scale RawKernel failed, falling back to the cupy chain: %s", e)
        scale = 1.4826 * mad
        iqr = (q75 - q25) / 1.349
        return cp.where(scale > ROBUST_SCALE_FLOOR, scale, cp.where(iqr > ROBUST_SCALE_FLOOR, iqr, 0.0))


def _gpu_robust_lo_hi_batched(cp, M, med, scale):
    """Per-column robust ``[lo, hi]`` bounds around ``med``; columns with a degenerate (near-zero) scale fall back to their raw ``[min, max]``."""
    deg = scale <= ROBUST_SCALE_FLOOR
    lo = cp.where(deg, M.min(axis=0), med - _GPU_ROBUST_AXIS_K * scale)
    hi = cp.where(deg, M.max(axis=0), med + _GPU_ROBUST_AXIS_K * scale)
    return lo, hi


# Tiled version of heavy_tail_stats (same layout as col_meanstd_tiled): a warp reads 32 adjacent columns of one row.
_HEAVY_TAIL_STATS_TILED_KERNELS: dict = {}


def _get_heavy_tail_stats_tiled_kernel(cp, real_t: str = "double"):
    """The tiled ``heavy_tail_stats`` and ``heavy_tail_finish`` RawKernels for the element type ``real_t`` (one module per type, cached under the kernel lock)."""
    with _KERNEL_CACHE_LOCK:
        kern = _HEAVY_TAIL_STATS_TILED_KERNELS.get(real_t)
        if kern is None:
            f = _basis_factories()
            kern = (f.kernel_heavy_tail(cp, np.float32 if real_t == "float" else np.float64), f.kernel_heavy_tail_finish(cp, np.float32 if real_t == "float" else np.float64))  # Intentional float64: the device kernel is built in the data's own precision: float64 data keeps double
            _HEAVY_TAIL_STATS_TILED_KERNELS[real_t] = kern
    return kern


def _launch_heavy_tail(cp, Mc, med_c, scale_c, n: int, K: int, out_v, shares: "int | None" = None) -> None:
    """Write the per-column heavy-tail verdicts (int8) of the contiguous (n, K) matrix ``Mc`` into ``out_v``: the tiled stats kernel over ``shares`` row shares (default: enough for about eight blocks per
    SM) and the finishing kernel that combines the partials."""
    real_t = "float" if Mc.dtype == cp.float32 else "double"
    heavy, finish = _get_heavy_tail_stats_tiled_kernel(cp, real_t)
    col_blocks = (K + 31) // 32
    if shares is None:
        sms = int(cp.cuda.Device().attributes["MultiProcessorCount"])
        shares = int(max(1, min(64, -(-(sms * 8) // col_blocks), max(1, n // 256))))  # grid fill: enough row shares for about eight blocks per SM
    part_n = cp.empty((shares, K), dtype=cp.int64)
    part_b = cp.empty((shares, K), dtype=cp.float64)  # Intentional float64: deviation partials compared with thresholds at full precision
    part_o = cp.empty((shares, K), dtype=cp.float64)  # Intentional float64: deviation partials compared with thresholds at full precision
    heavy((col_blocks, shares), (32, 8),  # launch-ok: 32x8 tile fixed by the kernel's shared layout
        (Mc, med_c, scale_c, float(_GPU_ROBUST_AXIS_OUTER_K), np.int64(n), np.int32(K), part_n, part_b, part_o))
    finish(((K + 127) // 128,), (128,),  # launch-ok: one thread per column, the block width has no effect
        (scale_c, part_n, part_b, part_o, np.int32(shares), float(_GPU_ROBUST_AXIS_GAP), float(_GPU_ROBUST_AXIS_MAX_FRAC), np.int64(n), np.int32(K), out_v))


def _gpu_detect_heavy_tail_batched(cp, M):
    """Vectorized per-column heavy-tail over a FINITE (n, K) matrix (caller skips non-finite cols). Returns (K,) cupy bool, matching _gpu_detect_heavy_tail per column.

    The post-quantile outlier stats + verdict (dev=|M-med|, outer mask, n_outer, bulk_edge max, outer_min,
    gap, the bool AND-chain - ~10 cuLaunchKernel) fuse into ONE block-per-column RawKernel: max/min reduce order-independently (bit-identical to cp.max/min),
    n_outer is an exact int, and thread 0 emits the final bool. Falls back to the cupy reduction chain on any kernel error."""
    return memoised("heavy_tail", M, lambda: _detect_heavy_tail_batched(cp, M))  # once per operand inside an operand_scope (the routing and the cell build of one block)


def _detect_heavy_tail_batched(cp, M):
    """The body of :func:`_gpu_detect_heavy_tail_batched`."""
    n = int(M.shape[0])
    # med + q25 + q75 of M fold into ONE radix-select call (same M); MAD's median(|M-med|) stays separate
    # (needs med first). Bit-identical to cp.median(M)/cp.percentile(M,[25,75]).
    q = _batched_quantiles(cp, M, [0.25, 0.5, 0.75])
    med = q[1]
    scale = _gpu_robust_scale_batched(cp, M, med, q25=q[0], q75=q[2])
    try:
        Mc = cp.ascontiguousarray(M.astype(crit_float_dtype(), copy=False))
        K = int(Mc.shape[1])
        out_v = cp.empty(K, dtype=cp.int8)
        _launch_heavy_tail(cp, Mc, cp.ascontiguousarray(med.astype(crit_float_dtype(), copy=False)), cp.ascontiguousarray(scale.astype(crit_float_dtype(), copy=False)), n, K, out_v)
        return out_v.astype(cp.bool_)
    except Exception as e:
        import logging
        log_throttle(logging.getLogger(__name__), "gpu_resident_basis.robust_axis_kernel", logging.WARNING,
                     "robust-axis-outlier RawKernel failed, falling back to the cupy chain: %s", e)
        dev = cp.abs(M - med)
        outer = dev > (_GPU_ROBUST_AXIS_OUTER_K * scale)
        n_outer = outer.sum(axis=0)
        bulk_edge = cp.where(outer, -cp.inf, dev).max(axis=0)
        outer_min = cp.where(outer, dev, cp.inf).min(axis=0)
        gap_ok = (outer_min / cp.maximum(bulk_edge, 1e-12)) >= _GPU_ROBUST_AXIS_GAP
        return (scale > ROBUST_SCALE_FLOOR) & (n_outer > 0) & (n_outer <= _GPU_ROBUST_AXIS_MAX_FRAC * n) & gap_ok


_BASIS_PREPROCESS_KERNELS: dict = {}


def _get_basis_preprocess_kernel(cp, real_t: str = "double"):
    """Lazily compile-and-cache the robust ``basis_preprocess`` RawKernel for the element type ``real_t`` (per-basis clipped rescale: z-score/min-max/shift, robust lo/hi already computed; arithmetic in double)."""
    with _KERNEL_CACHE_LOCK:
        kern = _BASIS_PREPROCESS_KERNELS.get(real_t)
        if kern is None:
            kern = _basis_factories().kernel_preprocess(cp, np.float32 if real_t == "float" else np.float64)  # Intentional float64: the device kernel is built in the data's own precision: float64 data keeps double
            _BASIS_PREPROCESS_KERNELS[real_t] = kern
    return kern


_BASIS_PREPROCESS_CODE = {"hermite": 0, "legendre": 1, "chebyshev": 1, "laguerre": 2}

# Non-robust preprocess fused: hermite z = (x-mean)/std (no clip); legendre/cheb z = 2(x-lo)/span - 1 (no
# clip); laguerre z = x-lo+1e-9. p0/p1 are the per-column params; ONE launch vs the cupy reduction+arith chain.
_BASIS_PREPROCESS_NR_KERNELS: dict = {}
_BASIS_PREPROCESS_NR_RCP_KERNELS: dict = {}


def _get_basis_preprocess_nr_kernel(cp, real_t: str = "double"):
    """Lazily compile-and-cache the non-robust ``basis_preprocess_nr`` RawKernel (unclipped per-basis rescale from precomputed p0/p1 params)."""
    with _KERNEL_CACHE_LOCK:
        kern = _BASIS_PREPROCESS_NR_KERNELS.get(real_t)
        if kern is None:
            kern = _basis_factories().kernel_preprocess_nr(cp, np.float32 if real_t == "float" else np.float64)  # Intentional float64: the device kernel is built in the data's own precision: float64 data keeps double
            _BASIS_PREPROCESS_NR_KERNELS[real_t] = kern
    return kern


def _get_basis_preprocess_nr_rcp_kernel(cp, real_t: str = "double", acc: Any = None):
    """Lazily compile-and-cache the ``basis_preprocess_nr_rcp`` RawKernel (the non-robust rescale with the per-column reciprocals of p1) for ``real_t`` and the arithmetic dtype ``acc`` (default:
    the factories' ``acc_dtype``)."""
    real = np.float32 if real_t == "float" else np.float64  # Intentional float64: built in the data's own precision
    acc = np.dtype(_basis_factories().acc_dtype(real) if acc is None else acc)
    with _KERNEL_CACHE_LOCK:
        kern = _BASIS_PREPROCESS_NR_RCP_KERNELS.get((real_t, acc.str))
        if kern is None:
            kern = _basis_factories().kernel_preprocess_nr_rcp(cp, real, acc)
            _BASIS_PREPROCESS_NR_RCP_KERNELS[(real_t, acc.str)] = kern
    return kern


def _preprocess_nr_rcp_on() -> bool:
    """Whether the non-robust preprocess runs ``basis_preprocess_nr_rcp`` (default); ``MLFRAME_BASIS_PREPROCESS_RCP=0`` restores ``basis_preprocess_nr``, which divides per element."""
    return os.environ.get("MLFRAME_BASIS_PREPROCESS_RCP", "1").strip().lower() not in ("0", "false", "off", "no")


# Tiled version: a thread's column is the block's x index, so a warp reads 32 adjacent columns of one row (one coalesced transaction);
# the older one-block-per-column kernel read M[i*K + col] with the threads of one block K elements apart. The row groups (y) are
# summed in one shared tile, the same two passes as above.
_COL_MEANSTD_TILED_KERNELS: dict = {}


def _col_meanstd(cp, Mc):
    """Per-column mean AND std (ddof=0, two-pass) of a C-contiguous (n, K) f64 matrix in ONE launch (vs
    Mc.mean(axis=0) + Mc.std(axis=0)). Same two-pass formula as cupy std -> rel ~1e-13 (basis path tol 1e-6). The fused column-moments pass by default
    (float32 blocks: std within 1e-6 of the double value, the group sums run in float), the tiled kernel under ``MLFRAME_COL_MOMENTS_FUSED=0``."""
    if _col_moments_fused_on():
        mean, std, _mn, _mx = _col_moments(cp, Mc)
        return mean.astype(Mc.dtype), std.astype(Mc.dtype)
    real_t = "float" if Mc.dtype == cp.float32 else "double"
    n, K = int(Mc.shape[0]), int(Mc.shape[1])
    mean = cp.empty(K, dtype=Mc.dtype)
    std = cp.empty(K, dtype=Mc.dtype)
    kern = _col_meanstd_tiled_kernel(cp, real_t)
    kern(((K + 31) // 32,), (32, 8), (Mc, np.int64(n), np.int32(K), mean, std))  # launch-ok: 32x8 tile fixed by the kernel's shared layout
    return mean, std


def _col_meanstd_tiled_kernel(cp, real_t):
    """The tiled column mean/std kernel for the value type ``real_t`` (one module per type, cached under the kernel lock)."""
    with _KERNEL_CACHE_LOCK:
        kern = _COL_MEANSTD_TILED_KERNELS.get(real_t)
        if kern is None:
            kern = _basis_factories().kernel_meanstd(cp, np.float32 if real_t == "float" else np.float64)  # Intentional float64: the device kernel is built in the data's own precision: float64 data keeps double
            _COL_MEANSTD_TILED_KERNELS[real_t] = kern
    return kern


_CENTRE_KERNELS: dict = {}


def _centred_block(cp, M, out_dtype):
    """``(M - column mean)`` of the ``(n, g)`` block ``M`` with the mean taken and subtracted in double and the result written as ``out_dtype``: one reduction and one elementwise launch, and no
    double-precision copy of the block (the earlier form made one, centred it and narrowed it in four launches)."""
    key = (str(M.dtype), str(np.dtype(out_dtype)))
    with _KERNEL_CACHE_LOCK:
        kern = _CENTRE_KERNELS.get(key)
        if kern is None:
            # Intentional float64: the centring mean is a double accumulator; dtype dispatch
            kern = _CENTRE_KERNELS.setdefault(key, cp.ElementwiseKernel("T x, float64 m", "O y", "y = (O)((double)x - m)", "basis_centre_block"))

    def _centre():
        """The centred block, registered with the active operand scope."""
        # Intentional float64: the centring mean is a double accumulator; dtype dispatch
        mean = _col_moments(cp, cp.ascontiguousarray(M))[0] if _col_moments_fused_on() and M.dtype in (cp.float32, cp.float64) else M.mean(axis=0, dtype=cp.float64)
        return register(kern(M, mean[None, :], cp.empty(M.shape, dtype=out_dtype)))  # registered: the moments of the centred block are memoised in the scope too

    return memoised(("centred_block", str(np.dtype(out_dtype))), M, _centre)


_PREPROCESS_PARAMS = None


def _preprocess_params_fused_on() -> bool:
    """Whether the non-robust preprocess builds its per-column ``(p0, 1 / p1)`` in one launch (default) or through the reference chain (``MLFRAME_BASIS_PREPROCESS_PARAMS_FUSED=0``)."""
    return os.environ.get("MLFRAME_BASIS_PREPROCESS_PARAMS_FUSED", "1").strip().lower() not in ("0", "false", "off", "no")


def _preprocess_params_kernel(cp):
    """The elementwise kernel of the per-column preprocess parameters, the same operations in the same types as the reference chain: hermite ``p0 = (T) mean``, ``p1 = guarded_scale((T) std,
    max(|min|, |max|))``; legendre / chebyshev ``p0 = min``, ``p1 = guarded_scale(max - min, max(|min|, |max|))``; laguerre ``p0 = p1 = min``; then ``1 / (double) p1`` rounded to ``R``."""
    global _PREPROCESS_PARAMS
    if _PREPROCESS_PARAMS is None:
        _PREPROCESS_PARAMS = cp.ElementwiseKernel(
            # Intentional float64: the moments pass gives the mean and std in double
            "float64 mean, float64 sd, T mn, T mx, int32 code, T tol",
            # R: the rescaling kernel's arithmetic type; the quotient is formed in double and rounded once to it
            "T p0, R rcp",
            """
            T a, p1;
            if (code == 0) {
                a = (T)mean;
                const T s = (T)sd;
                const T mag = fmax(fabs(mn), fabs(mx));
                p1 = s > tol * fabs(mag) ? s : (T)1;
            } else if (code == 1) {
                a = mn;
                const T span = mx - mn;
                const T mag = fmax(fabs(mn), fabs(mx));
                p1 = span > tol * fabs(mag) ? span : (T)1;
            } else {
                a = mn;
                p1 = mn;
            }
            p0 = a;
            rcp = (R)(1.0 / (double)p1);
            """,
            "basis_preprocess_params",
        )
    return _PREPROCESS_PARAMS


def _gpu_basis_preprocess_nonrobust_fused(cp, M, basis):
    """Non-robust preprocess for a (n, g) M sharing one basis, FUSED into a single kernel (the per-column
    mean/std or min/max reductions + the per-element transform) - bit-identical to the cupy chain."""
    code = _BASIS_PREPROCESS_CODE[basis]
    n, g = int(M.shape[0]), int(M.shape[1])
    # Centre in float64 BEFORE narrowing: a large offset (1e10 + unit spread) has a float32 step of about 1e3, so narrowing first erased
    # the spread. The transforms are affine in the data, so the statistics of the centred block give the same output.
    # Intentional float64: the column means are accumulated and subtracted in double, the centred block is written in the criterion dtype in the same launch (no double copy of the block)
    Mc = _centred_block(cp, M, crit_float_dtype())
    if _preprocess_params_fused_on() and _preprocess_nr_rcp_on() and _col_moments_fused_on() and Mc.dtype in (cp.float32, cp.float64):
        # the column statistics of one moments pass, then ONE launch for (p0, 1 / p1) in place of the cast / abs / maximum / guarded-scale / widen / divide chain below
        m64, s64, mn, mx = _col_moments(cp, Mc)
        acc = _basis_factories().acc_dtype(Mc.dtype)
        p0c = cp.empty(g, dtype=Mc.dtype)
        second = cp.empty(g, dtype=acc)  # the reciprocal the rescaling kernel multiplies by, in its arithmetic type
        _preprocess_params_kernel(cp)(m64, s64, mn, mx, np.int32(code), Mc.dtype.type(_REL_TOL), p0c, second)
        out = cp.empty((n, g), dtype=Mc.dtype)
        preprocess_nr = _get_basis_preprocess_nr_rcp_kernel(cp, "float" if Mc.dtype == cp.float32 else "double", acc)
        threads = block_size_for(preprocess_nr, work_items=n * g)
        preprocess_nr(((n * g + threads - 1) // threads,), (threads,), (Mc, p0c, second, np.int32(code), np.int64(n), np.int32(g), out))
        return out
    if code == 0:  # hermite: (M-mean)/std
        if _col_moments_fused_on():  # mean, std and the max |v| (from the min and max) in ONE pass
            _m64, _s64, _mn, _mx = _col_moments(cp, Mc)
            _mean, _std = _m64.astype(Mc.dtype), _s64.astype(Mc.dtype)
            _mag = cp.maximum(cp.abs(_mn), cp.abs(_mx))
        else:
            _mean, _std = _col_meanstd(cp, Mc)  # mean + std in ONE launch
            _mag = cp.abs(Mc).max(axis=0)
        p0 = _mean; p1 = guarded_scale(_std, _mag, xp=cp)
    elif code == 1:                                # legendre/cheb: 2(M-lo)/span - 1
        lo, hi = _col_minmax(cp, Mc)               # min + max in ONE launch (bit-identical)
        p0 = lo; p1 = guarded_scale(hi - lo, cp.maximum(cp.abs(lo), cp.abs(hi)), xp=cp)
    else:                                          # laguerre: M-lo+1e-9 (p1 unused)
        p0 = _col_minmax(cp, Mc)[0] if _col_moments_fused_on() else Mc.min(axis=0); p1 = p0
    out = cp.empty((n, g), dtype=crit_float_dtype())
    total = n * g
    real_t = "float" if Mc.dtype == cp.float32 else "double"
    p1c = cp.ascontiguousarray(p1.astype(crit_float_dtype(), copy=False))
    if _preprocess_nr_rcp_on():
        acc = _basis_factories().acc_dtype(Mc.dtype)
        preprocess_nr = _get_basis_preprocess_nr_rcp_kernel(cp, real_t, acc)
        # Intentional float64: the quotient is formed in double and rounded once to the kernel's arithmetic type
        second = (1.0 / p1c.astype(cp.float64)).astype(acc, copy=False)
    else:
        preprocess_nr = _get_basis_preprocess_nr_kernel(cp, real_t)
        second = p1c
    threads = block_size_for(preprocess_nr, work_items=total)
    preprocess_nr(((total + threads - 1) // threads,), (threads,),
        (Mc, cp.ascontiguousarray(p0.astype(crit_float_dtype(), copy=False)), second, np.int32(code), np.int64(n), np.int32(g), out))
    return out


# Tiled version of col_minmax (same layout as col_meanstd_tiled): a warp reads 32 adjacent columns of one row.
_COL_MINMAX_TILED_KERNELS: dict = {}


def _col_moments_fused_on() -> bool:
    """Whether the column statistics run through the fused column-moments kernel (default); ``MLFRAME_COL_MOMENTS_FUSED=0`` restores the tiled kernels of version 1."""
    return os.environ.get("MLFRAME_COL_MOMENTS_FUSED", "1").strip().lower() not in ("0", "false", "off", "no")


def _col_moments(cp, Mc):
    """``(mean, std, min, max)`` of the columns of the finite (n, K) ``Mc`` in ONE pass (``_column_moments_fused_gpu``): mean and std (ddof 0) in double, min and max in ``Mc``'s dtype."""
    from ._column_moments_fused_gpu import column_moments

    return memoised("column_moments", Mc, lambda: column_moments(cp, Mc))  # once per operand inside a routing sweep's operand_scope


def _col_minmax(cp, Mc):
    """Per-column min AND max of a C-contiguous (n, K) f64 matrix in ONE launch (vs Mc.min(axis=0) +
    Mc.max(axis=0)). min/max reduce order-independently -> bit-identical. Returns (mn (K,), mx (K,)). The fused column-moments pass by default (its grid
    spreads the row chunks: the tiled kernel ran K / 32 blocks, a flat 1.5 ms at 100000 rows), the tiled kernel under ``MLFRAME_COL_MOMENTS_FUSED=0``."""
    if _col_moments_fused_on():
        _mean, _std, mn, mx = _col_moments(cp, Mc)
        return mn, mx
    real_t = "float" if Mc.dtype == cp.float32 else "double"
    n, K = int(Mc.shape[0]), int(Mc.shape[1])
    mn = cp.empty(K, dtype=Mc.dtype)
    mx = cp.empty(K, dtype=Mc.dtype)
    kern = _col_minmax_tiled_kernel(cp, real_t)
    kern(((K + 31) // 32,), (32, 8), (Mc, np.int64(n), np.int32(K), mn, mx))  # launch-ok: 32x8 tile fixed by the kernel's shared layout
    return mn, mx


def _col_minmax_tiled_kernel(cp, real_t):
    """The tiled column min/max kernel for the value type ``real_t`` (one module per type, cached under the kernel lock)."""
    with _KERNEL_CACHE_LOCK:
        kern = _COL_MINMAX_TILED_KERNELS.get(real_t)
        if kern is None:
            kern = _basis_factories().kernel_minmax(cp, np.float32 if real_t == "float" else np.float64)  # Intentional float64: the device kernel is built in the data's own precision: float64 data keeps double
            _COL_MINMAX_TILED_KERNELS[real_t] = kern
    return kern


def _gpu_basis_preprocess_robust_fused(cp, M, basis):
    """Robust preprocess for a (n, g) M sharing one basis, FUSED into a single kernel (lo/hi from the median+scale, the std-fallback, and the per-basis clip/scale done
    per-element in ONE launch) instead of the cupy where/clip/arith chain. med + scale come from the radix-quantile path; mn/mx (and std for the hermite fallback)
    are per-column reductions. Bit-identical to the cupy chain (same f64 ops)."""
    med = _batched_quantiles(cp, M, [0.5])[0]
    scale = _gpu_robust_scale_batched(cp, M, med)
    code = _BASIS_PREPROCESS_CODE[basis]
    n, g = int(M.shape[0]), int(M.shape[1])
    # Centre on the median in float64 BEFORE narrowing (see the non-robust path). The kernel then runs on centred values with a zero
    # median; min, max and std of the centred block are the shifted originals, so the output is unchanged apart from the rounding.
    med64 = cp.asarray(med, dtype=cp.float64)  # Intentional float64: the basis moments and the median shift are computed in double
    Mc = cp.ascontiguousarray((cp.asarray(M, dtype=cp.float64) - med64).astype(crit_float_dtype(), copy=False))
    mn, mx = _col_minmax(cp, Mc)  # min + max in ONE launch (bit-identical)
    stdcol = Mc.std(axis=0) if code == 0 else scale  # std only used by the hermite fallback; else unused
    out = cp.empty((n, g), dtype=crit_float_dtype())
    total = n * g
    preprocess = _get_basis_preprocess_kernel(cp, "float" if Mc.dtype == cp.float32 else "double")
    threads = block_size_for(preprocess, work_items=total)
    preprocess(((total + threads - 1) // threads,), (threads,),
        (Mc, cp.zeros(g, dtype=crit_float_dtype()),
         cp.ascontiguousarray(scale.astype(crit_float_dtype(), copy=False)),
         cp.ascontiguousarray(mn.astype(crit_float_dtype(), copy=False)),
         cp.ascontiguousarray(mx.astype(crit_float_dtype(), copy=False)),
         cp.ascontiguousarray(stdcol.astype(crit_float_dtype(), copy=False)),
         np.int32(code), float(_GPU_ROBUST_AXIS_K), np.int64(n), np.int32(g), out))
    return out


def _gpu_basis_preprocess_batched(cp, M, basis, *, robust):
    """Vectorized per-basis preprocess over (n, g) M (all g columns share basis + robust). Returns Z (n, g)."""
    if basis in _BASIS_PREPROCESS_CODE:
        try:
            return _gpu_basis_preprocess_robust_fused(cp, M, basis) if robust else _gpu_basis_preprocess_nonrobust_fused(cp, M, basis)
        except Exception as e:
            import logging
            log_throttle(logging.getLogger(__name__), "gpu_resident_basis.fused_preprocess", logging.WARNING, "fused basis-preprocess kernel failed, falling back to the exact cupy chain: %s", e)
    if basis == "hermite":  # z-score
        if robust:
            center = _batched_quantiles(cp, M, [0.5])[0]
            scale = _gpu_robust_scale_batched(cp, M, center)
            lo, hi = _gpu_robust_lo_hi_batched(cp, M, center, scale)
            std = (hi - lo) / 6.0
            std = cp.where(std > 1e-12, std, guarded_scale(M.std(axis=0), cp.abs(M).max(axis=0), xp=cp))
            return cp.clip((M - center) / std, -6.0, 6.0)
        mean = M.mean(axis=0); std = guarded_scale(M.std(axis=0), cp.abs(M).max(axis=0), xp=cp)
        return (M - mean) / std
    if basis in ("legendre", "chebyshev"):  # min-max -> [-1, 1]
        if robust:
            med = _batched_quantiles(cp, M, [0.5])[0]
            scale = _gpu_robust_scale_batched(cp, M, med)
            lo, hi = _gpu_robust_lo_hi_batched(cp, M, med, scale)
            span = guarded_scale(hi - lo, cp.maximum(cp.abs(lo), cp.abs(hi)), xp=cp)
            return cp.clip(2.0 * (M - lo) / span - 1.0, -1.0, 1.0)
        lo = M.min(axis=0); hi = M.max(axis=0)
        span = guarded_scale(hi - lo, cp.maximum(cp.abs(lo), cp.abs(hi)), xp=cp)
        return 2.0 * (M - lo) / span - 1.0
    if basis == "laguerre":  # shift -> >= 0
        if robust:
            med = _batched_quantiles(cp, M, [0.5])[0]
            scale = _gpu_robust_scale_batched(cp, M, med)
            lo, hi = _gpu_robust_lo_hi_batched(cp, M, med, scale)
            upper = hi - lo
            return cp.clip(M - lo + 1e-9, 0.0, upper + 1e-9)
        lo = M.min(axis=0)
        return M - lo + 1e-9
    raise ValueError(f"basis {basis!r} not GPU-ported")


def _gpu_evaluate_basis_matrix(cp, M, bases, degrees, *, robust_axis, heavy_host=None):
    """BATCHED device build. ``M`` is a finite (n, K) cupy operand matrix; ``bases`` a per-column basis list; ``degrees`` the degree sequence. Groups columns by
    (basis, robust-decision) and runs the preprocess + one-hot Clenshaw VECTORISED per group/degree. Returns ``(cand_matrix (n, total), meta)`` where ``meta`` is a
    list of ``(col_idx, basis, degree)`` aligned with the candidate columns (any column whose basis is not GPU-ported is dropped - the caller host-fallbacks those).
    ``(None, [])`` if empty.

    ``heavy_host`` (optional (K,) bool): the per-column heavy-tail verdict. It is BASIS-INDEPENDENT (a function of M's values only), so a caller that evaluates the
    SAME M under several candidate bases (the routing sweep) computes it ONCE and passes it in - avoiding the 4x redundant cp.median/percentile reduction
    _gpu_detect_heavy_tail_batched would otherwise run per basis. Bit-identical (same M -> same verdict)."""
    _n, K = M.shape
    if heavy_host is None:
        if robust_axis:
            heavy_host = cp.asnumpy(_gpu_detect_heavy_tail_batched(cp, M))
        else:
            heavy_host = np.zeros(K, dtype=bool)
    groups: dict = {}
    for ci in range(K):
        groups.setdefault((bases[ci], False if bases[ci] in NONPOLY_BASES else bool(heavy_host[ci])), []).append(ci)  # the non-polynomial fits ignore the robust axis: one group per basis, not one more for its heavy-tailed columns
    cand_blocks: list = []
    meta: list = []

    def _columns(idx):
        """``M[:, idx]``, or ``M`` itself when ``idx`` is every column in order (the routing sweep's one-basis groups): the gather was a full copy of the block per basis."""
        return M if len(idx) == K and idx[0] == 0 and idx[-1] == K - 1 else M[:, idx]

    for (basis, robust), idx in groups.items():
        if basis in NONPOLY_BASES:
            # fourier / rbf / sigmoid / pade: one launch builds every (column, degree) cell of the group (their fit does not use the robust axis)
            built = nonpoly_block_gpu(cp, _columns(idx), basis, list(degrees))
            if built is not None:
                cand_blocks.append(built[0])
                meta.extend((idx[c], basis, d) for c, d in built[1])
            continue
        clen = _PREWARP_CLENSHAW_GPU.get(basis)
        if clen is None:
            continue
        Mg = _columns(idx)
        Zg = _gpu_basis_preprocess_batched(cp, Mg, basis, robust=robust)
        # FUSED: one RawKernel builds B_d(Zg) for ALL degrees x columns (layout [d0: all cols][d1: ...]),
        # bit-identical to the per-degree clen() chain it replaces. Fallback to clen() per degree on miss.
        block = _clenshaw_basis_block_gpu(cp, Zg, basis, list(degrees))
        if block is not None:
            cand_blocks.append(block)
            for d in degrees:
                meta.extend((ci, basis, int(d)) for ci in idx)
        else:
            for d in degrees:
                coef = [0.0] * (int(d) + 1)
                coef[int(d)] = 1.0
                cand_blocks.append(clen(cp, Zg, coef))  # (n, len(idx))
                meta.extend((ci, basis, int(d)) for ci in idx)
    if not cand_blocks:
        return None, []
    if len(cand_blocks) == 1:  # a single block is the answer as is: no concatenate copy
        return cp.ascontiguousarray(cand_blocks[0]), meta
    return cp.ascontiguousarray(cp.concatenate(cand_blocks, axis=1)), meta


from ._gpu_resident_basis_factories import _ABS_CORR_KERNELS, _ABS_CORR_SRC, _get_abs_corr_kernel  # noqa: F401 -- carved with its compile point
_TARGET_MOMENTS: "dict[tuple, tuple]" = {}
_TARGET_MOMENTS_LOCK = threading.Lock()


def _centred_target(cp, y_cont, work_dtype):
    """``(centred target, its sum of squares)`` of ``y_cont`` in ``work_dtype``, kept for the last few targets: every candidate block of a fit scores against the same continuous target, and the mean, the
    subtraction and the square-sum were five launches per block. The entry holds the target array itself, so its device pointer cannot be reused by another array while the entry lives.
    """
    key = (int(y_cont.data.ptr), tuple(y_cont.shape), str(y_cont.dtype), str(work_dtype))
    with _TARGET_MOMENTS_LOCK:
        hit = _TARGET_MOMENTS.get(key)
    if hit is not None and hit[0] is y_cont:
        return hit[1], hit[2]
    yv = y_cont.astype(work_dtype, copy=False).ravel()
    yc = cp.ascontiguousarray(yv - yv.mean())
    syy = (yc * yc).sum().astype(cp.float64)  # Intentional float64: held as double once, so the tiled finish reads it without a per-block cast
    with _TARGET_MOMENTS_LOCK:
        if len(_TARGET_MOMENTS) >= 4:
            _TARGET_MOMENTS.pop(next(iter(_TARGET_MOMENTS)))  # evict-ok: a miss recomputes the centred target from y_cont
        _TARGET_MOMENTS[key] = (y_cont, yc, syy)
    return yc, syy


def _gpu_batched_abs_corr(cp, cand, y_cont, mu=None):
    """|Pearson corr| of every column of ``cand`` (n, m) with the (n,) continuous ``y_cont``, on device.
    Degenerate columns (std <= 1e-12) or non-finite results -> -1.0 (so the host argmax skips them, mirroring
    the host router's ``if std(v) < 1e-12: continue``). Same Pearson definition as np.corrcoef(v, y)[0,1].

    FUSED (launch-reduction): one RawKernel (one block per column, one-pass sums) computes corr =
    cov/sqrt(vx*vy) - algebraically identical to the centered cupy form - instead of the subtract/multiply/sum(axis) chain (~10 cuLaunchKernel). Parity <1e-6 vs the
    centered form (one-pass re-association), within the router's documented <1e-6 corr tolerance (the argmax/tie logic is unchanged). Falls back to the cupy chain
    on any kernel error."""
    try:
        cand2 = cand if cand.ndim == 2 else cand[:, None]
        n, m = int(cand2.shape[0]), int(cand2.shape[1])
        # The kernel is templated on the element type and centres inside, so a column keeps the precision it arrived with: narrowing a float64 column to float32 BEFORE the centring
        # erases a signal that sits on a large offset (a 1e10 offset has a float32 spacing of 1024). Only a non-float input is promoted.
        # Intentional float64: a float32 column with a large offset loses its signal before centring (1e10 offset = 1024 float32 spacing).
        work_dtype = cand2.dtype if cand2.dtype in (cp.float32, cp.float64) else cp.dtype(cp.float64)
        cand2 = cp.ascontiguousarray(cand2.astype(work_dtype, copy=False))
        yc, syy_dev = _centred_target(cp, y_cont, work_dtype)
        if m >= MIN_COLUMNS:
            # ``mu``: the column means when the caller already has them (the fused validity pass); otherwise the fused column-moments pass
            # the means go in as they come (double from the moments pass): the tiled kernel reads either type, so no narrowing launch
            mu = _col_moments(cp, cand2)[0] if mu is None else cp.ascontiguousarray(cp.asarray(mu))
            return abs_corr_tiled(cp, cand2, yc, mu, syy_dev)  # version 2: a warp reads consecutive columns of one row; the result stays on the device
        mu = cp.ascontiguousarray(cand2.mean(axis=0) if mu is None else cp.asarray(mu, dtype=cand2.dtype))
        Syy = float(syy_dev)
        out = cp.empty(m, dtype=cp.float64)  # Intentional float64: statistic vector (|corr|), accumulated in double
        real_t = "float" if cand2.dtype == cp.float32 else "double"
        # Intentional float64: scalar kernel argument contract (must match the CUDA kernel signature)
        abs_corr_kernel = _get_abs_corr_kernel(real_t)
        abs_corr_kernel((m,), (block_size_for(abs_corr_kernel, dyn_smem=2 * 8, work_items=n),), (cand2, yc, mu, np.int64(n), np.int32(m), np.float64(Syy), out), shared_mem=2 * 8)  # Intentional float64: the basis moments and the median shift are computed in double
        return out
    except Exception as e:
        import logging
        log_throttle(logging.getLogger(__name__), "gpu_resident_basis.abs_corr_kernel", logging.WARNING,
                     "abs-corr RawKernel failed, falling back to the cupy chain: %s", e)
        cand = cand if cand.ndim == 2 else cand[:, None]
        y_cont = y_cont.ravel()
        yc = y_cont - y_cont.mean()
        yn = cp.sqrt((yc * yc).sum())
        cc = cand - cand.mean(axis=0)
        cn = cp.sqrt((cc * cc).sum(axis=0))
        num = (cc * yc[:, None]).sum(axis=0)
        denom = cn * yn
        corr = cp.abs(cp.where(denom > 1e-300, num / denom, 0.0))
        return cp.where(cp.isfinite(corr) & (cn > 1e-12), corr, -1.0)


#: the |corr| margin a later basis needs over the best one when the cells ran in float arithmetic: above the float noise of a degree-9 recurrence (measured 1.5e-6 of the column scale)
ROUTE_TIE_TOL_FLOAT = 2e-6


def _gpu_route_bases_batched(cp, M, y_cont, candidate_bases, degrees, *, robust_axis):
    """Device port of the no-aux ``basis_route_by_signal`` for ALL columns of finite (n, K) ``M`` at once.
    For each candidate basis it evaluates every column x degree on the device (reusing
    ``_gpu_evaluate_basis_matrix``), computes the |corr| vs ``y_cont``, then runs the EXACT host argmax
    (per-column ``bcorr = max over degrees`` with degenerate-skip, then first-basis-wins argmax over ``candidate_bases``). Returns a length-K list of chosen basis
    names, or ``None`` at a column index where no basis produced a usable expansion (caller host-fallbacks that column to basis_route_by_moments).

    Only the corr VALUES come from the GPU (parity-<1e-6); the argmax/tie logic is byte-identical to the host router (same loop order, same strict ``>``, same
    ``bcorr`` init 0.0), so a routing divergence can only arise from a genuine <1e-6 near-tie between two bases - exactly the case the opt-in default guards."""
    K = int(M.shape[1])
    # Heavy-tail verdict is BASIS-INDEPENDENT -> compute ONCE here and reuse for all candidate bases instead
    # of _gpu_evaluate_basis_matrix recomputing the cp.median/percentile reduction per basis (4x redundant).
    if robust_axis:
        _heavy = cp.asnumpy(_gpu_detect_heavy_tail_batched(cp, M))
    else:
        _heavy = np.zeros(K, dtype=bool)
    # corr_by_basis[basis] = (K,) host array of bcorr (max over degrees, degenerate-skipped), init 0.0
    corr_by_basis: dict = {}
    pending: list = []  # (basis, meta, device |corr| vector): every basis is launched before the one read below
    with operand_scope(M):  # the column moments, the centred block and the decile centres of M are taken once for all the bases, not once per basis
        for basis in candidate_bases:
            cand, meta = _gpu_evaluate_basis_matrix(cp, M, [basis] * K, list(degrees), robust_axis=robust_axis, heavy_host=_heavy)
            if cand is not None:
                pending.append((basis, meta, _gpu_batched_abs_corr(cp, cand, y_cont)))
            del cand
    flat = cp.asnumpy(cp.concatenate([cp.asarray(ac_dev, dtype=cp.float64).ravel() for _b, _m, ac_dev in pending])) if pending else np.zeros(0, dtype=np.float64)  # Intentional float64: |corr| statistic
    offset = 0
    for basis in candidate_bases:
        # Intentional float64: accumulator kept f64 (statistic / count sums need full precision)
        corr_by_basis[basis] = np.zeros(K, dtype=np.float64)
    for basis, meta, _ac_dev in pending:
        bcorr = corr_by_basis[basis]
        ac = flat[offset : offset + len(meta)]  # (len(meta),)
        offset += len(meta)
        for j, (ci, _b, _d) in enumerate(meta):
            if ac[j] > bcorr[ci]:
                bcorr[ci] = ac[j]
    chosen: list = []
    # the basis cells run in float arithmetic for float32 values (``acc_dtype``): two bases equal in exact arithmetic (P2 and T2 are both affine in x^2) differ by float noise, so a later basis
    # must beat the best by more than that noise to take it; with double arithmetic the strict comparison of the host stands
    tie = ROUTE_TIE_TOL_FLOAT if np.dtype(_basis_factories().acc_dtype(np.float32)) == np.float32 else 0.0
    for ci in range(K):
        best_corr = -1.0
        best_basis = None
        for basis in candidate_bases:  # candidate_bases order -> first basis wins a tie (host parity)
            bc = float(corr_by_basis[basis][ci])
            if bc > best_corr + (tie if best_basis is not None else 0.0):
                best_corr = bc
                best_basis = basis
        chosen.append(best_basis)
    return chosen
