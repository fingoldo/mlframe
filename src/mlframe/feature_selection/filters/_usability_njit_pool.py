"""Fused njit(parallel) per-pair MI enumeration for the usability-aware retention pool.

The retention path of :func:`build_usability_candidate_pool` (``rank_pairs_by_joint_mi=True``)
enumerates, for each of the top joint-MI pairs, ``|unary|^2 * |binary|`` forms, computing for each
``MI(binary(unary_a(x1), unary_b(x2)); y)``. The original loop Python-dispatches numpy for every
combo's value + quantile-bin + plug-in MI - ~3.5s/pair at n=10000, ~62s of a structured fit.

This module fuses that triple into ONE njit kernel: for each ``(ua_code, ub_code, bn_code)`` combo,
compute the value in nopython (float32 semantics, matching the numpy bin_funcs bit-for-bit), skip if
``std<=1e-9`` (sentinel ``-1.0``), else quantile-bin (MATCHING ``_quantile_bin``'s numpy edges +
searchsorted) and compute the marginal Miller-Madow MI vs ``y_codes`` (MATCHING
``marginal_mi_binned_fixed_y``). The Python caller then ranks by MI, applies the unchanged diversity
filter, and rebuilds recipes only for the kept few - so what is RECOVERED is identical to the
Python loop (verified: per-combo MI matches to ~6e-15, value to 0.0).

CORRECTNESS (the pool replay-VERIFIES every kept recipe with ``np.allclose atol=1e-4`` against the
Python unary): all 17 ``medium`` unaries (identity,neg,abs,sqr,reciproc,sqrt,log,sin,sign,rint,
qubed,invsquared,invqubed,cbrt,invcbrt,invsqrt,exp) and all 6 ``minimal`` binaries (mul,add,sub,div,
max,min) reproduce the numpy path to 0.0 abs diff in float32 (measured over normal/exponential/
heavy-tail/integer-tie operands). ``smart_log``'s data-dependent additive shift is matched exactly by
passing each operand's ``nanmin`` into the kernel (the shift is ``1e-5 - x_min`` when ``x_min<=0``).
If a future preset adds a unary/binary that is NOT in the code tables, the caller falls back to the
Python loop for the WHOLE pool (``njit_op_codes_or_none`` returns None) - correctness first.

THREE kernel versions are kept (``feedback_keep_all_kernel_versions``): a SERIAL njit, a
``parallel=True`` (prange over combos) njit twin, and a cupy GPU twin (``_pair_combo_mi_cupy``, which
vectorises the value+bin+MI across a chunk of combos on device). They are dispatched per-host by
(n_rows, n_combos) via the canonical ``kernel_tuning_cache`` (NO hardcoded threshold -
``feedback_use_kernel_tuning_cache_for_gpu``). CPU njit is the DEFAULT and the FALLBACK: any missing
cupy / global-GPU-off / device error routes back to CPU and the fit is never broken. Force a backend
for testing via ``MLFRAME_USABILITY_POOL_BACKEND=njit|njit_parallel|gpu`` (mirrors ``MLFRAME_MI_BACKEND``).
The GPU per-combo MI is bit-faithful to the CPU kernels to fp64 round-off (~1e-15) - same lerp
quantile edges, same Miller-Madow plug-in MI - so the recovered forms are unchanged.
"""

from __future__ import annotations

import logging
import os

import numpy as np

from pyutilz.performance.kernel_tuning.registry import kernel_tuner
from mlframe.utils.log_throttle import log_throttle
from typing import Union, cast
from collections.abc import Sequence

logger = logging.getLogger(__name__)

# Optional GPU dep. The dispatcher gracefully falls back to the CPU njit kernels when cupy is
# missing / the device errors - the fit is NEVER broken by a GPU problem (correctness first).
try:
    import cupy as _cp

    _CUPY_AVAIL = True
except ImportError:
    _cp = None
    _CUPY_AVAIL = False

from ._numba_utils import (  # noqa: F401 -- kernels hosted in _numba_utils_usability; re-exported so existing imports keep working
    _USABILITY_DEGENERATE_REL_TOL,
    _apply_unary,
    _apply_binary,
    _qbin_into,
    _marginal_mi_njit,
    _pair_combo_mi_njit,
    _pair_combo_mi_njit_parallel,
    _pair_combo_mi_njit_table,
    _pair_combo_mi_njit_table_parallel,
)
from ._usability_njit_pool_codes import (  # noqa: F401  re-export: the op-code tables moved out to keep this module under the size budget
    _NJIT_UNARY_OP_CODES,
    _NJIT_USABILITY_BINARY_OP_CODES,
    njit_binary_codes_or_none,
    njit_unary_codes_or_none,
)
from mlframe.feature_selection.filters._device_sort_safe import device_unique  # thrust aborts the process on a short pool
from mlframe.feature_selection.filters._device_sort_safe import device_argsort, device_sort  # noqa: F401  (thrust aborts the process on a short pool)

# Near-constant when std is within this factor of machine epsilon of the combo's largest |value|.
# Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.


# UNARY-TABLE kernels (``feedback_keep_all_kernel_versions``). The per-combo loop above
# recomputes ``_apply_unary(x1[i], ua)`` and ``_apply_unary(x2[i], ub)`` for EVERY combo - so each
# distinct unary (sin/exp/log/cbrt/... - the transcendental ones are NOT free) is re-evaluated once per
# binary that pairs with it (|binary| times, 6x in the minimal preset). Precomputing the ``nu_tab``
# distinct unary transforms of x1 and x2 ONCE into a ``(nu_tab, n)`` table, then indexing it in the combo
# loop, drops the value step to a single binary op + two table reads per element. The qbin (sort) + MI
# are unchanged, so the per-combo MI is BIT-IDENTICAL (verified max abs diff 0.0 over the medium/minimal
# preset). Measured n=3000, 1734 combos: parallel 107ms -> 76ms (~1.4x). ``nu_tab`` = max op-code+1 so the
# table is indexed directly by the op-code stored in ``ua_arr``/``ub_arr`` (the kernel reads U1[ua_arr[j]]).


# ----------------------------------------------------------------------------------------------
# GPU (cupy) fused kernel - BIT-FAITHFUL to the CPU njit twins.
# ----------------------------------------------------------------------------------------------
# The combo loop is embarrassingly parallel (nc combos x n rows). The cupy path vectorises the
# value computation, the std-sentinel, the quantile-bin and the Miller-Madow marginal MI across a
# CHUNK of combos at once (so a GTX-1050-Ti-class 4GB card never OOMs at n=50000). Bit-faithfulness:
#
#   * value: ``_apply_unary``/``_apply_binary`` are re-expressed in cupy float64 element ops; the
#     binary scrub is the SAME ``np.float32`` round-trip + nan/inf->0 (cupy float32 cast matches
#     numpy's round-half-to-even). smart_log's ``1e-5 - xmin`` shift is passed in identically.
#   * quantile-bin: the SAME np.quantile lerp edges (virtual index ``q*(n-1)``, ``lo+(hi-lo)*frac``),
#     the SAME adjacent-dedup of the sorted-quantile vector, the SAME ``searchsorted(inner, 'right')``.
#     cupy.sort/cupy.searchsorted are bit-identical to numpy for finite float64 (the kernel value is
#     already scrubbed finite). The per-combo bin cardinality ``kx`` is recovered as ``max(code)+1``.
#   * MI: the SAME plug-in entropies (natural log), the SAME Miller-Madow bias
#     ``(kx_occ + k_y - kxy - 1)/(2n)`` and the same clamp-to-0. Joint id = ``xb*k_y + y`` via bincount.
#
# Because every per-combo MI is computed from the identical formula on the identical edges, the
# returned MI array matches the CPU kernel to fp64 round-off (~1e-15), so the RANKING - and hence
# the recovered forms - are unchanged. cupy is NEVER put on ``self`` (the pool is transient); only
# module-level singletons (the tuner spec) persist.

# Per-chunk combo budget so the (chunk x n) float64 working set + sort/bincount temporaries stay well
# inside a 4GB card. ~ chunk*n*8 * (a few buffers); 256*50000*8 = ~100MB per buffer.
_GPU_COMBO_CHUNK = 256


def _gpu_apply_unary(x, code, xmin):
    """cupy double precision vectorised twin of :func:`_apply_unary` over the whole column ``x`` (1-D device
    array). ``code`` is a Python int; ``xmin`` the operand's nanmin (only smart_log uses it). Unknown codes take the ``exp`` branch."""
    op = _GPU_UNARY_OPS.get(code, _GPU_UNARY_OPS[16])
    return op(_cp, x, xmin)


_GPU_UNARY_OPS = {
    0: lambda cp, x, xmin: x,
    1: lambda cp, x, xmin: -x,
    2: lambda cp, x, xmin: cp.abs(x),
    3: lambda cp, x, xmin: x * x,
    4: lambda cp, x, xmin: cp.where(x == 0.0, 1e9, 1.0 / cp.where(x == 0.0, 1.0, x)),
    5: lambda cp, x, xmin: cp.sqrt(cp.abs(x)),
    6: lambda cp, x, xmin: cp.log(x) if xmin > 0.0 else cp.log(x + (1e-5 - xmin)),
    7: lambda cp, x, xmin: cp.sin(x),
    8: lambda cp, x, xmin: cp.where(cp.isnan(x), x, cp.sign(x)),  # NaN stays NaN like np.sign, the njit twins and the stack kernel (cp.sign gave 0)
    9: lambda cp, x, xmin: cp.rint(x),
    10: lambda cp, x, xmin: x * x * x,
    11: lambda cp, x, xmin: cp.where(x == 0.0, 1e9, 1.0 / cp.where(x == 0.0, 1.0, x * x)),
    12: lambda cp, x, xmin: cp.where(x == 0.0, 1e9, 1.0 / cp.where(x == 0.0, 1.0, x * x * x)),
    13: lambda cp, x, xmin: cp.cbrt(x),
    14: lambda cp, x, xmin: cp.where(x == 0.0, 1e9, cp.where(x == 0.0, 1.0, x) ** (-1.0 / 3.0)),
    15: lambda cp, x, xmin: cp.where(x == 0.0, 1e9, cp.where(x == 0.0, 1.0, x) ** (-0.5)),
    16: lambda cp, x, xmin: cp.exp(x),
}


def _gpu_apply_binary(a, b, bn):
    """cupy double precision vectorised twin of :func:`_apply_binary` - including the ``np.float32`` scrub +
    nan/inf->0 at float32 precision - returning a double precision device array of the scrubbed values."""
    cp = _cp
    if bn == 0:  # mul
        v = a * b
    elif bn == 1:  # add
        v = a + b
    elif bn == 2:  # sub
        v = a - b
    elif bn == 3:  # div = _safe_div (1e-9 floor only on exact-zero denom)
        # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
        denom = cp.where(b == 0.0, cp.float64(1e-9), b)
        v = a / denom
    elif bn == 4:  # max = np.maximum (nan-propagating)
        v = cp.maximum(a, b)
    else:  # min = np.minimum (nan-propagating)
        v = cp.minimum(a, b)
    # np.nan_to_num(nan=0, posinf=0, neginf=0) at float32 precision (feature_dtype).
    f = v.astype(cp.float32)
    f = cp.where(cp.isfinite(f), f, cp.float32(0.0))
    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    return f.astype(cp.float64)


def _gpu_quantile_bin_codes(V, qs):
    """Equi-frequency quantile-bin each ROW of ``V`` (shape ``(m, n)``, finite double precision) - BIT-IDENTICAL
    to :func:`_qbin_into` per row. Returns ``(codes (m,n) int64, kx (m,) int64)``. Vectorised over the
    ``m`` combos in the chunk; the searchsorted is done per row (each row has its own edge vector)."""
    cp = _cp
    m, n = V.shape
    srt = device_sort(V, axis=1)  # (m, n) ascending - matches np.sort
    pos = qs * (n - 1)  # virtual indices, (nq,)
    lo = cp.floor(pos).astype(cp.int64)  # (nq,)
    hi = cp.where(lo < n - 1, lo + 1, lo)
    frac = pos - lo
    q = srt[:, lo] + (srt[:, hi] - srt[:, lo]) * frac[None, :]  # (m, nq) lerp edges
    codes = cp.zeros((m, n), dtype=cp.int64)
    kx = cp.ones(m, dtype=cp.int64)
    # Per-combo dedup + searchsorted. nq is tiny (nbins+1, ~11), so the Python loop over rows is the
    # m axis; each row's searchsorted is a fully vectorised cupy call over n.
    for r in range(m):
        qr = q[r]
        # np.unique on an ascending vector == adjacent dedup.
        edges = device_unique(qr)  # ascending, deduped
        me = int(edges.shape[0])
        if me <= 1:
            kx[r] = 1
            continue
        if me == 2:
            codes[r] = (V[r] >= edges[1]).astype(cp.int64)
            kx[r] = 2
            continue
        inner = edges[1 : me - 1]
        cr = cp.searchsorted(inner, V[r], side="right")  # 0..ni
        codes[r] = cr
        kx[r] = int(cr.max()) + 1
    return codes, kx


_MARGINAL_MI_CELLS = 1 << 25  # joint cells (rows x Kx x ky) one block of ``_gpu_marginal_mi`` counts at once (int64: 256 MB)


def _gpu_marginal_mi(codes, kx, y_codes, h_y, k_y, n):
    """Vectorised Miller-Madow marginal MI for each ROW of ``codes`` (shape ``(m, n)`` dense 0..kx[r]-1)
    vs the shared ``y_codes`` (dense 0..k_y-1). Same plug-in entropies (natural log), same bias
    ``(kx_occ + k_y - kxy - 1)/(2n)``, same clamp as :func:`_marginal_mi_njit`, up to the order of the entropy sums (~1e-15).
    Returns (m,) MI.

    The rows are counted together: one ``bincount`` over ``row * Kx * k_y + code * k_y + y`` gives every row's joint table, the marginals are its sum over y, and the entropies and
    occupancies are reductions over the table axes, so a block of rows costs about a dozen launches instead of about fifteen per row."""
    cp = _cp
    m = int(codes.shape[0])
    invn = 1.0 / n
    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    out = cp.empty(m, dtype=cp.float64)
    if m == 0:
        return out
    k_x = max(1, int(cp.max(kx).item()) if hasattr(kx, "get") else int(np.max(kx)))
    rows = max(1, _MARGINAL_MI_CELLS // max(1, k_x * int(k_y)))
    y64 = y_codes.astype(cp.int64, copy=False)
    for r0 in range(0, m, rows):
        r1 = min(m, r0 + rows)
        mb = r1 - r0
        flat = (cp.arange(mb, dtype=cp.int64)[:, None] * (k_x * int(k_y))) + codes[r0:r1].astype(cp.int64, copy=False) * int(k_y) + y64[None, :]
        # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
        cj = cp.bincount(flat.ravel(), minlength=mb * k_x * int(k_y)).astype(cp.float64).reshape(mb, k_x, int(k_y))
        cx = cj.sum(axis=2)
        pj = cj * invn
        px = cx * invn
        hxy = -cp.where(cj > 0, pj * cp.log(cp.where(cj > 0, pj, 1.0)), 0.0).sum(axis=(1, 2))
        hx = -cp.where(cx > 0, px * cp.log(cp.where(cx > 0, px, 1.0)), 0.0).sum(axis=1)
        kx_occ = (cx > 0).sum(axis=1)
        kxy = (cj > 0).sum(axis=(1, 2))
        mi = hx + h_y - hxy + (kx_occ + int(k_y) - kxy - 1) / (2.0 * n)  # Miller-Madow: the negative of the plug-in bias, so it is added
        out[r0:r1] = cp.where(mi > 0.0, mi, 0.0)
    return out


_GPU_BATCH_BYTES = 768 * 1024 * 1024  # ceiling of the (n, m) candidate block of one batch; the width is also bounded by a quarter of the pool's room (it is sorted, so ~3 copies are live)


def _pair_combo_mi_cupy(x1, x2, y_codes, h_y, k_y, qs, ua_arr, ub_arr, bn_arr, xmin_a, xmin_b):
    """cupy GPU twin of :func:`_pair_combo_mi_njit`, batched: per-combo MI (or -1.0 std-sentinel) for ``m`` combos at once.

    The per-combo twin (:func:`_pair_combo_mi_cupy_loop`) spent ~4 ms per combo on ~15 launches and several host syncs, so it
    lost to the CPU at every size. Here the unary transforms are computed once, the candidates are built per binary op as whole
    column blocks, the quantile edges come from ONE column sort, and the fused bin + Miller-Madow kernel scores every column.
    Raises on any cupy/device error so the dispatcher falls back to CPU."""
    from ._fe_batched_mi import binned_mm_mi_from_values_gpu

    cp = _cp
    nc = int(ua_arr.shape[0])
    n = int(x1.shape[0])
    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    out = np.empty(nc, dtype=np.float64)
    if nc == 0:
        return out
    nq = len(qs)
    d_y = cp.asarray(y_codes, dtype=cp.int64)
    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    pos = np.asarray(qs, dtype=np.float64) * (n - 1)
    lo_h = np.floor(pos).astype(np.int64)
    hi_h = np.where(lo_h < n - 1, lo_h + 1, lo_h)
    lo, hi = cp.asarray(lo_h), cp.asarray(hi_h)
    frac = cp.asarray(pos - lo_h)[:, None]

    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    d_x1 = cp.asarray(x1, dtype=cp.float64)
    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    d_x2 = cp.asarray(x2, dtype=cp.float64)
    ua_distinct = sorted(set(ua_arr.tolist()))
    ub_distinct = sorted(set(ub_arr.tolist()))
    U1 = cp.stack([_gpu_apply_unary(d_x1, c, xmin_a) for c in ua_distinct], axis=1)  # (n, nu1)
    U2 = cp.stack([_gpu_apply_unary(d_x2, c, xmin_b) for c in ub_distinct], axis=1)  # (n, nu2)
    ia = np.searchsorted(ua_distinct, ua_arr)
    ib = np.searchsorted(ub_distinct, ub_arr)
    from ._fe_gpu_vram import pool_column_block

    cap_columns = max(1, min(nc, _GPU_BATCH_BYTES // (8 * n)))
    # columns per batch from what the pool can hand out now (about three float64 copies of the block are live while it is sorted), at most the ceiling above
    batch = pool_column_block(cp, n, bytes_per_column_row=3 * 8, budget_fraction=0.25, min_block=1, fallback=cap_columns, what="usability pair-combo candidate block", max_block=cap_columns)
    for start in range(0, nc, batch):
        stop = min(start + batch, nc)
        m = stop - start
        # The batch width above follows the pool's room at the start of the call; a pool that tightens during the call (the resident-operand cache growing) would fail the SAME doomed (n, m) allocation on
        # every remaining batch of every remaining pair with the same OutOfMemoryError (the GPU11-13/14 pattern); this check raises once so the caller's own try/except routes the rest of this pair to the CPU.
        from ._fe_gpu_vram import fe_gpu_has_vram_cushion

        if not fe_gpu_has_vram_cushion(n * m * 8):
            raise RuntimeError("GPU VRAM cushion refused for the pair-combo candidate block; CPU fallback")
        # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
        V = cp.empty((n, m), dtype=cp.float64)
        for bn in np.unique(bn_arr[start:stop]):
            sel = np.nonzero(bn_arr[start:stop] == bn)[0]
            V[:, cp.asarray(sel)] = _gpu_apply_binary(U1[:, cp.asarray(ia[start:stop][sel])], U2[:, cp.asarray(ib[start:stop][sel])], int(bn))
        var = V.var(axis=0)
        vmax, vmin = V.max(axis=0), V.min(axis=0)
        live = (var > 1e-18) & (vmax > vmin)
        srt = device_sort(V, axis=0)
        q = srt[lo, :] + (srt[hi, :] - srt[lo, :]) * frac  # (nq, m) lerp edges
        del srt
        mi = binned_mm_mi_from_values_gpu(V, q[1 : nq - 1], d_y, nq - 1, int(k_y), float(h_y), int(k_y), codes_trusted=True, return_device=True)
        if mi is None:  # (nbins * k_y) shared tile does not fit: let the dispatcher route to CPU
            raise RuntimeError("fused Miller-Madow kernel cannot hold this target cardinality")
        # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
        out[start:stop] = cp.asnumpy(cp.where(live, mi, cp.float64(-1.0)))
    return out


def _pair_combo_mi_cupy_loop(x1, x2, y_codes, h_y, k_y, qs, ua_arr, ub_arr, bn_arr, xmin_a, xmin_b):
    """Per-combo cupy twin of :func:`_pair_combo_mi_njit` - per-combo MI (or -1.0 std-sentinel), BIT-FAITHFUL
    to the CPU kernels (see the section docstring). Precomputes the ``nu`` distinct unary transforms of
    each operand ONCE on device, then processes combos in chunks. Raises on any cupy/device error so the
    dispatcher can fall back to CPU (the fit is never broken by a GPU problem)."""
    cp = _cp
    nc = int(ua_arr.shape[0])
    n = int(x1.shape[0])
    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    out = np.empty(nc, dtype=np.float64)
    if nc == 0:
        return out

    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    d_x1 = cp.asarray(x1, dtype=cp.float64)
    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    d_x2 = cp.asarray(x2, dtype=cp.float64)
    d_y = cp.asarray(y_codes, dtype=cp.int64)
    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    d_qs = cp.asarray(qs, dtype=cp.float64)

    # Precompute the DISTINCT unary transforms appearing in ua_arr / ub_arr (reused across combos).
    ua_codes = ua_arr.tolist()
    ub_codes = ub_arr.tolist()
    bn_codes = bn_arr.tolist()
    ua_cache: dict = {}
    ub_cache: dict = {}
    for c in set(ua_codes):
        ua_cache[c] = _gpu_apply_unary(d_x1, c, xmin_a)
    for c in set(ub_codes):
        ub_cache[c] = _gpu_apply_unary(d_x2, c, xmin_b)

    for start in range(0, nc, _GPU_COMBO_CHUNK):
        stop = min(start + _GPU_COMBO_CHUNK, nc)
        m = stop - start
        # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
        V = cp.empty((m, n), dtype=cp.float64)
        for r in range(m):
            j = start + r
            a = ua_cache[ua_codes[j]]
            b = ub_cache[ub_codes[j]]
            V[r] = _gpu_apply_binary(a, b, bn_codes[j])
        # std<=1e-9 sentinel. Centred, and with an exact constant test alongside it: the raw-power-sum form
        # ``(V*V).mean - mean*mean`` has a cancellation noise floor of ~eps * mean^2, far above this 1e-18 gate
        # at any realistic scale, so the gate was reading noise and silently rejecting informative combos about
        # half the time. See the njit twins above.
        var = V.var(axis=1)
        live = (var > 1e-18) & (V.max(axis=1) > V.min(axis=1))
        codes, kx = _gpu_quantile_bin_codes(V, d_qs)
        mi = _gpu_marginal_mi(codes, kx, d_y, h_y, k_y, n)
        # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
        mi = cp.where(live, mi, cp.float64(-1.0))
        out[start:stop] = cp.asnumpy(mi)
    return out


# ----------------------------------------------------------------------------------------------
# Per-host backend crossover (serial njit / parallel njit / GPU cupy), resolved via the canonical
# kernel_tuning_cache - NO hardcoded threshold (feedback_use_kernel_tuning_cache_for_gpu /
# feedback_fastest_default_with_dispatch). All three kernels are bit-faithful so the sweep just
# picks the FASTEST EQUIVALENT per (n_rows, n_combos) cell. CPU njit is the DEFAULT + FALLBACK: any
# cupy import / device error routes back to CPU, the fit is never broken.
#
# On a GTX 1050 Ti (cc 6.1, the dev box) prior fused MI kernels were HW-BOUND (no win vs CPU); the
# tuner is expected to keep this kernel on CPU here. The GPU path is the deliverable that wins on
# large-n / stronger cards - the tuner measures and routes, we hardcode nothing.
# ----------------------------------------------------------------------------------------------
_USABILITY_SWEEP_COMBOS = [64, 289, 578, 1156, 1734]  # ~ |unary|^2*|binary| neighbourhood (17^2*{...})
_USABILITY_SWEEP_ROWS = [2_000, 10_000, 50_000]  # n_rows axis: GPU H2D/launch overhead amortises with n
_USABILITY_SALT = 3  # bumped: the cupy twin is batched (was per-combo launches), so stored crossovers are stale


def _make_usability_inputs(dims: dict):
    """An (n_rows x 2) operand pair + (n_combos) op-code arrays mirroring the kernel's call shape so
    the sweep measures the serial/parallel/gpu crossover on the real signature."""
    rng = np.random.default_rng(0)
    n_rows = int(dims.get("n_rows", 10_000))
    nc = int(dims["n_combos"])
    x1 = np.ascontiguousarray(rng.standard_normal(n_rows))
    x2 = np.ascontiguousarray(rng.exponential(1.2, n_rows))
    y = x1 * x1 / (x2 + 0.5) + 0.1 * rng.standard_normal(n_rows)
    # crude 10-bin codes for y
    edges = np.quantile(y, np.linspace(0.0, 1.0, 11))
    y_codes = np.searchsorted(np.unique(edges)[1:-1], y, side="right").astype(np.int64)
    k_y = int(y_codes.max()) + 1
    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    cy = np.bincount(y_codes).astype(np.float64) / n_rows
    h_y = float(-(cy[cy > 0] * np.log(cy[cy > 0])).sum())
    qs = np.linspace(0.0, 1.0, 11)
    ua = (rng.integers(0, 17, size=nc)).astype(np.int64)
    ub = (rng.integers(0, 17, size=nc)).astype(np.int64)
    bn = (rng.integers(0, 6, size=nc)).astype(np.int64)
    return (x1, x2, y_codes, h_y, k_y, qs, ua, ub, bn, float(x1.min()), float(x2.min()))


def _run_usability_sweep() -> list:
    """Runs the serial/parallel/gpu crossover sweep over the configured (n_rows, n_combos) grid, checking each
    variant's output against the serial reference within the loosened GPU-reassociation tolerance."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    variants = {
        "serial": lambda *a: _pair_combo_mi_njit(*a),
        "parallel": lambda *a: _pair_combo_mi_njit_parallel(*a),
    }
    if _CUPY_AVAIL:
        variants["gpu"] = lambda *a: _pair_combo_mi_cupy(*a)
    # GPU sort/bincount/log reassociate at the last bit -> the per-combo MI agrees with the CPU njit
    # to fp64 round-off, not bit-for-bit. The retention ranking only needs the ORDER preserved, so a
    # loosened equiv tol on the GPU cell is the documented deviation (see the GPU section docstring).
    return cast(
        list,
        sweep_backend_grid(
            variants,
            {"n_rows": list(_USABILITY_SWEEP_ROWS), "n_combos": list(_USABILITY_SWEEP_COMBOS)},
            _make_usability_inputs,
            reference="serial",
            repeats=3,
            equiv_rtol=1e-6,
            equiv_atol=1e-9,
        ),
    )


def _usability_fallback_choice(n_rows: int, n_combos: int) -> str:
    """Pre-sweep heuristic (the spec's dynamic fallback callable): parallel njit above a conservative
    combo count where the prange fork-join overhead is amortised by the per-combo work. NEVER defaults
    to GPU - the GPU path only fires once the per-host tuner has MEASURED it faster (on the dev GTX
    1050 Ti it is HW-bound, so the measured choice stays CPU)."""
    return "parallel" if int(n_combos) >= 64 else "serial"


_USABILITY_PARALLELISM_SPEC = kernel_tuner(
    kernel_name="usability_pool_kernel_parallelism",
    variant_fns=(_pair_combo_mi_njit, _pair_combo_mi_njit_parallel),  # CPU bodies; GPU covered by salt
    tuner=_run_usability_sweep,
    axes={"n_rows": list(_USABILITY_SWEEP_ROWS), "n_combos": list(_USABILITY_SWEEP_COMBOS)},
    fallback=_usability_fallback_choice,
    gpu_capable=True,
    salt=_USABILITY_SALT,
    cli_label="usability_pool_kernel_parallelism",
)


def _usability_backend_choice(n_rows: int, n_combos: int, *, operands: object = None) -> str:
    """Per-host backend ('serial'/'parallel'/'gpu') for this (n_rows, n_combos) via the spec's
    choose(). Env override ``MLFRAME_USABILITY_POOL_BACKEND`` (njit|njit_parallel|gpu) forces a
    backend for testing (mirrors ``MLFRAME_MI_BACKEND``). The GPU choice is gated downstream on live
    cupy + the global GPU off-switch; on any failure the caller falls back to CPU."""
    forced = os.environ.get("MLFRAME_USABILITY_POOL_BACKEND", "").strip().lower()
    if forced == "njit":
        return "serial"
    if forced == "njit_parallel":
        return "parallel"
    if forced == "gpu":
        return "gpu"
    try:
        return str(_USABILITY_PARALLELISM_SPEC.choose(**({"operands": operands} if operands is not None else {}), n_rows=int(n_rows), n_combos=int(n_combos)))
    except Exception as e:
        log_throttle(logger, "_usability_njit_pool.choose", logging.WARNING, "kernel_tuning_cache choose() failed, using the size-based fallback: %s", e)
        return _usability_fallback_choice(int(n_rows), int(n_combos))


def score_pair_combos(
    x1: np.ndarray,
    x2: np.ndarray,
    y_codes: np.ndarray,
    y_terms: tuple[np.ndarray, float, int],
    nbins: int,
    ua_codes: Union[Sequence[int], np.ndarray],
    ub_codes: Union[Sequence[int], np.ndarray],
    bn_codes: Union[Sequence[int], np.ndarray],
) -> np.ndarray:
    """Score every ``(ua, ub, bn)`` combo for a pair, returning the per-combo MI array (sentinel -1.0
    for an ``std<=1e-9`` value). ``ua_codes``/``ub_codes`` are the per-unary op-codes (in preset order),
    ``bn_codes`` the per-binary op-codes; this enumerates the full ``ua x ub x bn`` product in the
    SAME iteration order as the Python loop (``for ua: for ub: for bn``) so the returned index maps
    1:1 to the Python enumeration. ``y_terms`` is ``(y_i, h_y, k_y)`` from ``precompute_marginal_y_terms``."""
    _, h_y, k_y = y_terms
    nu = len(ua_codes)
    nb = len(bn_codes)
    # Vectorized cartesian-product build (was a Python triple `for ia: for ib: for ibn` loop writing one
    # scalar at a time): the SAME (ia, ib, ibn) enumeration order falls out of repeat/tile directly --
    # ua cycles slowest (each value repeated nu*nb times), ub cycles at the middle rate (each value
    # repeated nb times, the whole pattern tiled nu times), bn cycles fastest (tiled nu*nu times).
    # Bit-identical to the loop (verified via direct array-equality across nu/nb combinations), 6-24x
    # faster at this function's realistic combo-grid sizes (nc in the hundreds-to-low-thousands) --
    # no njit needed here, plain vectorized numpy already beats the per-scalar Python loop by a wide
    # margin at this size.
    ua_codes_arr = np.asarray(ua_codes, dtype=np.int64)
    ub_codes_arr = np.asarray(ub_codes, dtype=np.int64)
    bn_codes_arr = np.asarray(bn_codes, dtype=np.int64)
    ua_arr = np.repeat(ua_codes_arr, nu * nb)
    ub_arr = np.tile(np.repeat(ub_codes_arr, nb), nu)
    bn_arr = np.tile(bn_codes_arr, nu * nu)
    nc = ua_arr.shape[0]
    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    x1 = np.ascontiguousarray(x1, dtype=np.float64)
    # Intentional float64: njit/CUDA kernel dtype contract (signatures and device buffers are float64 by design); kernel refactor deferred.
    x2 = np.ascontiguousarray(x2, dtype=np.float64)
    y_codes = np.ascontiguousarray(y_codes, dtype=np.int64)
    qs = np.linspace(0.0, 1.0, int(nbins) + 1)
    xmin_a = float(np.nanmin(x1)) if x1.size else 0.0
    xmin_b = float(np.nanmin(x2)) if x2.size else 0.0
    n_rows = int(x1.shape[0])
    args = (x1, x2, y_codes, float(h_y), int(k_y), qs, ua_arr, ub_arr, bn_arr, xmin_a, xmin_b)

    # bench-attempt-rejected (2026-06-23, GTX 1050 Ti, F2 100k MRMR wall /loop): forcing this pair-combo
    # MI table to the GPU twin (MLFRAME_USABILITY_POOL_BACKEND=gpu) is a 3x LOSS end-to-end - F2 100k wall
    # 34.8s -> 102.5s (selection byte-identical, recipe hash 962a4c7b). The per-PAIR invocation enumerates a
    # small ua x ub x bn combo grid, so the GPU sees many tiny launches + per-pair H2D that swamp the
    # _pair_combo_mi_njit_table_parallel CPU kernel (cProfile tottime 0.97s, 10 calls). KTC correctly routes
    # this shape to "parallel" (CPU); the GPU path only pays off at large n_combos batched across pairs.
    # iter16 re-confirmed: the genuine resident fix is to batch EVERY pair's candidate columns
    # into ONE resident (n, K) matrix scored by the resident plug-in MI (the iter15 best_existing_op_mi_resident
    # pattern), NOT per-pair. That requires restructuring the per-pair retention loop + its lazy-recompute
    # diversity filter (_usability_aware_selection.py:230) which is tightly coupled to per-pair iteration - a
    # large refactor whose payoff is sub-crossover on this card (small per-pair k). Deferred to a quiet machine
    # / capable GPU; the resident-GPU win this iter went to the maxT permutation-null floor (a single batched
    # workload, no caller refactor) - see _permutation_null_resident.py (1.17-1.64x, bit-identical floor).
    choice = _usability_backend_choice(n_rows, nc)
    if choice == "gpu":
        # GPU path - gated on live cupy + the global GPU off-switch (MLFRAME_DISABLE_GPU /
        # CUDA_VISIBLE_DEVICES=""). Any cupy/device error falls back to the CPU kernel: the fit is
        # NEVER broken by a GPU problem (correctness first).
        from ._gpu_policy import gpu_globally_disabled

        if _CUPY_AVAIL and not gpu_globally_disabled():
            try:
                return cast(np.ndarray, _pair_combo_mi_cupy(*args))
            except Exception as e:  # nosec B110 - optional/best-effort path, rationale documented
                log_throttle(logger, "_usability_njit_pool.pair_combo_mi_cupy", logging.WARNING, "_pair_combo_mi_cupy failed (n_rows=%d, n_combos=%d), falling through to CPU: %s", n_rows, nc, e)
                try:
                    import cupy as _cp

                    if isinstance(e, _cp.cuda.memory.OutOfMemoryError):
                        from ._fe_gpu_vram import note_gpu_oom

                        note_gpu_oom()  # a real device OOM here (the cushion refusal above raises RuntimeError, not this) arms the shared cooldown for other callers.
                except Exception:  # nosec B110 - best-effort cooldown note, never let it mask the original failure
                    logger.debug("GPU out-of-memory cooldown note failed", exc_info=True)
        # cupy missing / disabled / device error -> CPU. Re-resolve serial-vs-parallel for the CPU twin.
        choice = _usability_fallback_choice(n_rows, nc)

    # CPU path: use the UNARY-TABLE kernels (precompute each operand's distinct unary transforms once;
    # bit-identical to the recompute-per-combo twins, ~1.4x faster). ``nu_tab`` = highest
    # op-code present + 1 so the table is indexed directly by the op-codes in ua_arr/ub_arr. The
    # recompute-per-combo originals (_pair_combo_mi_njit[_parallel]) are kept as the tuner's measured
    # CPU bodies + an instant rollback (feedback_keep_all_kernel_versions).
    nu_tab = int(max(int(ua_arr.max()), int(ub_arr.max())) + 1) if nc else 1
    table_kernel = _pair_combo_mi_njit_table_parallel if choice == "parallel" else _pair_combo_mi_njit_table
    return cast(np.ndarray, table_kernel(*args, nu_tab))
