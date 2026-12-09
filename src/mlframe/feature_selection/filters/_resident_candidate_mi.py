"""MANDATE-2: resident GPU candidate-GENERATION + MI for the host-numpy FE-gate MI path.

The #1 mlframe CPU-compute kernel in the F2 MRMR fit is ``_plugin_mi_classif_batch_njit`` (cProfile tottime
~2.94s of a 34.7s warm F2 100k fit, 157 calls), reached via ``_orth_mi_backends._mi_classif_batch`` from the
conditional-gate FE (``best_existing_op_mi`` / ``_gate_grid_mi``), the pairwise-modular FE, and the unified
FE gate. Its candidate matrices are built on the HOST with numpy (``u*v``, ``u-v``, ``u/(|v|+eps)``, ``u+v``,
``column_stack``, ``stack.max/min/sum``) - the candidates were NEVER on the GPU, so unlike the FE-PAIR MI path
(already end-to-end resident) there was no device handoff to extend. This module ports that candidate
GENERATION to cupy and feeds the ALREADY-RESIDENT plug-in MI (``_plugin_mi_classif_batch_cuda_resident`` in
``_hermite_fe_mi``) with NO host round-trip - the candidate columns are built, binned, and MI-scored entirely
on the device.

PER-OP COVERAGE: every operator ``best_existing_op_mi`` uses has a bit-identical cupy twin -
``u*v`` / ``u-v`` / ``u+v`` / ``u/(|v|+eps)`` (elementwise, IEEE-identical to numpy), and the
``stack.max/min/sum(axis=1)`` row reductions (cupy reductions match numpy to fp64 round-off). There is NO
scipy.special / transcendental op in this path, so the WHOLE candidate set ports; a future op with no
bit-identical GPU twin would stay on the per-op CPU fallback.

GATE: this resident path engages ONLY where a per-host KTC crossover (sibling ``_resident_candidate_mi_ktc``,
keyed on (n, k)) has MEASURED it faster than the host njit batch-MI. On the dev GTX 1050 Ti the F2 calls are
overwhelmingly sub-crossover (k<=18 dominate; the resident GPU MI crossover is ~k>=100 @ n=100k), so the gate
keeps small-k on CPU here (correct) and selects the resident path for large-k / stronger GPUs / larger p.

EQUIVALENCE: the resident MI uses percentile-edge equi-frequency binning (vs the njit rank-based binning),
selection-equivalent (not bit-identical at ties) - the SAME approved trade the FE-PAIR resident path already
ships (Spearman 1.0, argmax match; MRMR selection-equivalence tests pass). On a no-cupy / CPU-only host the
gate returns ``None`` and the caller stays on the exact njit path - byte-for-byte unchanged.
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Optional
from collections.abc import Sequence

import numpy as np
from mlframe.utils.array_shape import length_of

from pyutilz.performance.gpu_hw_launch import block_size_for

from mlframe.utils.log_throttle import log_throttle

from mlframe.feature_selection.filters._fe_gpu_batch._devices import assert_kernel_buffers, crit_float_dtype
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)


_BUILD_OPCANDS_SRC = r"""
extern "C" __global__
void build_op_cands(const {REAL}* __restrict__ M, const int* __restrict__ pi, const int* __restrict__ pj,
                    const long long n, const int m, const int npairs, const int has_sum,
                    const int k, {REAL}* __restrict__ out) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = n * (long long)k;
    if (t >= total) return;
    int c = (int)(t % (long long)k);
    long long row = t / (long long)k;
    const {REAL}* Mr = M + row * (long long)m;
    double val;
    if (c < m) {
        val = Mr[c];                                   // raw column
    } else if (c < m + 4 * npairs) {
        int q = c - m; int p = q >> 2; int o = q & 3;
        double u = Mr[pi[p]], v = Mr[pj[p]];
        val = o == 0 ? u * v : (o == 1 ? u - v : (o == 2 ? u / (fabs(v) < 1e-6 ? copysign(1e-6, v) : v) : u + v));
    } else {
        int r = c - m - 4 * npairs;
        if (r <= 1) {                                  // row max / min over the m operands
            double acc = Mr[0];
            for (int q = 1; q < m; ++q) { double w = Mr[q]; acc = isnan(acc) ? acc : (isnan(w) ? w : ((r == 0) ? (w > acc ? w : acc) : (w < acc ? w : acc))); }
            val = acc;
        } else {                                        // row sum (has_sum)
            double acc = 0.0;
            for (int q = 0; q < m; ++q) acc += Mr[q];
            val = acc;
        }
    }
    out[row * (long long)k + c] = val;
}
"""
_BUILD_OPCANDS_KERNEL = None

# Column-major twin of build_op_cands: operand columns come in as the (m, n) stack of the resident columns and the candidates go out as a (k, n) block, so a consumer that edge-selects
# and scores column by column (the plug-in MI) reads contiguous memory and nothing is transposed. Consecutive threads own consecutive rows of one candidate, so the operand reads
# and the store are both coalesced. Every value is the same expression on the same operands as the row-major kernel.
_BUILD_OPCANDS_CM_SRC = r"""
extern "C" __global__
void build_op_cands_cm(const {REAL}* __restrict__ M, const int* __restrict__ pi, const int* __restrict__ pj,
                       const long long n, const int m, const int npairs, const int has_sum,
                       const int k, {REAL}* __restrict__ out) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = n * (long long)k;
    if (t >= total) return;
    long long row = t % n;
    int c = (int)(t / n);
    double val;
    if (c < m) {
        val = M[(long long)c * n + row];                                   // raw column
    } else if (c < m + 4 * npairs) {
        int q = c - m; int p = q >> 2; int o = q & 3;
        double u = M[(long long)pi[p] * n + row], v = M[(long long)pj[p] * n + row];
        val = o == 0 ? u * v : (o == 1 ? u - v : (o == 2 ? u / (fabs(v) < 1e-6 ? copysign(1e-6, v) : v) : u + v));
    } else {
        int r = c - m - 4 * npairs;
        if (r <= 1) {                                                      // row max / min over the m operands
            double acc = M[row];
            for (int q = 1; q < m; ++q) { double w = M[(long long)q * n + row]; acc = isnan(acc) ? acc : (isnan(w) ? w : ((r == 0) ? (w > acc ? w : acc) : (w < acc ? w : acc))); }
            val = acc;
        } else {                                                           // row sum (has_sum)
            double acc = 0.0;
            for (int q = 0; q < m; ++q) acc += M[(long long)q * n + row];
            val = acc;
        }
    }
    out[(long long)c * n + row] = val;
}
"""
_BUILD_OPCANDS_CM_KERNELS: dict = {}
_BUILD_OPCANDS_CM_KERNELS_LOCK = threading.Lock()


def _pair_index_arrays_upload(cp, pairs: list):
    """Device int32 first/second operand indices of ``pairs``; a single zero entry stands in for an empty list so the kernel still gets valid pointers."""
    idx = np.asarray(pairs, dtype=np.int32).reshape(-1, 2) if pairs else np.zeros((1, 2), dtype=np.int32)
    return cp.asarray(np.ascontiguousarray(idx[:, 0])), cp.asarray(np.ascontiguousarray(idx[:, 1]))


_PAIR_INDEX_CACHE: dict = {}
_PAIR_INDEX_LOCK = threading.Lock()
_PAIR_INDEX_CACHE_MAX = 64


def _pair_index_arrays(cp, pairs: list):
    """:func:`_pair_index_arrays_upload` memoized per (device, pairs): the pairs depend only on the operand count, so a fit asks for the same two tiny arrays hundreds of times (two host-to-device uploads each);
    the kernels only read them."""
    key = (int(cp.cuda.Device().id), tuple(tuple(p) for p in pairs))
    with _PAIR_INDEX_LOCK:
        got = _PAIR_INDEX_CACHE.get(key)
    if got is None:
        got = _pair_index_arrays_upload(cp, pairs)
        with _PAIR_INDEX_LOCK:
            if len(_PAIR_INDEX_CACHE) >= _PAIR_INDEX_CACHE_MAX:
                _PAIR_INDEX_CACHE.clear()
            _PAIR_INDEX_CACHE[key] = got
    return got


def _get_build_opcands_cm_kernel(cp, real_t: str = "double"):
    """Lazily compile and cache the column-major ``build_op_cands_cm`` RawKernel for the buffer element type ``real_t`` (``"float"`` or ``"double"``)."""
    with _BUILD_OPCANDS_CM_KERNELS_LOCK:
        ker = _BUILD_OPCANDS_CM_KERNELS.get(real_t)
        if ker is None:
            ker = cp.RawKernel(_BUILD_OPCANDS_CM_SRC.replace("{REAL}", real_t), "build_op_cands_cm")
            _BUILD_OPCANDS_CM_KERNELS[real_t] = ker
    return ker


_BUILD_OPCANDS_SETS_SRC = r"""
extern "C" __global__
void build_op_cands_sets(const {REAL}* __restrict__ M, const int* __restrict__ pi, const int* __restrict__ pj,
                         const long long n, const int m, const int npairs, const int has_sum,
                         const int k, const int S, {REAL}* __restrict__ out) {
    // S sets of m operands each (M is (S*m, n), set s starts at row s*m); out is (S*k, n): the same candidate rows as the per-set kernel, set by set
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long per_set = n * (long long)k;
    if (t >= per_set * (long long)S) return;
    int s = (int)(t / per_set);
    long long rem = t - (long long)s * per_set;
    long long row = rem % n;
    int c = (int)(rem / n);
    const {REAL}* Ms = M + (long long)s * m * n;
    double val;
    if (c < m) {
        val = Ms[(long long)c * n + row];
    } else if (c < m + 4 * npairs) {
        int q = c - m; int p = q >> 2; int o = q & 3;
        double u = Ms[(long long)pi[p] * n + row], v = Ms[(long long)pj[p] * n + row];
        val = o == 0 ? u * v : (o == 1 ? u - v : (o == 2 ? u / (fabs(v) < 1e-6 ? copysign(1e-6, v) : v) : u + v));
    } else {
        int r = c - m - 4 * npairs;
        if (r <= 1) {
            double acc = Ms[row];
            for (int q = 1; q < m; ++q) { double w = Ms[(long long)q * n + row]; acc = isnan(acc) ? acc : (isnan(w) ? w : ((r == 0) ? (w > acc ? w : acc) : (w < acc ? w : acc))); }
            val = acc;
        } else {
            double acc = 0.0;
            for (int q = 0; q < m; ++q) acc += Ms[(long long)q * n + row];
            val = acc;
        }
    }
    out[(long long)s * k * n + (long long)c * n + row] = val;
}
"""

_BUILD_OPCANDS_SETS_KERNELS: dict = {}
_BUILD_OPCANDS_SETS_LOCK = threading.Lock()


def _get_build_opcands_sets_kernel(cp, real_t: str = "double"):
    """Lazily compile and cache the set-batched ``build_op_cands_sets`` RawKernel for the buffer element type ``real_t`` (``"float"`` or ``"double"``)."""
    with _BUILD_OPCANDS_SETS_LOCK:
        ker = _BUILD_OPCANDS_SETS_KERNELS.get(real_t)
        if ker is None:
            ker = cp.RawKernel(_BUILD_OPCANDS_SETS_SRC.replace("{REAL}", real_t), "build_op_cands_sets")
            _BUILD_OPCANDS_SETS_KERNELS[real_t] = ker
    return ker


def _build_op_cands_block_cm(cp, sets: list, spans: list, total: int, out_dtype):
    """The ``(total, n)`` candidate block of many operand sets in one launch per operand count: the sets of one arity are stacked and built by one
    set-batched kernel, and their rows are written to their spans of the block with one row scatter. Same values as one
    :func:`_build_best_existing_op_candidates_gpu_cm` per set (the same arithmetic per candidate)."""
    n = int(sets[0][0].shape[0])
    mat = cp.empty((total, n), dtype=out_dtype)
    by_arity: dict = {}
    for si, cols in enumerate(sets):
        by_arity.setdefault(len(cols), []).append(si)
    _real = "float" if out_dtype == cp.float32 else "double"
    ker = _get_build_opcands_sets_kernel(cp, _real)
    for m, members in by_arity.items():
        pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
        npairs = len(pairs)
        has_sum = 1 if m >= 3 else 0
        k = m + 4 * npairs + 2 + has_sum
        S = len(members)
        M = cp.ascontiguousarray(cp.stack([c for si in members for c in sets[si]], axis=0).astype(out_dtype, copy=False))  # (S*m, n)
        pi, pj = _pair_index_arrays(cp, pairs)
        out = cp.empty((S * k, n), dtype=out_dtype)
        work = S * n * k
        threads = block_size_for(ker, work_items=work)
        ker(((work + threads - 1) // threads,), (threads,), (M, pi, pj, np.int64(n), np.int32(m), np.int32(npairs), np.int32(has_sum), np.int32(k), np.int32(S), out))
        rows = np.concatenate([np.arange(spans[si][0], spans[si][1]) for si in members])
        mat[cp.asarray(rows)] = out
    return mat


def _build_best_existing_op_candidates_gpu_cm(cols_arr_gpu: list, cp, out_dtype=None, out=None):
    """:func:`_build_best_existing_op_candidates_gpu` as a ``(k, n)`` column-major block (candidate ``c`` is row ``c``; same columns in the same order, same values).

    ``out_dtype=float32`` stores each value rounded to float32 (what casting the finished double block gives), saving the cast pass and the double-width buffer.
    ``out``: a contiguous ``(k, n)`` device slice of the buffer's element type to fill in place (the many-set caller hands row slices of one joined block, so no concatenate copy follows)."""
    m = len(cols_arr_gpu)
    buf_t = crit_float_dtype() if out_dtype is None else out_dtype
    try:
        n = int(cols_arr_gpu[0].shape[0])
        M = cp.ascontiguousarray(cp.stack(cols_arr_gpu, axis=0).astype(buf_t, copy=False))  # (m, n)
        pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
        npairs = len(pairs)
        has_sum = 1 if m >= 3 else 0
        k = m + 4 * npairs + 2 + has_sum
        pi, pj = _pair_index_arrays(cp, pairs)
        if out is None:
            out = cp.empty((k, n), dtype=buf_t)
        total = n * k
        _real = "float" if buf_t == cp.float32 else "double"
        assert_kernel_buffers("build_op_cands_cm", _real, M=M, out=out)
        build_cm = _get_build_opcands_cm_kernel(cp, _real)
        threads = block_size_for(build_cm, work_items=total)
        build_cm(((total + threads - 1) // threads,), (threads,), (M, pi, pj, np.int64(n), np.int32(m), np.int32(npairs), np.int32(has_sum), np.int32(k), out))
        return out
    except Exception as e:
        log_throttle(logger, "_resident_candidate_mi.build_cm", logging.WARNING, "column-major batched-fill kernel failed, transposing the row-major build: %s", e)
        fallback = cp.ascontiguousarray(_build_best_existing_op_candidates_gpu(cols_arr_gpu, cp).T.astype(buf_t, copy=False))
        if out is not None:
            out[...] = fallback
            return out
        return fallback


_BUILD_OPCANDS_KERNELS: dict = {}
_BUILD_OPCANDS_LOCK = threading.Lock()


def _get_build_opcands_kernel(cp, real_t: str = "double"):
    """Lazily compile and cache the ``build_op_cands`` RawKernel for the buffer element type ``real_t`` (compiled once per type per process)."""
    with _BUILD_OPCANDS_LOCK:
        ker = _BUILD_OPCANDS_KERNELS.get(real_t)
        if ker is None:
            ker = cp.RawKernel(_BUILD_OPCANDS_SRC.replace("{REAL}", real_t), "build_op_cands")
            _BUILD_OPCANDS_KERNELS[real_t] = ker
    return ker


@oom_resilient
@oom_resilient
def _build_best_existing_op_candidates_gpu(cols_arr_gpu: list, cp):
    """Build the ``best_existing_op_mi`` candidate columns ON THE DEVICE from resident operand columns.

    Mirrors the host numpy generation in ``_conditional_gate_fe.best_existing_op_mi`` op-for-op (raw columns
    + pairwise product / diff / ratio / sum + row max / min + full row sum when >=3 operands). Returns an
    (n, k) cupy double matrix - NO host transfer. Column ORDER is identical to the host path so the
    per-column MI maps 1:1.

    FUSED (launch-reduction): one op-table RawKernel builds ALL candidate columns (raw + 4 pairwise ops +
    row max/min/sum) in ONE launch instead of ~4*pairs + reductions cupy elementwise ops. Same f64 ops in
    the same column order -> bit-identical; falls back to the cupy build on any kernel error.

    bench-attempt-rejected (2026-06-26): host-stacking the operand columns (np.column_stack + one H2D) to drop
    the device cp.stack launch was selection-IDENTICAL by construction (same f64 matrix) yet flipped
    test_gpu_cpu_mi_selection_equivalence[reg_mixed] - the host column_stack of the operand views does not
    reproduce the exact device cp.stack byte layout/order this razor-edge case depends on. Kept the device
    cp.stack."""
    m = len(cols_arr_gpu)
    try:
        n = int(cols_arr_gpu[0].shape[0])
        buf_t = crit_float_dtype()
        M = cp.ascontiguousarray(cp.stack(cols_arr_gpu, axis=1).astype(buf_t, copy=False))  # (n, m)
        pairs = [(i, j) for i in range(m) for j in range(i + 1, m)]
        npairs = len(pairs)
        has_sum = 1 if m >= 3 else 0
        k = m + 4 * npairs + 2 + has_sum
        pi, pj = _pair_index_arrays(cp, pairs)
        out = cp.empty((n, k), dtype=buf_t)
        total = n * k
        _real = "float" if buf_t == cp.float32 else "double"
        assert_kernel_buffers("build_op_cands", _real, M=M, out=out)
        build_rm = _get_build_opcands_kernel(cp, _real)
        threads = block_size_for(build_rm, work_items=total)
        build_rm(((total + threads - 1) // threads,), (threads,), (M, pi, pj, np.int64(n), np.int32(m), np.int32(npairs), np.int32(has_sum), np.int32(k), out))
        return out
    except Exception as e:
        reraise_oom(e)
        reraise_oom(e)
        logger.warning("batched-fill kernel failed, falling back to the per-candidate loop: %s", e)
        cands = list(cols_arr_gpu)
        for i in range(m):
            for j in range(i + 1, m):
                u, v = cols_arr_gpu[i], cols_arr_gpu[j]
                cands.append(u * v); cands.append(u - v); cands.append(u / cp.where(cp.abs(v) < 1e-6, cp.copysign(1e-6, v), v)); cands.append(u + v)
        stk = cp.stack(cols_arr_gpu, axis=1)
        cands.append(stk.max(axis=1)); cands.append(stk.min(axis=1))
        if m >= 3:
            cands.append(stk.sum(axis=1))
        return cp.stack(cands, axis=1)


@oom_resilient
def best_existing_op_mi_resident(
    arrs: dict, names: Sequence[str], yi: np.ndarray, nbins: int,
    *, y_gpu: object = None, y_min: int | None = None, n_classes: int | None = None,
    rank_binning: bool = False,
) -> Optional[float]:
    """Resident-GPU twin of ``_conditional_gate_fe.best_existing_op_mi``: build the candidate columns on the
    device + score MI via the resident plug-in kernel, NO host round-trip. Returns the max MI (float), or
    ``None`` if cupy is unavailable / the build fails (caller then takes the exact njit path).

    ``y_gpu`` / ``y_min`` / ``n_classes`` may be passed pre-computed (y is a fit-constant) to skip the
    per-call label H2D + min/max reduction.

    ``rank_binning`` (default False): when True, score the candidates with the RANK (argsort equi-frequency)
    resident kernel instead of the percentile-EDGE one, so the gate's resident baseline MI byte-matches the
    CPU njit rank MI on tied operator outputs (the gate's heavily-tied gate_mask). Returns ``None`` if the
    rank kernel is unavailable so the caller falls back to the edge path / host njit."""
    try:
        import cupy as cp
    except ImportError as e:
        logger.debug("cupy import failed: %s", e)
        return None
    try:
        from ._hermite_fe_mi import _plugin_mi_classif_batch_cuda_resident

        names = list(names)
        # The base operand columns in ``arrs`` are FIT-CONSTANTS re-uploaded on every gate call (H2D
        # instrumentation: this listcomp 80x / 140 MB on a 250k F2 strict fit). Read them from a resident
        # device cache keyed on the parent-array identity + content fingerprint so each is uploaded ONCE per
        # fit (selection-equivalent: same f64 values, just not re-uploaded). The candidate MATRIX built from
        # them below is device-born + transient and is NOT cached.
        from ._fe_resident_operands import resident_operand
        cols_arr_gpu = [resident_operand(arrs[c], ("op", c), dtype=crit_float_dtype()) for c in names]
        # column-major block unless the rank-binning kernel (which takes the (n, k) matrix) is asked for
        from ._hermite_fe_mi import relaxed_candidate_dtype

        _cdt = relaxed_candidate_dtype(cp)
        # Cushion-check BEFORE the (n, k) / (k, n) candidate matrix: without it, a device pool already pinned
        # at its limit fails this call's allocation on EVERY gate call with the SAME OutOfMemoryError (the
        # GPU11-13/14 pattern). k mirrors the two build functions' own formula (m base columns + 4 ops per
        # pair + row max/min + an optional row sum).
        from ._fe_gpu_vram import fe_gpu_has_vram_cushion

        _m = len(cols_arr_gpu)
        _n_rows = int(cols_arr_gpu[0].shape[0]) if cols_arr_gpu else 0
        _npairs = _m * (_m - 1) // 2
        _k = _m + 4 * _npairs + 2 + (1 if _m >= 3 else 0)
        _itemsize = np.dtype(crit_float_dtype()).itemsize if rank_binning else np.dtype(_cdt).itemsize
        if not fe_gpu_has_vram_cushion(_n_rows * _k * _itemsize):
            log_throttle(logger, "_resident_candidate_mi.cushion", logging.WARNING, "best_existing_op_mi_resident: no VRAM cushion for a (%d, %d) candidate block; host fallback", _n_rows, _k)
            return None
        mat_gpu = _build_best_existing_op_candidates_gpu(cols_arr_gpu, cp) if rank_binning else _build_best_existing_op_candidates_gpu_cm(cols_arr_gpu, cp, out_dtype=_cdt)
        if y_gpu is None:
            # y is a fit-constant -> resident cache (instrumentation: 30x re-upload here when y_gpu is None).
            y_gpu = resident_operand(yi, "y", dtype=np.int64)
        if rank_binning:
            from ._gpu_resident_rank_bin import plugin_mi_classif_batch_rank_cuda_resident
            mis = plugin_mi_classif_batch_rank_cuda_resident(
                mat_gpu, y_gpu, nbins, y_min=y_min, n_classes=n_classes,
            )
            if mis is None:
                return None
        else:
            mis = _plugin_mi_classif_batch_cuda_resident(
                mat_gpu, y_gpu, nbins, y_min=y_min, n_classes=n_classes, relax_binning=True, keep_dtype=True, x_is_cm=True,
            )
        return float(np.max(mis))
    except Exception as _exc:
        reraise_oom(_exc)
        log_throttle(logger, "_resident_candidate_mi.best_existing_op_mi_resident", logging.WARNING, "best_existing_op_mi_resident: GPU path failed (%s); host fallback", _exc)
        try:
            import cupy as _cp

            if isinstance(_exc, _cp.cuda.memory.OutOfMemoryError):
                from ._fe_gpu_vram import note_gpu_oom

                note_gpu_oom()  # the cushion check above passed but a race against another allocation can still OOM here.
        except Exception:  # nosec B110 - best-effort cooldown note, never let it mask the original failure
            logger.debug("GPU out-of-memory cooldown note failed", exc_info=True)
        return None


def best_existing_op_mi_resident_many(
    arrs: dict, key_list: Sequence[Sequence[str]], yi: np.ndarray, nbins: int,
    *, y_min: int | None = None, n_classes: int | None = None, rank_binning: bool = False, col_budget: int = 512,
) -> Optional[list]:
    """:func:`best_existing_op_mi_resident` for many operand sets at once: the candidate blocks of ``col_budget`` columns' worth of sets are built on the device, joined, and scored by ONE plug-in MI call
    (one synchronising read for the block instead of one per set); each set's floor is the maximum over its own columns. A column's MI does not depend on the other columns of the call, so the values
    are the per-set ones. ``None`` when the device route fails for any block (the caller scores the sets one by one)."""
    try:
        import cupy as cp

        from ._fe_gpu_vram import fe_gpu_has_vram_cushion
        from ._fe_resident_operands import resident_operand
        from ._hermite_fe_mi import _plugin_mi_classif_batch_cuda_resident, relaxed_candidate_dtype

        keys = [list(k) for k in key_list]
        cdt = relaxed_candidate_dtype(cp)
        itemsize = np.dtype(crit_float_dtype()).itemsize if rank_binning else np.dtype(cdt).itemsize
        y_gpu = resident_operand(yi, "y", dtype=np.int64)
        out: list = []
        i = 0
        while i < len(keys):
            blocks: list = []
            spans: list = []
            sets: list = []
            total = 0
            while i < len(keys):
                m = len(keys[i])
                k_i = m + 4 * (m * (m - 1) // 2) + 2 + (1 if m >= 3 else 0)
                if sets and total + k_i > col_budget:
                    break
                cols_gpu = [resident_operand(arrs[c], ("op", c), dtype=crit_float_dtype()) for c in keys[i]]
                if not sets and not fe_gpu_has_vram_cushion(int(cols_gpu[0].shape[0]) * max(k_i, col_budget) * itemsize):
                    return None
                sets.append(cols_gpu)
                spans.append((total, total + k_i))
                total += k_i
                i += 1
            if rank_binning:
                blocks = [_build_best_existing_op_candidates_gpu(c, cp) for c in sets]
                mat = cp.concatenate(blocks, axis=1)
                del blocks
            else:
                mat = _build_op_cands_block_cm(cp, sets, spans, total, cdt)  # the block of all sets, one launch per operand count
            if rank_binning:
                from ._gpu_resident_rank_bin import plugin_mi_classif_batch_rank_cuda_resident

                mis = plugin_mi_classif_batch_rank_cuda_resident(mat, y_gpu, nbins, y_min=y_min, n_classes=n_classes)
                if mis is None:
                    return None
            else:
                mis = _plugin_mi_classif_batch_cuda_resident(mat, y_gpu, nbins, y_min=y_min, n_classes=n_classes, relax_binning=True, keep_dtype=True, x_is_cm=True)
            mis = np.asarray(mis)
            out.extend(float(np.max(mis[lo:hi])) for lo, hi in spans)
        return out
    except Exception as exc:
        log_throttle(logger, "resident_candidate_mi_best_existing_op_mi_resident_many_device_route", logging.WARNING, "best_existing_op_mi_resident_many: device route failed (%s); the sets are scored one by one", exc)
        return None


_TAU_KERNELS: dict = {}
_TAU_KERNELS_LOCK = threading.Lock()


def _tau_grid_kernel(cp, mode: str, out_ctype: str):
    """Fused tau-grid builder: ``mask`` writes ``(float)((c > t ? 1.0 : 0.0) * a)``, ``select`` writes ``(float)(c > t ? a : b)``, every operand read as double, so the block equals the compare / cast / multiply (or ``where``) sequence it replaces bit for bit without the two double temporaries."""
    key = (mode, out_ctype)
    kern = _TAU_KERNELS.get(key)
    if kern is None:
        decl = "float32" if out_ctype == "float" else "float64"  # Intentional float64: cupy's name of the output type
        if mode == "mask":
            kern = cp.ElementwiseKernel(
                "float64 c, float64 t, float64 a", decl + " o", f"o = ({out_ctype})((c > t ? 1.0 : 0.0) * a)", "gate_tau_mask_" + out_ctype  # Intentional float64: the gate kernels compare doubles
            )
        else:
            kern = cp.ElementwiseKernel(
                "float64 c, float64 t, float64 a, float64 b", decl + " o", f"o = ({out_ctype})(c > t ? a : b)", "gate_tau_select_" + out_ctype  # Intentional float64: the gate kernels compare doubles
            )
        with _TAU_KERNELS_LOCK:
            kern = _TAU_KERNELS.setdefault(key, kern)  # two threads may build it at once; both use the one stored first
    return kern


def _tau_grid_block(cp, mode: str, ctup: tuple, cols: tuple, taus_g, out_ctype: str, out):
    """The tau-grid block of one combo built from its resident operands, op for op like the host grid; ``None`` for an unknown mode.

    Column-major (``out`` given): the kernel writes the ``(k, n)`` rows straight into ``out``. Row-major: a new ``(n, k)`` double precision block (the layout the rank-binning kernel takes)."""
    from ._fe_resident_operands import resident_operand

    if mode == "mask":
        a_name, c_name = ctup  # mask ctup = (a, c); operands = (cv=c, av=a)
        cv_g = resident_operand(cols[0], ("gate_op", c_name), dtype=cp.float64)  # Intentional float64: GPU gate operand; kernel contract is float64
        av_g = resident_operand(cols[1], ("gate_op", a_name), dtype=cp.float64)  # Intentional float64: GPU gate operand; kernel contract is float64
        if out is not None:  # column j = (cv > taus[j]) * av ; broadcast (n,1) > (k,) -> (n,k), * (n,1)
            _tau_grid_kernel(cp, "mask", out_ctype)(cv_g[None, :], taus_g[:, None], av_g[None, :], out)
            return out
        # Intentional float64: GPU gate block; the row-major layout feeds the rank-binning kernel at float64
        return (cv_g[:, None] > taus_g[None, :]).astype(cp.float64) * av_g[:, None]
    if mode == "select":
        a_name, b_name, c_name = ctup  # select ctup = (a, b, c); operands = (cv=c, av=a, bv=b)
        cv_g = resident_operand(cols[0], ("gate_op", c_name), dtype=cp.float64)  # Intentional float64: GPU gate operand; kernel contract is float64
        av_g = resident_operand(cols[1], ("gate_op", a_name), dtype=cp.float64)  # Intentional float64: GPU gate operand; kernel contract is float64
        bv_g = resident_operand(cols[2], ("gate_op", b_name), dtype=cp.float64)  # Intentional float64: GPU gate operand; kernel contract is float64
        if out is not None:  # column j = where(cv > taus[j], av, bv)
            _tau_grid_kernel(cp, "select", out_ctype)(cv_g[None, :], taus_g[:, None], av_g[None, :], bv_g[None, :], out)
            return out
        return cp.where(cv_g[:, None] > taus_g[None, :], av_g[:, None], bv_g[:, None])
    return None


def _note_oom(exc: BaseException) -> None:  # audit-exempt: duplicate_function_body -- per-module hook of the twin and tuning-cache pattern over that module's own source, function and cache; the shared work lives in the helper it calls
    """Tell the VRAM guard when the failure was an out-of-memory (GPU11-13: the cushion check passed but a race against another allocation can still OOM there); never raises."""
    try:
        import cupy as _cp

        if isinstance(exc, _cp.cuda.memory.OutOfMemoryError):
            from ._fe_gpu_vram import note_gpu_oom

            note_gpu_oom()
    except Exception:  # nosec B110  # best-effort: the cooldown note must never mask the original failure, which still returns None for the host fallback
        logger.debug("GPU out-of-memory cooldown note failed", exc_info=True)


@oom_resilient
def gate_grid_mi_resident(
    specs: Sequence[tuple], yi: np.ndarray, nbins: int,
    *, rank_binning: bool = False, y_gpu: object = None, y_min: int | None = None, n_classes: int | None = None,
) -> Optional[np.ndarray]:
    """Resident-GPU twin of ``_conditional_gate_fe._gate_grid_mi`` that builds the tau-grid candidate columns
    ON THE DEVICE (no host-built matrix uploaded) and scores per-column MI with the resident plug-in kernel.

    DEVICE-BORN TAU-GRID: the host gate-grid path materialises an ``(n, sum_k)`` double matrix on
    the HOST then ``cp.asarray``-uploads it at ``_orth_mi_backends.py:311`` - the dominant H2D of a GPU-strict
    F2 fit (~2.8 GB / 65% on a 300k fit). Here each combo's tau-grid block is built directly on the device from
    the RESIDENT operand columns (uploaded once per fit via the operand cache), so ONLY the small operand
    columns cross H2D, never the (much larger) candidate matrix.

    ``specs`` is a list of per-combo build descriptors, each one of:
        ("mask",   ctup, (cv_arr, av_arr),        taus)  -> column j = (cv > taus[j]) * av
        ("select", ctup, (cv_arr, av_arr, bv_arr), taus) -> column j = where(cv > taus[j], av, bv)
    where ``cv_arr`` / ``av_arr`` / ``bv_arr`` are HOST double operand columns and ``ctup`` is the operand
    column-name tuple ((a, c) for mask = operands (cv=c, av=a); (a, b, c) for select = operands (cv=c, av=a,
    bv=b)) used as the STABLE resident-operand cache key so each recurring column uploads ONCE per fit (not once
    per spec). ``taus`` is a host 1-D double array of thresholds. The returned (sum_k,) host MI vector
    concatenates each combo's per-tau MIs in spec order - IDENTICAL layout to the host ``_gate_grid_mi`` of the
    concatenated blocks, so the caller's per-combo argmax slicing is unchanged.

    ESTIMATOR CONSISTENCY: ``rank_binning`` is threaded through verbatim so the resident batch bins with the
    SAME estimator (RANK vs percentile-EDGE) the per-triple / host path would have used - no EDGE<->RANK switch
    that could shift selection (the reg_mixed failure mode). Each column is binned INDEPENDENTLY, so the MI is
    per-column bit-identical to the host estimator's per-column MI.

    Returns the host (sum_k,) double MI vector, or ``None`` on any cupy failure / no-cupy (caller falls back to
    the exact host ``_gate_grid_mi``)."""
    try:
        import cupy as cp
    except ImportError as e:
        logger.debug("cupy import failed: %s", e)
        return None
    try:
        from ._hermite_fe_mi import _plugin_mi_classif_batch_cuda_resident
        from ._fe_resident_operands import resident_operand

        if not specs:
            return np.zeros(0, dtype=np.float64)  # Intentional float64: empty MI statistic output
        # Column-major unless the rank-binning kernel (which takes the (n, k) matrix) is asked for: each combo's tau grid is then a (k_combo, n) block, the blocks concatenate along
        # the row axis, and the plug-in MI edge-selects and scores the result without a transpose. The elements are the same expressions on the same operands either way.
        cm = not rank_binning
        from ._hermite_fe_mi import relaxed_candidate_dtype

        _gdt = relaxed_candidate_dtype(cp)  # each block is cast once, block by block, instead of the concatenated matrix afterwards
        out_ctype = "float" if _gdt == cp.float32 else "double"
        blocks = []  # device (k_combo, n) [column-major] or (n, k_combo) matrices, built op-for-op like the host tau-grid
        # Column-major: the (sum_k, n) matrix is allocated once and each combo's kernel writes its (k_combo, n) rows straight into their slice: no per-combo block, no concatenate (one copy launch per combo)
        # and no second copy of the whole matrix. The kernel writes the same elements as before.
        grid_out: Any = None
        grid_off = 0
        if cm:
            grid_out = cp.empty((int(sum(len(t) for (_m, _c, _o, t) in specs)), int(length_of(specs[0][2][0]))), dtype=_gdt)
        # the threshold grids of all combos cross the bus in ONE copy (one upload per combo before: 800 small copies a fit); each combo reads its slice of the device vector
        _taus_host = [np.asarray(t, dtype=np.float64) for (_m, _c, _o, t) in specs]  # Intentional float64: gate threshold grids; compared at full precision
        _taus_all = cp.asarray(np.ascontiguousarray(np.concatenate(_taus_host)))
        _taus_off = 0
        for (mode, ctup, cols, _taus), _th in zip(specs, _taus_host):
            k_combo = int(_th.shape[0])
            taus_g = _taus_all[_taus_off : _taus_off + k_combo]  # (k,)
            _taus_off += k_combo
            blk = _tau_grid_block(cp, mode, ctup, cols, taus_g, out_ctype, grid_out[grid_off : grid_off + k_combo] if cm else None)
            if blk is None:
                return None  # unknown mode -> host fallback
            grid_off += k_combo if cm else 0
            if not cm:
                blocks.append(cp.ascontiguousarray(blk.astype(cp.float64, copy=False)))  # Intentional float64: GPU gate block; kernel contract is float64
        if cm:
            mat_gpu = grid_out
        else:
            mat_gpu = cp.ascontiguousarray(cp.concatenate(blocks, axis=1)) if len(blocks) > 1 else blocks[0]
        if y_gpu is None:
            y_gpu = resident_operand(yi, "y", dtype=np.int64)
        if rank_binning:
            from ._gpu_resident_rank_bin import plugin_mi_classif_batch_rank_cuda_resident
            mis = plugin_mi_classif_batch_rank_cuda_resident(
                mat_gpu, y_gpu, nbins, y_min=y_min, n_classes=n_classes,
            )
            if mis is None:
                return None
        else:
            mis = _plugin_mi_classif_batch_cuda_resident(
                mat_gpu, y_gpu, nbins, y_min=y_min, n_classes=n_classes, relax_binning=True, keep_dtype=True, x_is_cm=True,
            )
        return np.asarray(mis, dtype=np.float64)  # Intentional float64: MI statistic output contract
    except Exception as _exc:
        reraise_oom(_exc)
        log_throttle(logger, "_resident_candidate_mi.gate_grid_mi_resident", logging.WARNING, "gate_grid_mi_resident: GPU path failed (%s); host fallback", _exc)
        _note_oom(_exc)
        return None
