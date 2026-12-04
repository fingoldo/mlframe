"""GPU twin of the permutation work of ``_binned_agg_linear_usability.linear_usability_keeps``: per draw, the argsort of the uniform cell keys, the
gather of every candidate's cell means in that order, and the out-of-fold gain of each, reduced to the max over candidates.

Per batch the device runs three steps: pack each draw's uniforms into ``(rank, cell)`` u64 keys (the quantised uniform in the high bits, the cell
index in the low bits, padding ``~0``), sort the rows with the bitonic network of ``_gpu_bitonic_rank.sort_u64_rows`` (so the permutation is the
order of the keys, never a host argsort), and run one thread per (draw, candidate) that reads its permuted cell means from the sorted keys and
evaluates the fold-wise gain of ``_gains_from_sums`` with the prepared per-pair arrays. The candidate maximum is a device reduction. The observed
gains, the row subsample and the stopping rule stay the host functions of the module.

Type-generic source: ``{REAL}`` and ``{ACC}`` are both double here because the host statistic is compared at double precision. Block size comes
from ``threads_for``. Shapes beyond ``_P_MAX`` base columns or ``_C_MAX`` classes return ``None`` and the caller keeps the host path.

Device memory: one batch of ``_BATCH`` draws at a time (the caller cuts the draws into row blocks of the (draws, n_cells) uniforms and the (draws, n_cells) sort keys), the per-pair tables of the prepared state and the (batch, candidates) gain table; nothing grows with the number of draws asked for.
"""

from __future__ import annotations

import math
import zlib
from typing import Any

import numpy as np

from ._binned_agg_linear_usability import (
    _BATCH,
    _MAX_DRAWS,
    _MIN_DRAWS,
    _gain,
    _pair_state,
    _rows_to_host,
    _sampled_rows_batch,
    _standardised,
)
from ._gpu_bitonic_rank import sort_u64_rows
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_P_MAX = 8
_C_MAX = 20

# literal-set-ok: numbers quoted in this kernel's source: its own measurement note, or a hash constant that must equal the host's
_SRC = r"""
#define P_MAX 8
#define C_MAX 20

// Fold sums of one candidate over the cells of fold k: uk[a] = sum_q bsum[k,q,a] v_q, cyk[j] = sum_q ysum[k,q,j] v_q, cck = sum_q cnt[k,q] v_q^2,
// with v_q the candidate's mean in the cell at sorted position q of this draw.
__device__ void fold_sums(const {REAL}* __restrict__ means_c, const unsigned long long* __restrict__ key_row, const unsigned long long mask,
        const {REAL}* __restrict__ bsum, const {REAL}* __restrict__ ysum, const {REAL}* __restrict__ cnt,
        const long long k, const long long NC, const int P, const int C, {ACC}* uk, {ACC}* cyk, {ACC}* cck)
{
    for (int a = 0; a < P; ++a) uk[a] = 0.0;
    for (int j = 0; j < C; ++j) cyk[j] = 0.0;
    {ACC} cc = 0.0;
    for (long long q = 0; q < NC; ++q) {
        // the low bits of the sorted key are the cell index: the permutation order[q] of the host argsort
        const {REAL} v = means_c[(long long)(key_row[q] & mask)];
        const long long cell = k * NC + q;
        for (int a = 0; a < P; ++a) uk[a] += bsum[cell * P + a] * v;
        for (int j = 0; j < C; ++j) cyk[j] += ysum[cell * C + j] * v;
        cc += cnt[cell] * v * v;
    }
    *cck = cc;
}

// Packs each draw's uniforms into keys: quantised uniform in the high bits (63 - IB bits, exact for dyadic draws of 53 bits), cell index in the
// low IB bits; padding positions get ~0 so they sort last.
extern "C" __global__ void pack_keys(const {REAL}* __restrict__ u, unsigned long long* __restrict__ keys, const long long R, const long long NC,
        const long long N, const int IB, const {REAL} scale)
{
    const long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= R * N) return;
    const long long d = t / N;
    const long long i = t - d * N;
    unsigned long long key = ~0ULL;
    if (i < NC) {
        const unsigned long long q = (unsigned long long)floor(u[d * NC + i] * scale);
        key = (q << IB) | (unsigned long long)i;
    }
    keys[t] = key;
}

// One thread per (draw, candidate): the fold-wise out-of-fold gain of the candidate under the draw's permutation, averaged over the folds.
extern "C" __global__ void linear_gains(const unsigned long long* __restrict__ keys, const {REAL}* __restrict__ means,
        const {REAL}* __restrict__ bsum, const {REAL}* __restrict__ ysum, const {REAL}* __restrict__ cnt,
        const {REAL}* __restrict__ a_inv, const {REAL}* __restrict__ b_tr, const {REAL}* __restrict__ a_inv_b,
        const {REAL}* __restrict__ gram, const {REAL}* __restrict__ rhs, const {REAL}* __restrict__ yy,
        const {REAL}* __restrict__ sst, const {REAL}* __restrict__ sse_base,
        {REAL}* __restrict__ out, const long long R, const long long M, const long long NC, const long long N,
        const unsigned long long mask, const int NF, const int P, const int C)
{
    const long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= R * M) return;
    const long long d = t / M;
    const long long c = t - d * M;
    const {REAL}* mc = means + c * NC;
    const unsigned long long* key_row = keys + d * N;

    {ACC} tot_u[P_MAX], tot_cy[C_MAX], uk[P_MAX], cyk[C_MAX], w[P_MAX], u_tr[P_MAX], cy_tr[C_MAX], beta_c[C_MAX], bb[P_MAX];
    {ACC} tot_cc = 0.0, cck = 0.0;
    for (int a = 0; a < P; ++a) tot_u[a] = 0.0;
    for (int j = 0; j < C; ++j) tot_cy[j] = 0.0;
    // pass 1: the sums over all folds, so the training sums of each fold are the totals less that fold
    for (long long k = 0; k < NF; ++k) {
        fold_sums(mc, key_row, mask, bsum, ysum, cnt, k, NC, P, C, uk, cyk, &cck);
        for (int a = 0; a < P; ++a) tot_u[a] += uk[a];
        for (int j = 0; j < C; ++j) tot_cy[j] += cyk[j];
        tot_cc += cck;
    }
    // pass 2: the Schur-complement solve of the bordered training normal equations, per fold
    {ACC} total = 0.0;
    for (long long k = 0; k < NF; ++k) {
        fold_sums(mc, key_row, mask, bsum, ysum, cnt, k, NC, P, C, uk, cyk, &cck);
        for (int a = 0; a < P; ++a) u_tr[a] = tot_u[a] - uk[a];
        const {ACC} cc_tr = tot_cc - cck;
        for (int j = 0; j < C; ++j) cy_tr[j] = tot_cy[j] - cyk[j];
        for (int a = 0; a < P; ++a) {
            {ACC} s = 0.0;
            for (int b = 0; b < P; ++b) s += a_inv[(k * P + a) * P + b] * u_tr[b];
            w[a] = s;
        }
        {ACC} quad_u = 0.0;
        for (int a = 0; a < P; ++a) quad_u += u_tr[a] * w[a];
        const {ACC} schur = cc_tr - quad_u;
        const bool usable = schur > 1e-12 * fmax(cc_tr, 1e-300);
        const {ACC} denom = usable ? schur : 1.0;
        for (int j = 0; j < C; ++j) {
            {ACC} s = 0.0;
            for (int a = 0; a < P; ++a) s += w[a] * b_tr[(k * P + a) * C + j];
            beta_c[j] = usable ? (cy_tr[j] - s) / denom : 0.0;
        }
        {ACC} explained = 0.0, quad = 0.0, cross = 0.0, bc2 = 0.0;
        for (int j = 0; j < C; ++j) {
            const {ACC} bcj = beta_c[j];
            for (int a = 0; a < P; ++a) bb[a] = a_inv_b[(k * P + a) * C + j] - w[a] * bcj;
            for (int a = 0; a < P; ++a) explained += bb[a] * rhs[(k * P + a) * C + j];
            explained += bcj * cyk[j];
            for (int a = 0; a < P; ++a)
                for (int q = 0; q < P; ++q) quad += bb[a] * gram[(k * P + a) * P + q] * bb[q];
            for (int a = 0; a < P; ++a) cross += bb[a] * uk[a] * bcj;
            bc2 += bcj * bcj;
        }
        quad = quad + 2.0 * cross + cck * bc2;
        const {ACC} sse_full = yy[k] - 2.0 * explained + quad;
        const {ACC} s_k = sst[k];
        // the fold's R^2 gain is zero when the fold has no spread, as in the host form
        total += s_k > 0.0 ? (sse_base[k] - sse_full) / (s_k > 0.0 ? s_k : 1.0) : 0.0;
    }
    out[t] = total / ({ACC})NF;
}

#define NF_MAX 8

// Same gains as linear_gains, restructured: the fold sums are computed once and kept (the two passes of linear_gains computed them twice), the candidate's cell order is read from
// ord_t[q * R + d] (decoded and transposed on the device), and the threads run over the draws of one candidate, so a warp reads 32 neighbouring orders and one means vector.
extern "C" __global__ void linear_gains_once(const int* __restrict__ ord_t, const {REAL}* __restrict__ means,
        const {REAL}* __restrict__ bsum, const {REAL}* __restrict__ ysum, const {REAL}* __restrict__ cnt,
        const {REAL}* __restrict__ a_inv, const {REAL}* __restrict__ b_tr, const {REAL}* __restrict__ a_inv_b,
        const {REAL}* __restrict__ gram, const {REAL}* __restrict__ rhs, const {REAL}* __restrict__ yy,
        const {REAL}* __restrict__ sst, const {REAL}* __restrict__ sse_base,
        {REAL}* __restrict__ out, const long long R, const long long M, const long long NC,
        const int NF, const int P, const int C)
{
    const long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= R * M) return;
    const long long c = t / R;
    const long long d = t - c * R;
    const {REAL}* mc = means + c * NC;

    {ACC} uk[NF_MAX][P_MAX], cyk[NF_MAX][C_MAX], cck[NF_MAX];
    {ACC} tot_u[P_MAX], tot_cy[C_MAX];
    {ACC} w[P_MAX], u_tr[P_MAX], cy_tr[C_MAX], beta_c[C_MAX], bb[P_MAX];
    {ACC} tot_cc = 0.0;
    for (int a = 0; a < P; ++a) tot_u[a] = 0.0;
    for (int j = 0; j < C; ++j) tot_cy[j] = 0.0;
    for (int k = 0; k < NF; ++k) {
        for (int a = 0; a < P; ++a) uk[k][a] = 0.0;
        for (int j = 0; j < C; ++j) cyk[k][j] = 0.0;
        {ACC} cc = 0.0;
        for (long long q = 0; q < NC; ++q) {
            const {REAL} v = mc[ord_t[q * R + d]];
            const long long cell = (long long)k * NC + q;
            for (int a = 0; a < P; ++a) uk[k][a] += bsum[cell * P + a] * v;
            for (int j = 0; j < C; ++j) cyk[k][j] += ysum[cell * C + j] * v;
            cc += cnt[cell] * v * v;
        }
        cck[k] = cc;
        for (int a = 0; a < P; ++a) tot_u[a] += uk[k][a];
        for (int j = 0; j < C; ++j) tot_cy[j] += cyk[k][j];
        tot_cc += cc;
    }
    {ACC} total = 0.0;
    for (int k = 0; k < NF; ++k) {
        for (int a = 0; a < P; ++a) u_tr[a] = tot_u[a] - uk[k][a];
        const {ACC} cc_tr = tot_cc - cck[k];
        for (int j = 0; j < C; ++j) cy_tr[j] = tot_cy[j] - cyk[k][j];
        for (int a = 0; a < P; ++a) {
            {ACC} s = 0.0;
            for (int b = 0; b < P; ++b) s += a_inv[((long long)k * P + a) * P + b] * u_tr[b];
            w[a] = s;
        }
        {ACC} quad_u = 0.0;
        for (int a = 0; a < P; ++a) quad_u += u_tr[a] * w[a];
        const {ACC} schur = cc_tr - quad_u;
        const bool usable = schur > 1e-12 * fmax(cc_tr, 1e-300);
        const {ACC} denom = usable ? schur : 1.0;
        for (int j = 0; j < C; ++j) {
            {ACC} s = 0.0;
            for (int a = 0; a < P; ++a) s += w[a] * b_tr[((long long)k * P + a) * C + j];
            beta_c[j] = usable ? (cy_tr[j] - s) / denom : 0.0;
        }
        {ACC} explained = 0.0, quad = 0.0, cross = 0.0, bc2 = 0.0;
        for (int j = 0; j < C; ++j) {
            const {ACC} bcj = beta_c[j];
            for (int a = 0; a < P; ++a) bb[a] = a_inv_b[((long long)k * P + a) * C + j] - w[a] * bcj;
            for (int a = 0; a < P; ++a) explained += bb[a] * rhs[((long long)k * P + a) * C + j];
            explained += bcj * cyk[k][j];
            for (int a = 0; a < P; ++a)
                for (int q = 0; q < P; ++q) quad += bb[a] * gram[((long long)k * P + a) * P + q] * bb[q];
            for (int a = 0; a < P; ++a) cross += bb[a] * uk[k][a] * bcj;
            bc2 += bcj * bcj;
        }
        quad = quad + 2.0 * cross + cck[k] * bc2;
        const {ACC} sse_full = yy[k] - 2.0 * explained + quad;
        const {ACC} s_k = sst[k];
        total += s_k > 0.0 ? (sse_base[k] - sse_full) / (s_k > 0.0 ? s_k : 1.0) : 0.0;
    }
    out[d * M + c] = total / ({ACC})NF;
}

"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, name: str) -> Any:
    """The named kernel compiled once; ``{REAL}`` and ``{ACC}`` are double on every device (the host statistic is compared at double precision)."""
    with _CACHE_LOCK:
        if name not in _MODULES:
            code = _SRC.replace("{ACC}", "double").replace("{REAL}", "double")  # Intentional float64: gains compared at double precision with the host argsort path
            _MODULES[name] = cp.RawModule(code=code, options=("--std=c++14",)).get_function(name)
        return _MODULES[name]


def _cuda(cp: Any) -> bool:
    """True when CuPy reports at least one CUDA device; False if the query raises."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:
        logger.debug("_cuda: %s: %s; the host path serves", type(exc).__name__, exc)
        return False


def top_gains_dev(prep: dict, sums: dict, means: Any, uniforms: np.ndarray, variant: str = "once") -> "np.ndarray | None":
    """Per draw, the max over the candidates of the mean fold gain under the draw's argsort of ``uniforms`` (shape ``(draws, n_cells)``).

    Equal to ``np.max([_mean_gains_by_cell(prep, sums, m[np.argsort(uniforms, axis=1)]) for m in means], axis=0)`` on the host. ``None`` without a
    usable device or for a shape beyond the kernel's fixed bounds.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    P = int(prep["base"].shape[1])
    C = int(prep["Y"].shape[1])
    NF = int(prep["gram"].shape[0])
    if P > _P_MAX or C > _C_MAX:
        return None
    U = np.ascontiguousarray(uniforms, dtype=np.float64)  # Intentional float64: uniform draws keep the host argsort order
    R, NC = int(U.shape[0]), int(U.shape[1])
    means_h = np.ascontiguousarray(np.asarray(means, dtype=np.float64))  # Intentional float64: cell means enter the gains at double precision
    M = int(means_h.shape[0])
    if R == 0 or M == 0:
        return np.zeros(R, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    N = 2
    while N < NC:
        N *= 2
    IB = N.bit_length() - 1
    Q = 63 - IB
    # Intentional float64: the scale 2^Q is exact in double, so the quantised uniforms keep their order
    du = cp.asarray(U)
    keys = cp.empty((R, N), dtype=cp.uint64)
    pack = _kernel(cp, "pack_keys")
    t = threads_for(pack, R * N)
    pack(((R * N + t - 1) // t,), (t,), (du, keys, cp.int64(R), cp.int64(NC), cp.int64(N), cp.int32(IB), cp.float64(float(2**Q))))  # Intentional float64: the twin's statistic is compared with the host at double precision
    sort_u64_rows(cp, keys, N)
    gains = cp.empty((R, M), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    if variant == "once" and NF <= 8:
        # ``once``: the sorted keys decoded to the cell order and transposed to (cells, draws), fold sums computed once per (draw, candidate); ``twice`` below is the earlier kernel
        ord_t = cp.ascontiguousarray((keys[:, :NC] & cp.uint64((1 << IB) - 1)).astype(cp.int32).T)
        gk1 = _kernel(cp, "linear_gains_once")
        tot = R * M
        t1 = threads_for(gk1, tot)
        gk1(
            ((tot + t1 - 1) // t1,),
            (t1,),
            (
                ord_t,
                cp.asarray(means_h),
                cp.asarray(np.ascontiguousarray(sums["base"], dtype=np.float64)),  # Intentional float64: the twin's statistic is compared with the host at double precision
                cp.asarray(np.ascontiguousarray(sums["Y"], dtype=np.float64)),
                cp.asarray(np.ascontiguousarray(sums["count"], dtype=np.float64)),  # Intentional float64: the twin's statistic is compared with the host at double precision
                cp.asarray(np.ascontiguousarray(prep["a_inv"], dtype=np.float64)),
                cp.asarray(np.ascontiguousarray(prep["b_train"], dtype=np.float64)),  # Intentional float64: the twin's statistic is compared with the host at double precision
                cp.asarray(np.ascontiguousarray(prep["a_inv_b"], dtype=np.float64)),
                cp.asarray(np.ascontiguousarray(prep["gram"], dtype=np.float64)),  # Intentional float64: the twin's statistic is compared with the host at double precision
                cp.asarray(np.ascontiguousarray(prep["rhs"], dtype=np.float64)),
                cp.asarray(np.ascontiguousarray(prep["yy"], dtype=np.float64)),  # Intentional float64: the twin's statistic is compared with the host at double precision
                cp.asarray(np.ascontiguousarray(prep["sst"], dtype=np.float64)),
                cp.asarray(np.ascontiguousarray(prep["sse_base"], dtype=np.float64)),  # Intentional float64: the twin's statistic is compared with the host at double precision
                gains,
                cp.int64(R),
                cp.int64(M),
                cp.int64(NC),
                cp.int32(NF),
                cp.int32(P),
                cp.int32(C),
            ),
        )
        return np.asarray(gains.max(axis=1).get(), dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    gk = _kernel(cp, "linear_gains")
    total = R * M
    t = threads_for(gk, total)
    gk(
        ((total + t - 1) // t,),
        (t,),
        (
            keys,
            cp.asarray(means_h),
            cp.asarray(np.ascontiguousarray(sums["base"], dtype=np.float64)),  # Intentional float64: the twin's statistic is compared with the host at double precision
            cp.asarray(np.ascontiguousarray(sums["Y"], dtype=np.float64)),
            cp.asarray(np.ascontiguousarray(sums["count"], dtype=np.float64)),  # Intentional float64: the twin's statistic is compared with the host at double precision
            cp.asarray(np.ascontiguousarray(prep["a_inv"], dtype=np.float64)),
            cp.asarray(np.ascontiguousarray(prep["b_train"], dtype=np.float64)),  # Intentional float64: the twin's statistic is compared with the host at double precision
            cp.asarray(np.ascontiguousarray(prep["a_inv_b"], dtype=np.float64)),
            cp.asarray(np.ascontiguousarray(prep["gram"], dtype=np.float64)),  # Intentional float64: the twin's statistic is compared with the host at double precision
            cp.asarray(np.ascontiguousarray(prep["rhs"], dtype=np.float64)),
            cp.asarray(np.ascontiguousarray(prep["yy"], dtype=np.float64)),  # Intentional float64: the twin's statistic is compared with the host at double precision
            cp.asarray(np.ascontiguousarray(prep["sst"], dtype=np.float64)),
            cp.asarray(np.ascontiguousarray(prep["sse_base"], dtype=np.float64)),  # Intentional float64: the twin's statistic is compared with the host at double precision
            gains,
            cp.int64(R),
            cp.int64(M),
            cp.int64(NC),
            cp.int64(N),
            cp.uint64((1 << IB) - 1),
            cp.int32(NF),
            cp.int32(P),
            cp.int32(C),
        ),
    )
    top = gains.max(axis=1)
    return np.asarray(top.get(), dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision


def linear_usability_keeps_dev(X: Any, srcs: Any, cands: dict, y_cls: Any, cell_ids: Any, level: float, pair_key: str) -> "set | None":
    """Device form of ``linear_usability_keeps``: the same candidates, with the permutation batches run by :func:`top_gains_dev`.

    The observed gains, the subsample and the stopping rule are the host functions of the module. ``None`` without a usable device (the caller keeps
    the host function), and for a pair whose shape is beyond the kernel's bounds.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    state = _pair_state(X, srcs, y_cls, cell_ids, pair_key)
    if state is None:
        return set()
    prep, cells_s, n_cells = state["prep"], state["cells_s"], state["n_cells"]
    if int(prep["base"].shape[1]) > _P_MAX or int(prep["Y"].shape[1]) > _C_MAX:
        return None
    names, gains, means = [], [], []
    cell_counts = np.maximum(np.bincount(cells_s, minlength=n_cells), 1)
    rows_dev = None
    if any(hasattr(c, "get") for c in cands.values()):
        rows_dev = cp.asarray(state["rows"])
    sampled = _sampled_rows_batch(cands, rows_dev)
    for name, codes in cands.items():
        cand = _standardised(sampled[name] if sampled is not None else _rows_to_host(codes, rows_dev if rows_dev is not None and hasattr(codes, "get") else state["rows"]))
        if not cand.any():
            continue
        per_fold = _gain(prep, cand[prep["order"]])
        gain = float(per_fold.mean())
        if gain <= 0.0 or gain <= 2.0 * float(per_fold.std(ddof=1)) / math.sqrt(per_fold.size):
            continue
        names.append(name)
        gains.append(gain)
        means.append(np.bincount(cells_s, weights=cand[prep["order"]], minlength=n_cells) / cell_counts)
    if not names:
        return set()
    total = int(min(_MAX_DRAWS, max(_MIN_DRAWS, math.ceil(2.0 / level)))) if level > 0 else _MAX_DRAWS
    rng = np.random.default_rng(zlib.crc32(pair_key.encode("utf-8")) + 1)
    observed = np.asarray(gains)
    hits = np.zeros(len(names), dtype=np.int64)
    done = 0
    while done < total:
        size = min(_BATCH, total - done)
        top = top_gains_dev(prep, state["sums"], np.asarray(means), rng.random((size, n_cells)))
        if top is None:
            return None
        hits += (top[:, None] >= observed[None, :]).sum(axis=0)
        done += size
        if ((hits + 1) / (total + 1) > level).all():
            return set()
    return {name for name, h in zip(names, hits) if (h + 1) / (total + 1) <= level}


__all__ = ["top_gains_dev", "linear_usability_keeps_dev"]
