"""Device null draws of the single-column credit test (``_unary_credit_stats._test_column``).

One batch of ``k`` sign-flipped residual vectors is projected off the design, scored against the candidates and the curvature basis, and
reduced to two ``(k,)`` vectors: the max over the gated candidates of ``s_f - s_identity`` and the omnibus statistic.

Per column (once): the residual ``r``, its squared norm, the design ``q`` (transposed), and the small products ``candᵀq`` and ``curvᵀq``.
Per batch, on the card:
  - one fused generation kernel writes the signed residual ``r ∘ s`` straight from a counter-based hash (no int8 intermediate);
  - ``P = qᵀ (r∘s)`` (a GEMM over ``m`` design columns), and the squared norm of each projected draw is ``rr − ||P||²`` (``q`` orthonormal);
  - the candidate and curvature products use the identity ``candᵀ(I−QQᵀ)(r∘s) = candᵀ(r∘s) − (candᵀq) P``, so no ``(n, k)`` projection is formed;
  - one fused reduction kernel takes the candidate shares, the max over the gated forms and the omnibus from those ``(forms, k)`` and
    ``(curvature, k)`` results in registers.
Only the two ``(k,)`` vectors return to the host. The sign stream is the card's counter-based hash (selection-equivalent to the host draw, not
bit-identical); the parity test checks the batch against the host for identical signs.

Double precision throughout: the null maxima are compared with double observed shares and p-values.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._ktc_fallback import ktc_device_chooser
from ._twin_launch import threads_for

#: rows x candidates from which the device draws run by default (floor of the device decision). Set above the shapes of the 10000 x 5 fit
#: until a KTC sweep measures the crossover on this kernel.
DEVICE_FALLBACK_ROWS = 10**12
#: kernel-tuning entry of the host and device draws; untuned, the host decides (see ``_column_null_ktc``)
import threading
from . import _column_null_ktc
_SPEC = _column_null_ktc.column_null_spec  # read by the chooser at call time; None when the tuner could not register (the floor decides)
column_null_device_chosen = ktc_device_chooser(__name__, "credit_column_null_backend", env="MLFRAME_CREDIT_COLUMN_DEVICE")

_SRC = r"""
extern "C" __global__ void signed_draws(const {REAL}* __restrict__ r, const long long n, const long long k,
                                        const unsigned long long seed, {REAL}* __restrict__ out)
{
    // out[j*n + i] = r[i] * (+1 or -1): the sign of draw j for row i from a splitmix64 hash of (seed, i, j); consecutive threads take consecutive rows
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * k) return;
    const long long i = t % n;
    const long long j = t / n;
    unsigned long long z = seed + 0x9E3779B97F4A7C15ULL * (unsigned long long)(j * n + i + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    out[t] = (z & 1ULL) ? r[i] : -r[i];
}

extern "C" __global__ void draw_products_fused(const {REAL}* __restrict__ WT, const long long n, const int R, const int S,
                                               const unsigned long long seed, {REAL}* __restrict__ part)
{
    // coalescing-ok: the thread index is the unit-stride one (i = i0 + tid, the rows of the segment); f * n is uniform over the block. Kept as a
    // measured-slower version (PRODUCTS_FUSED = False), so the GEMM path is the one that runs.
    // block (j, s): the signs of draw j on the rows of segment s (the same hash as signed_draws) are written once to shared memory, then for
    // each of the R rows of WT (the stacked products times r) the signed sum over the segment is reduced by warp shuffles:
    // part[(j*S + s)*R + f] = sum_{i in s} sign(j, i) * WT[f*n + i]. The draw's products are the sum of its S segments.
    // dynamic shared memory: seg signs, then R * nw warp partials (nw = blockDim / 32)
    extern __shared__ {REAL} sh[];
    const int j = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const long long seg = (n + S - 1) / S;
    const long long i0 = (long long)s * seg;
    const long long i1 = i0 + seg < n ? i0 + seg : n;
    {REAL}* sg = sh;
    const int nw = nt >> 5;
    {REAL}* wpart = sh + seg;
    for (long long i = i0 + tid; i < i1; i += nt) {
        unsigned long long z = seed + 0x9E3779B97F4A7C15ULL * (unsigned long long)((long long)j * n + i + 1);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        sg[i - i0] = (z & 1ULL) ? 1.0 : -1.0;
    }
    __syncthreads();
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int f = 0; f < R; ++f) {
        {REAL} acc = 0.0;
        for (long long i = i0 + tid; i < i1; i += nt) acc += sg[i - i0] * WT[(long long)f * n + i];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) wpart[f * nw + warp] = acc;
    }
    __syncthreads();
    for (int f = tid; f < R; f += nt) {
        {REAL} t = 0.0;
        for (int w = 0; w < nw; ++w) t += wpart[f * nw + w];
        part[((long long)j * S + s) * R + f] = t;
    }
}

extern "C" __global__ void column_null_fused(
        const {REAL}* __restrict__ Z, const {REAL}* __restrict__ cand_q, const {REAL}* __restrict__ curv_q,
        const {REAL}* __restrict__ norms, const unsigned char* __restrict__ ok, const int* __restrict__ gate_idx, const int n_gate,
        const int F1, const int c, const int m, const int rows, const {REAL} rr, const int k,
        {REAL}* __restrict__ max_gains, {REAL}* __restrict__ omnibus)
{
    // coalescing-ok: the forms are compacted on the host (gate_idx is arange), so thread g reads form g + 1 with unit stride in cand_q and Z; the
    // draw offset j * rows is uniform over the block.
    // one block per draw j. Z stacks [candidates (F1); curvature (c); design (m)] rows of the signed-residual products; the projected
    // products are Z_row - part_row . P (P = the design rows of Z, length m), the norm of the draw is rr - P.P, and the candidate shares,
    // the max over the gated forms of s_f - s_identity and the omnibus are reduced in shared memory. One launch, no intermediate arrays.
    extern __shared__ {REAL} sh[];
    const int j = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    {REAL}* P = sh;             // m values
    {REAL}* red = sh + m;       // nt values (reduction scratch)
    if (tid < m) P[tid] = Z[(long long)j * rows + (F1 + c + tid)];
    __syncthreads();
    {REAL} pp = 0.0;
    for (int q = 0; q < m; ++q) pp += P[q] * P[q];
    const {REAL} res = fmax(rr - pp, 1e-300);  // squared norm of the projected draw (q orthonormal)
    // identity share
    {REAL} s0 = 0.0;
    if (ok[0]) {
        {REAL} cr = Z[(long long)j * rows];
        for (int q = 0; q < m; ++q) cr -= cand_q[q * F1 + 0] * P[q];
        s0 = cr * cr / (fmax(norms[0], 1e-300) * res);
    }
    // gated forms: each thread takes forms strided by the block size
    {REAL} best = -1.0e300;
    for (int g = tid; g < n_gate; g += nt) {
        const int f = gate_idx[g] + 1;
        {REAL} sf = 0.0;
        if (ok[f]) {
            {REAL} cr = Z[(long long)j * rows + f];
            for (int q = 0; q < m; ++q) cr -= cand_q[(long long)q * F1 + f] * P[q];
            sf = cr * cr / (fmax(norms[f], 1e-300) * res);
        }
        const {REAL} gain = sf - s0;
        if (gain > best) best = gain;
    }
    red[tid] = best;
    __syncthreads();
    for (int step = nt / 2; step > 0; step >>= 1) {
        if (tid < step) red[tid] = fmax(red[tid], red[tid + step]);
        __syncthreads();
    }
    if (tid == 0) max_gains[j] = red[0];
    __syncthreads();
    // omnibus: sum of squares of the curvature products
    {REAL} om = 0.0;
    for (int ci = tid; ci < c; ci += nt) {
        {REAL} v = Z[(long long)j * rows + F1 + ci];
        for (int q = 0; q < m; ++q) v -= curv_q[(long long)ci * m + q] * P[q];
        om += v * v;
    }
    red[tid] = om;
    __syncthreads();
    for (int step = nt / 2; step > 0; step >>= 1) {
        if (tid < step) red[tid] += red[tid + step];
        __syncthreads();
    }
    if (tid == 0) omnibus[j] = c > 0 ? red[0] / res : 0.0;
}"""

_KERNEL: dict = {}
_CACHE_LOCK = threading.RLock()
#: draw_products_fused (signs generated and summed in one kernel) is measured slower than signed_draws + GEMM on this host (see the profile
#: note); kept as a version, not the default
PRODUCTS_FUSED = False
#: the reduction on one warp when the gate has at most 32 forms: measured within noise of the 256-thread block (1.44 against 1.49 ms median),
#: kept as a version, not the default
REDUCE_SMALL_BLOCK = False


def _modules(cp: Any, real: str) -> tuple:
    """The generation, product and reduction kernels, compiled once per criterion type (``real``: ``double`` or ``float``). The float module
    replaces the double type and the two tiny/huge literals that would underflow or overflow in float32."""
    with _CACHE_LOCK:
        key = ("mod", real)
        if key not in _KERNEL:
            src = _SRC.replace("{REAL}", real)
            if real == "float":
                src = src.replace("1e-300", "1e-30f").replace("1.0e300", "1.0e30f")
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _KERNEL[key] = (mod.get_function("signed_draws"), mod.get_function("draw_products_fused"), mod.get_function("column_null_fused"))
        return _KERNEL[key]  # type: ignore[no-any-return]


def column_draw_stats_dev(partialled: tuple, q: np.ndarray, r: np.ndarray, curvature: np.ndarray, gate: np.ndarray, seed: int) -> Any:
    """``draw(k, signs=None)`` -> ``(max_gains (k,), omnibus (k,))`` as host double arrays, the device version of the batch draw of
    ``_test_column``. ``partialled`` is ``_partialled(forms, x, q)`` (host). ``signs`` (``(n, k)`` of +-1) is given by the parity test, else the
    card draws the signs with the fused generator."""
    import cupy as cp
    from ._fe_gpu_batch._devices import crit_float_dtype
    # Intentional float64: statistic kept in double precision for the selection comparison
    dt = crit_float_dtype()  # the criterion type: float32 by default, float64 when the relaxation is off
    real = "float" if dt is cp.float32 else "double"
    # Intentional float64: statistic kept in double precision for the selection comparison
    NP = np.float32 if real == "float" else np.float64

    # Intentional float64: the null maxima and the omnibus are compared with float64 observed shares and p-values
    # only the identity and the gated forms enter the device products: the ungated columns were multiplied and never read (the GEMM is FP64,
    # the GeForce card runs it at 1/32 of the single rate, so its cost is the column count), and the compacted layout makes the gated
    # forms contiguous for the reduction (gate_idx becomes arange)
    gate_b = np.asarray(gate, dtype=bool)
    keep = np.concatenate([[0], 1 + np.flatnonzero(gate_b)]).astype(np.int64)
    # the host partials are float64: one upload of all candidate columns, then the gated gather and the criterion-type cast run on the card
    cand = cp.asarray(np.asarray(partialled[0], dtype=np.float64))[:, cp.asarray(keep)].astype(NP)  # Intentional float64: the twin's statistic is compared with the host at double precision; (n, 1 + gated), identity first
    norms = cp.asarray(np.asarray(partialled[1], dtype=NP)[keep])
    ok = cp.asarray(np.asarray(partialled[2], dtype=np.uint8)[keep])
    qd = cp.asarray(np.asarray(q, dtype=NP))  # (n, m), orthonormal
    rd = cp.asarray(np.asarray(r, dtype=NP))
    rr = float(cp.dot(rd, rd))
    curv = cp.asarray(np.asarray(curvature, dtype=NP))  # (n, c)
    # (n, 1 + forms + c + m): the right operand of the per-draw products, built by one concatenation (no transposed copies)
    stacked_T = cp.concatenate([cand, curv, qd], axis=1)
    m_design = int(qd.shape[1])
    cand_q = cand.T @ qd  # (1 + forms, m): the candidates' parts on the design, once per column
    cand_qT = cp.ascontiguousarray(cand_q.T)  # (m, 1 + forms): consecutive forms adjacent, so the reduction's loads coalesce
    curv_q = curv.T @ qd  # (c, m)
    gate_idx = cp.asarray(np.arange(int(gate_b.sum()), dtype=np.int32))
    n = int(rd.shape[0])
    F1 = int(cand.shape[1])
    n_curv = int(curv.shape[1])
    n_gate = int(gate_idx.shape[0])
    _gen, products, reduce_ = _modules(cp, real)  # _gen: signed_draws (the default sign draw feeds the GEMM); products: draw_products_fused
    n_rows = int(stacked_T.shape[1])
    # the card's own signs: the products of a draw are generated and summed in one kernel over segments of ~1024 rows, WT = stacked * r
    seg_target = 1024
    S = max(1, (n + seg_target - 1) // seg_target)
    seg_len = (n + S - 1) // S
    WT = cp.ascontiguousarray(stacked_T.T * rd[None, :])  # (rows, n)
    seed_u = np.uint64(int(seed) & 0xFFFFFFFFFFFF)

    def draw(k: int, signs: Optional[np.ndarray] = None) -> tuple:
        """``k`` null draws: the residual times the signs, projected off ``q``, scored against the candidates and the curvature."""
        k = int(k)
        if signs is None and PRODUCTS_FUSED:
            part = cp.empty((k, S, n_rows), dtype=dt)
            products_threads = threads_for(products, k * S)
            products((k, S), (products_threads,), (WT, np.int64(n), np.int32(n_rows), np.int32(S), seed_u, part),
                     shared_mem=8 * (seg_len + n_rows * (products_threads // 32)))
            ZT = part.sum(axis=1)  # (k, rows): the segments of each draw added in the fixed order of the axis
        else:
            if signs is None:
                signed = cp.empty((k, n), dtype=dt)
                gen_threads = threads_for(_gen, n * k)
                blocks = (n * k + gen_threads - 1) // gen_threads
                _gen((blocks,), (gen_threads,), (rd, np.int64(n), np.int64(k), seed_u, signed))
            else:
                signed = rd[None, :] * cp.asarray(np.asarray(signs, dtype=NP)).T  # (k, n), the layout of the signs given by the parity test
            ZT = signed @ stacked_T  # (k, 1 + gated + c + m): the products of every draw, one row per draw (forms contiguous for the reduction)
        max_gains = cp.empty(k, dtype=dt)
        omnibus = cp.empty(k, dtype=dt)
        threads = 32 if (REDUCE_SMALL_BLOCK and n_gate <= 32) else threads_for(reduce_, k)
        reduce_(
            (k,),
            (threads,),
            (
                ZT,
                cand_qT,
                curv_q,
                norms,
                ok,
                gate_idx,
                np.int32(n_gate),
                np.int32(F1),
                np.int32(n_curv),
                np.int32(m_design),
                np.int32(int(stacked_T.shape[1])),
                NP(rr),
                np.int32(k),
                max_gains,
                omnibus,
            ),
            shared_mem=8 * (m_design + threads),
        )
        # Intentional float64: statistic kept in double precision for the selection comparison
        return cp.asnumpy(max_gains).astype(np.float64), cp.asnumpy(omnibus).astype(np.float64)

    return draw


__all__ = ["column_draw_stats_dev", "column_null_device_chosen"]
