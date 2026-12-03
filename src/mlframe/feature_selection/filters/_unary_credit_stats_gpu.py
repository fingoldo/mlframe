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

Double precision throughout: the null maxima are compared with float64 observed shares and p-values.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._ktc_fallback import ktc_device_chooser

#: rows x candidates from which the device draws run by default (floor of the device decision). Set above the shapes of the 10000 x 5 fit
#: until a KTC sweep measures the crossover on this kernel.
DEVICE_FALLBACK_ROWS = 10**12
#: no kernel-tuning entry yet: the floor above decides, as for the other modules without a tuned entry
_SPEC = None
column_null_device_chosen = ktc_device_chooser(__name__, "credit_column_null_backend", env="MLFRAME_CREDIT_COLUMN_DEVICE")

_SRC = r"""
extern "C" __global__ void signed_draws(const double* __restrict__ r, const long long n, const long long k,
                                        const unsigned long long seed, double* __restrict__ out)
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

extern "C" __global__ void column_null_fused(
        const double* __restrict__ Z, const double* __restrict__ cand_q, const double* __restrict__ curv_q,
        const double* __restrict__ norms, const unsigned char* __restrict__ ok, const int* __restrict__ gate_idx, const int n_gate,
        const int F1, const int c, const int m, const int rows, const double rr, const int k,
        double* __restrict__ max_gains, double* __restrict__ omnibus)
{
    // one block per draw j. Z stacks [candidates (F1); curvature (c); design (m)] rows of the signed-residual products; the projected
    // products are Z_row - part_row . P (P = the design rows of Z, length m), the norm of the draw is rr - P.P, and the candidate shares,
    // the max over the gated forms of s_f - s_identity and the omnibus are reduced in shared memory. One launch, no intermediate arrays.
    extern __shared__ double sh[];
    const int j = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    double* P = sh;             // m values
    double* red = sh + m;       // nt values (reduction scratch)
    if (tid < m) P[tid] = Z[(long long)j * rows + (F1 + c + tid)];
    __syncthreads();
    double pp = 0.0;
    for (int q = 0; q < m; ++q) pp += P[q] * P[q];
    const double res = fmax(rr - pp, 1e-300);  // squared norm of the projected draw (q orthonormal)
    // identity share
    double s0 = 0.0;
    if (ok[0]) {
        double cr = Z[(long long)j * rows];
        for (int q = 0; q < m; ++q) cr -= cand_q[q * F1 + 0] * P[q];
        s0 = cr * cr / (fmax(norms[0], 1e-300) * res);
    }
    // gated forms: each thread takes forms strided by the block size
    double best = -1.0e300;
    for (int g = tid; g < n_gate; g += nt) {
        const int f = gate_idx[g] + 1;
        double sf = 0.0;
        if (ok[f]) {
            double cr = Z[(long long)j * rows + f];
            for (int q = 0; q < m; ++q) cr -= cand_q[(long long)q * F1 + f] * P[q];
            sf = cr * cr / (fmax(norms[f], 1e-300) * res);
        }
        const double gain = sf - s0;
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
    double om = 0.0;
    for (int ci = tid; ci < c; ci += nt) {
        double v = Z[(long long)j * rows + F1 + ci];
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
_THREADS = 256


def _modules(cp: Any) -> tuple:
    """The generation and reduction kernels, compiled once (double precision; one module)."""
    if "mod" not in _KERNEL:
        mod = cp.RawModule(code=_SRC, options=("--std=c++14",))
        _KERNEL["mod"] = (mod.get_function("signed_draws"), mod.get_function("column_null_fused"))
    return _KERNEL["mod"]


def column_draw_stats_dev(partialled: tuple, q: np.ndarray, r: np.ndarray, curvature: np.ndarray, gate: np.ndarray, seed: int) -> Any:
    """``draw(k, signs=None)`` -> ``(max_gains (k,), omnibus (k,))`` as host float64 arrays, the device version of the batch draw of
    ``_test_column``. ``partialled`` is ``_partialled(forms, x, q)`` (host). ``signs`` (``(n, k)`` of +-1) is given by the parity test, else the
    card draws the signs with the fused generator."""
    import cupy as cp

    # Intentional float64: the null maxima and the omnibus are compared with float64 observed shares and p-values
    cand = cp.asarray(np.asarray(partialled[0], dtype=np.float64))  # (n, 1 + forms), identity first, centred and partialled
    norms = cp.asarray(np.asarray(partialled[1], dtype=np.float64))
    ok = cp.asarray(np.asarray(partialled[2], dtype=np.uint8))
    qd = cp.asarray(np.asarray(q, dtype=np.float64))  # (n, m), orthonormal
    qT = cp.ascontiguousarray(qd.T)  # (m, n)
    rd = cp.asarray(np.asarray(r, dtype=np.float64))
    rr = float(cp.dot(rd, rd))
    curv = cp.asarray(np.asarray(curvature, dtype=np.float64))  # (n, c)
    candT = cp.ascontiguousarray(cand.T)  # (1 + forms, n)
    curvT = cp.ascontiguousarray(curv.T)  # (c, n)
    stacked = cp.ascontiguousarray(cp.concatenate([candT, curvT, qT], axis=0))  # (1 + forms + c + m, n): one GEMM per batch over the signed residuals
    stacked_T = cp.ascontiguousarray(stacked.T)  # (n, 1 + forms + c + m): the right operand of the per-draw products # (n, rows): the right operand of the per-draw products
    m_design = int(qd.shape[1])
    cand_q = candT @ qd  # (1 + forms, m): the candidates' parts on the design, once per column
    cand_qT = cp.ascontiguousarray(cand_q.T)  # (m, 1 + forms): consecutive forms adjacent, so the reduction's loads coalesce
    curv_q = curvT @ qd  # (c, m)
    gate_idx = cp.asarray(np.flatnonzero(np.asarray(gate, dtype=bool)).astype(np.int32))
    n = int(rd.shape[0])
    F1 = int(cand.shape[1])
    n_curv = int(curv.shape[1])
    n_gate = int(gate_idx.shape[0])
    gen, reduce_ = _modules(cp)

    def draw(k: int, signs: Optional[np.ndarray] = None) -> tuple:
        """``k`` null draws: the residual times the signs, projected off ``q``, scored against the candidates and the curvature."""
        k = int(k)
        if signs is None:
            signed = cp.empty((k, n), dtype=cp.float64)
            blocks = (n * k + _THREADS - 1) // _THREADS
            gen((blocks,), (_THREADS,), (rd, np.int64(n), np.int64(k), np.uint64(int(seed) & 0xFFFFFFFFFFFF), signed))
        else:
            signed = rd[None, :] * cp.asarray(np.asarray(signs, dtype=np.float64)).T  # (k, n), the same layout as the card draw
        ZT = signed @ stacked_T  # (k, 1 + forms + c + m): the products of every draw, one row per draw (forms contiguous for the reduction)
        max_gains = cp.empty(k, dtype=cp.float64)
        omnibus = cp.empty(k, dtype=cp.float64)
        threads = _THREADS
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
                np.float64(rr),
                np.int32(k),
                max_gains,
                omnibus,
            ),
            shared_mem=8 * (m_design + threads),
        )
        return cp.asnumpy(max_gains), cp.asnumpy(omnibus)

    return draw


__all__ = ["column_draw_stats_dev", "column_null_device_chosen"]
