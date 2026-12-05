"""GPU twin of the out-of-fold regression of the interaction credit (``_unary_credit_stats.fold_coefficients`` / ``fold_mae`` / ``_fold_sqerr_nb``).

For one column and one partner, every candidate form gives a design ``[base, f(x) block]`` whose base (intercept, other columns, the
partner's basis) is shared. The fold statistics of all forms are computed together: the Gram matrices of the training rows of each fold are
the totals minus the fold's own (as the host does), column-scaled, ridged by ``_GRAM_RIDGE`` and solved on the device; the out-of-fold absolute
and squared errors then come from the same coefficients. A form whose solve is not finite is reported as ``None`` and the caller takes the
host path for it (the host falls back to an SVD ``lstsq`` there).

Double precision throughout: the Gram and the solves decide the credit, so the critical dtype of the regression is kept (selection
equivalence with the host, checked in the parity test). The device path is four fused kernels (fold Gram and right-hand side, column-scaled
ridged LU solve, out-of-fold errors per row, fold reduction); designs wider than ``_MAX_W`` columns use the batched cupy chain.
"""

from __future__ import annotations

import os
from typing import Any

from ._ktc_fallback import ktc_device_chooser
from ._unary_credit_stats import _GRAM_RIDGE, OOF_FOLDS
import threading

#: rows x forms from which the batched fold fits run on the device by default. Measured on the 10000 x 5 fit (GTX 1050 Ti): the device batch made the fit 36.1 s against 30.4 s on the host
#: with the same selection, so the floor sits above any shape of that fit and the host loops run; ``MLFRAME_CREDIT_FOLDS_DEVICE=1`` forces the device, and a KTC sweep is needed before a default floor is set.
DEVICE_FALLBACK_ROWS = 10**12
#: no kernel-tuning entry yet: the floor above decides, as for the other modules without a tuned entry
_SPEC = None
folds_device_chosen = ktc_device_chooser(__name__, "credit_folds_backend", env="MLFRAME_CREDIT_FOLDS_DEVICE")

#: widest design (base plus block columns) the fused kernels take; the batched cupy chain serves wider designs
_MAX_W = 40  # the Gram kernel runs one output per thread: K(K+1)/2 + K <= 1024 threads
_ROW_BLOCK = 128  # threads per block of the row kernels (RB in _SRC)
_CHUNK = 32  # rows staged in shared memory per step of the Gram kernel (CHUNK in _SRC)
#: the Gram partials in float32 (the solve stays double). On by default: the selection of the continuous-target fits is identical to the
#: double Gram on the 6 cases of the credit-gram gate; ``MLFRAME_CREDIT_GRAM_F32=0`` restores the double Gram
_GRAM_ENV = os.environ.get("MLFRAME_CREDIT_GRAM_F32")
#: the forced Gram precision (``MLFRAME_CREDIT_GRAM_F32=1`` float32, ``0`` double), or None: the per-host KTC choice decides (float32 when untuned)
GRAM_FLOAT32 = None if _GRAM_ENV is None else _GRAM_ENV == "1"


def gram_is_float32(n: int, designs: int) -> bool:
    """Whether the Gram partials of this fit run in float32: the forced side, else the KTC choice for ``(n, designs)``."""
    if GRAM_FLOAT32 is not None:
        return GRAM_FLOAT32
    from ._fold_gram_precision_ktc import gram_variant

    return gram_variant(n, designs) == "float"
_ROW_SPLITS = 4  # row splits of the fold Gram (partials summed in fold_solve)

_SRC = r"""
#define CHUNK 32
#define RB 128
#ifndef GT
#define GT double  // type of the Gram and right-hand side partials: double, or float behind the selection gate
#endif

// Partial Gram matrix and right-hand side of every fold: grid (designs, folds, row splits), block of blockDim >= K(K+1)/2 + K threads,
// one output per thread (a pair of columns, or a column against the target). The rows of fold k are k, k + folds, ...; split s takes
// entries [s * per_split, (s + 1) * per_split) of them. Each step stages CHUNK rows in shared memory (dynamic: (CHUNK * K + CHUNK) doubles).
// dtype-ok: the launching function casts base, blocks and y to double (cp.asarray(dtype=double)) and allocates every output as double: the fold Gram solve is double precision by design
extern "C" __global__ void fold_gram(const double* __restrict__ base, const double* __restrict__ blocks, const double* __restrict__ y,
                                     const long long bstride, const int n, const int p, const int w, const int K, const int folds,
                                     const int m, const int per_split,
                                     GT* __restrict__ GP, GT* __restrict__ RP)
{
    extern __shared__ GT sh[];
    GT* shy = sh + CHUNK * K;
    const int f = blockIdx.x, k = blockIdx.y, s = blockIdx.z, S = gridDim.z;
    const double* bf = base + (long long)f * bstride;
    const double* bl = blocks + (long long)f * n * w;
    const int KK = K * (K + 1) / 2;
    const int nout = KK + K;
    const int i_lo = s * per_split;
    int i_hi = i_lo + per_split;
    if (i_hi > m) i_hi = m;
    const int q = threadIdx.x;
    const bool active = q < nout;
    int a = 0, b = -1;  // b == -1: the right-hand side entry a
    if (active) {
        if (q < KK) {
            int rem = q;
            while (rem >= K - a) { rem -= K - a; ++a; }
            b = a + rem;
        } else {
            a = q - KK;
        }
    }
    GT acc = 0.0;
    for (int c0 = i_lo; c0 < i_hi; c0 += CHUNK) {
        for (int idx = threadIdx.x; idx < CHUNK * K; idx += blockDim.x) {
            const int ii = idx / K, cc = idx - ii * K;
            const int i = c0 + ii;
            GT v = 0.0;
            if (i < i_hi) {
                const int r = k + folds * i;
                if (r < n) v = cc < p ? bf[(long long)r * p + cc] : bl[(long long)r * w + (cc - p)];
            }
            sh[idx] = v;
        }
        for (int ii = threadIdx.x; ii < CHUNK; ii += blockDim.x) {
            const int i = c0 + ii;
            const int r = k + folds * i;
            shy[ii] = (i < i_hi && r < n) ? y[r] : 0.0;
        }
        __syncthreads();
        const int lim = (i_hi - c0) < CHUNK ? (i_hi - c0) : CHUNK;
        if (active) {
            GT t = 0.0;
            if (b >= 0) {
                for (int ii = 0; ii < lim; ++ii) t += sh[ii * K + a] * sh[ii * K + b];
            } else {
                for (int ii = 0; ii < lim; ++ii) t += sh[ii * K + a] * shy[ii];
            }
            acc += t;
        }
        __syncthreads();
    }
    if (!active) return;
    const long long fks = ((long long)f * folds + k) * S + s;
    if (b >= 0) {
        GP[fks * K * K + a * K + b] = acc;
        GP[fks * K * K + b * K + a] = acc;
    } else {
        RP[fks * K + a] = acc;
    }
}

// Column-scaled, ridged training Gram of each fold (totals minus the fold's own) and its LU solve with partial pivoting: grid (designs, folds),
// block RB threads. The scaling and the elimination of each column run on all threads; the pivot search and the back substitution on thread 0.
// The arithmetic is the one of LAPACK's getrf/getrs on the host (same pivots, same order per entry).
// dtype-ok: the launching function casts base, blocks and y to double (cp.asarray(dtype=double)) and allocates every output as double: the fold Gram solve is double precision by design
extern "C" __global__ void fold_solve(const GT* __restrict__ GP, const GT* __restrict__ RP, const int K, const int folds,
                                      const int S, const double ridge, double* __restrict__ coef, unsigned char* __restrict__ okf)
{
    extern __shared__ double sA[];
    double* A = sA;  // K * K
    double* bv = sA + K * K;  // K
    double* sc = bv + K;  // K
    __shared__ int ok_sh;
    const int f = blockIdx.x, k = blockIdx.y;
    const long long fk = (long long)f * folds + k;
    // totals of the Gram and the right-hand side over all folds and splits, minus the fold's own (fixed reduction order)
    for (int e = threadIdx.x; e < K * K; e += blockDim.x) {
        double all = 0.0, own = 0.0;
        for (int g = 0; g < folds; ++g)
            for (int t = 0; t < S; ++t) {
                const double v = GP[(((long long)f * folds + g) * S + t) * K * K + e];
                all += v;
                if (g == k) own += v;
            }
        A[e] = all - own;
    }
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        double all = 0.0, own = 0.0;
        for (int g = 0; g < folds; ++g)
            for (int t = 0; t < S; ++t) {
                const double v = RP[(((long long)f * folds + g) * S + t) * K + i];
                all += v;
                if (g == k) own += v;
            }
        bv[i] = all - own;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const double d = A[i * K + i];
        sc[i] = sqrt(d > 1e-300 ? d : 1e-300);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < K * K; e += blockDim.x) {
        const int i = e / K, j = e - i * K;
        A[e] = A[e] / (sc[i] * sc[j]) + (i == j ? ridge : 0.0);
    }
    for (int i = threadIdx.x; i < K; i += blockDim.x) bv[i] = bv[i] / sc[i];
    if (threadIdx.x == 0) ok_sh = 1;
    __syncthreads();
    for (int c = 0; c < K; ++c) {
        if (threadIdx.x == 0 && ok_sh) {
            int piv = c;
            double best = fabs(A[c * K + c]);
            for (int r = c + 1; r < K; ++r) {
                const double v = fabs(A[r * K + c]);
                if (v > best) { best = v; piv = r; }
            }
            if (!(best > 0.0)) {
                ok_sh = 0;
            } else if (piv != c) {
                for (int j = 0; j < K; ++j) { const double t = A[c * K + j]; A[c * K + j] = A[piv * K + j]; A[piv * K + j] = t; }
                const double t = bv[c]; bv[c] = bv[piv]; bv[piv] = t;
            }
        }
        __syncthreads();
        if (!ok_sh) break;
        const double inv = 1.0 / A[c * K + c];
        for (int r = c + 1 + threadIdx.x; r < K; r += blockDim.x) {
            const double l = A[r * K + c] * inv;
            A[r * K + c] = l;
            for (int j = c + 1; j < K; ++j) A[r * K + j] -= l * A[c * K + j];
            bv[r] -= l * bv[c];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int ok = ok_sh;
        if (ok) {
            for (int i = K - 1; i >= 0; --i) {
                double s = bv[i];
                for (int j = i + 1; j < K; ++j) s -= A[i * K + j] * bv[j];
                bv[i] = s / A[i * K + i];
            }
            for (int i = 0; i < K; ++i) {
                const double c = bv[i] / sc[i];
                coef[fk * K + i] = c;
                if (!isfinite(c)) ok = 0;
            }
        }
        if (!ok) for (int i = 0; i < K; ++i) coef[fk * K + i] = nan("");
        okf[fk] = (unsigned char)ok;
    }
}

// Pointwise out-of-fold absolute and squared errors: row r is predicted by the model of its own fold r % folds.
// Grid (designs, ceil(n / RB)), one thread per row. The coefficients of the design are staged in shared memory (folds * K doubles). The
// rows of a block are contiguous in the row-major base (n, p) and blocks (n, w) arrays, so each block copies its two row chunks with
// unit-stride threads, then every thread sums the products of its own row in column order (the summation order of the host).
// dtype-ok: the launching function casts base, blocks and y to double (cp.asarray(dtype=double)) and allocates every output as double: the fold Gram solve is double precision by design
extern "C" __global__ void fold_errors(const double* __restrict__ base, const double* __restrict__ blocks, const double* __restrict__ y,
                                       const long long bstride, const int n, const int p, const int w, const int K, const int folds,
                                       const double* __restrict__ coef, double* __restrict__ AE, double* __restrict__ SE)
{
    extern __shared__ double sc[];
    double* sb = sc + folds * K;  // rows of base of this block: nb * p doubles
    double* sl = sb + blockDim.x * p;  // rows of blocks of this block: nb * w doubles
    const int f = blockIdx.x;
    for (int i = threadIdx.x; i < folds * K; i += blockDim.x) sc[i] = coef[(long long)f * folds * K + i];
    const int r0 = blockIdx.y * blockDim.x;
    const int nb = n - r0 < (int)blockDim.x ? n - r0 : (int)blockDim.x;  // rows of this block (the last block may be short)
    const double* bf = base + (long long)f * bstride + (long long)r0 * p;
    const double* bl = blocks + (long long)f * n * w + (long long)r0 * w;
    for (int i = threadIdx.x; i < nb * p; i += blockDim.x) sb[i] = bf[i];
    for (int i = threadIdx.x; i < nb * w; i += blockDim.x) sl[i] = bl[i];
    __syncthreads();
    if ((int)threadIdx.x >= nb) return;
    const int r = r0 + threadIdx.x;
    const int k = r % folds;
    double pred = 0.0;
    for (int c = 0; c < p; ++c) pred += sb[threadIdx.x * p + c] * sc[k * K + c];
    for (int c = 0; c < w; ++c) pred += sl[threadIdx.x * w + c] * sc[k * K + p + c];
    const double e = y[r] - pred;
    AE[(long long)f * n + r] = fabs(e);
    SE[(long long)f * n + r] = e * e;
}

// Mean absolute out-of-fold error of each fold: grid (designs, folds), block RB threads summing the fold's rows in a fixed order.
// dtype-ok: the launching function casts base, blocks and y to double (cp.asarray(dtype=double)) and allocates every output as double: the fold Gram solve is double precision by design
extern "C" __global__ void fold_mae(const double* __restrict__ AE, const int n, const int folds,
                                    double* __restrict__ mae)
{
    extern __shared__ double red[];
    const int f = blockIdx.x, k = blockIdx.y;
    double s = 0.0;
    for (int r = k + folds * threadIdx.x; r < n; r += folds * blockDim.x) s += AE[(long long)f * n + r];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const long long rows = (n - k + folds - 1) / folds;
        mae[((long long)f * folds) + k] = red[0] / (double)(rows > 0 ? rows : 1);
    }
}
"""

_KERNELS: "dict[Any, Any]" = {}
_CACHE_LOCK = threading.RLock()


def _kernel(name: str, gram: str = "double") -> Any:
    """The compiled kernel ``name`` for the Gram type ``gram`` (``double`` or ``float``), built once per type from ``_SRC``."""
    with _CACHE_LOCK:
        import cupy as cp

        key = (gram, name)
        if key not in _KERNELS:
            code = _SRC if gram == "double" else "#define GT float\n" + _SRC
            module = cp.RawModule(code=code, options=("--std=c++11",))
            for kn in ("fold_gram", "fold_solve", "fold_errors", "fold_mae"):
                _KERNELS[(gram, kn)] = module.get_function(kn)
        return _KERNELS[key]


def _fold_fits_fused(y_d: Any, base_d: Any, blocks_d: Any, folds: int, gram_float32: Any = None) -> tuple:
    """The four fused kernels of the device fold fits (see ``_SRC``); the same statistics as ``_fold_fits_cupy``."""
    import cupy as cp
    import numpy as np

    F, n, w = int(blocks_d.shape[0]), int(blocks_d.shape[1]), int(blocks_d.shape[2])
    p = int(base_d.shape[-1])
    K = p + w
    bstride = int(n * p) if base_d.ndim == 3 else 0
    m = -(-n // folds)
    S = _ROW_SPLITS
    per_split = -(-m // S)
    # Intentional float64: statistic kept in double precision for the selection comparison
    dt = cp.float64
    use_f32 = gram_is_float32(n, F) if gram_float32 is None else bool(gram_float32)
    gram = "float" if use_f32 else "double"  # the Gram partials; the solve and the errors stay in double
    GP = cp.empty((F, folds, S, K, K), dtype=cp.float32 if use_f32 else dt)
    RP = cp.empty((F, folds, S, K), dtype=cp.float32 if use_f32 else dt)
    coef = cp.empty((F, folds, K), dtype=dt)
    okf = cp.zeros((F, folds), dtype=cp.uint8)
    AE = cp.empty((F, n), dtype=dt)
    SE = cp.empty((F, n), dtype=dt)
    mae = cp.empty((F, folds), dtype=dt)
    block = _ROW_BLOCK
    nout = K * (K + 1) // 2 + K
    gram_block = max(32, -(-nout // 32) * 32)
    # shared memory: the staged row chunk and its targets (fold_gram); the matrix, the vectors of one solve (fold_solve)
    _kernel("fold_gram", gram)(
        (F, folds, S),
        (gram_block,),
        (base_d, blocks_d, y_d, np.int64(bstride), n, p, w, K, folds, m, per_split, GP, RP),
        shared_mem=(_CHUNK * K + _CHUNK) * 8,
    )
    # Intentional float64: statistic kept in double precision for the selection comparison
    _kernel("fold_solve", gram)((F, folds), (block,), (GP, RP, K, folds, S, np.float64(_GRAM_RIDGE), coef, okf), shared_mem=(K * K + 2 * K) * 8)
    _kernel("fold_errors")(
        (F, -(-n // block)),
        (block,),
        (base_d, blocks_d, y_d, np.int64(bstride), n, p, w, K, folds, coef, AE, SE),
        shared_mem=(folds * K + block * K) * 8,
    )
    _kernel("fold_mae")((F, folds), (block,), (AE, n, folds, mae), shared_mem=block * 8)
    finite = okf.astype(cp.bool_).all(axis=1)
    return mae, SE, finite


def _fold_fits_cupy(y_d: Any, base_d: Any, blocks_d: Any, folds: int) -> tuple:
    """The batched cupy chain (Gram, RHS, batched solve, predictions) for designs too wide for the fused kernels."""
    import cupy as cp

    n = int(y_d.shape[0])
    F = int(blocks_d.shape[0])
    p = int(base_d.shape[-1])
    base_f = base_d if base_d.ndim == 3 else cp.broadcast_to(base_d[None], (F, n, p))  # a base per design (forms of several partners) or one shared base
    D = cp.concatenate([base_f, blocks_d], axis=2)  # (F, n, K)
    K = int(D.shape[2])
    rows = cp.arange(n)
    # Intentional float64: statistic kept in double precision for the selection comparison
    M = cp.stack([(rows % folds == f).astype(cp.float64) for f in range(folds)])  # (folds, n): the test fold of each row
    # The fold of row ``r`` is ``r % folds``: with the rows padded to ``m * folds`` (zero rows add nothing to a Gram or a right-hand side), row ``i * folds + f`` is entry ``i`` of fold ``f``,
    # so every fold's Gram is one batched matmul over the reshaped rows (no (F, folds, n, K) intermediate, one GEMM batch of F * folds products).
    m = -(-n // folds)
    pad = m * folds - n
    D_pad = cp.pad(D, ((0, 0), (0, pad), (0, 0)))
    y_pad = cp.pad(y_d, (0, pad))
    Dr = D_pad.reshape(F, m, folds, K).transpose(0, 2, 1, 3)  # (F, folds, m, K)
    Dr_t = Dr.transpose(0, 1, 3, 2)  # (F, folds, K, m)
    gram_fold = cp.matmul(Dr_t, Dr)  # (F, folds, K, K) Gram of each test fold
    yr = y_pad.reshape(m, folds).T  # (folds, m)
    rhs_fold = cp.matmul(Dr_t, yr[None, :, :, None])[..., 0]  # (F, folds, K)
    gram_all = gram_fold.sum(axis=1)  # (F, K, K)
    rhs_all = rhs_fold.sum(axis=1)  # (F, K)
    gram = gram_all[:, None] - gram_fold  # training Gram of each fold
    b = rhs_all[:, None] - rhs_fold
    diag = cp.einsum("Ffkk->Ffk", gram)
    scale = cp.sqrt(cp.maximum(diag, 1e-300))
    # Intentional float64: the credit regression and its fold statistics are kept in double precision
    scaled = gram / (scale[..., :, None] * scale[..., None, :]) + _GRAM_RIDGE * cp.eye(K, dtype=cp.float64)
    coef = cp.linalg.solve(scaled, (b / scale)[..., None])[..., 0] / scale  # (F, folds, K)
    finite = cp.isfinite(coef).all(axis=(1, 2))
    pred = cp.einsum("Frk,Ffk->Ffr", D, coef)  # (F, folds, n): every fold's model on every row
    err = y_d[None, None, :] - pred
    in_fold = M[None]  # (1, folds, n)
    counts = cp.maximum(M.sum(axis=1), 1.0)  # (folds,)
    mae = cp.sum(in_fold * cp.abs(err), axis=2) / counts[None]  # (F, folds)
    sqerr = cp.sum(in_fold * err * err, axis=1)  # (F, n): each row's own fold model
    return mae, sqerr, finite


def fold_fits_dev(y_d: Any, base_d: Any, blocks_d: Any, folds: int = OOF_FOLDS, gram_float32: Any = None) -> tuple:
    """``(mae, sqerr, ok)`` of the out-of-fold fits of ``F`` designs ``[base, blocks[f]]`` on the device.

    ``y_d`` ``(n,)``, ``base_d`` ``(n, p)`` shared by every form or ``(F, n, p)`` per design, ``blocks_d`` ``(F, n, w)``. Returns ``mae`` ``(F, folds)`` (the mean absolute out-of-fold error per fold, rows ``r`` with ``r % folds == f`` are fold ``f``),
    ``sqerr`` ``(F, n)`` (the pointwise out-of-fold squared error) and ``ok`` ``(F,)`` booleans (False where a fold's solve was not finite)."""
    import cupy as cp

    # Intentional float64: the Gram decomposition and the fold errors decide the credit; kept in double precision on the device
    y_d = cp.ascontiguousarray(cp.asarray(y_d, dtype=cp.float64))
    # Intentional float64: the credit regression and its fold statistics are kept in double precision
    base_d = cp.ascontiguousarray(cp.asarray(base_d, dtype=cp.float64))
    # Intentional float64: the credit regression and its fold statistics are kept in double precision
    blocks_d = cp.ascontiguousarray(cp.asarray(blocks_d, dtype=cp.float64))
    K = int(base_d.shape[-1]) + int(blocks_d.shape[2])
    if K <= _MAX_W:
        return _fold_fits_fused(y_d, base_d, blocks_d, folds, gram_float32)
    return _fold_fits_cupy(y_d, base_d, blocks_d, folds)


__all__ = ["fold_fits_dev"]
