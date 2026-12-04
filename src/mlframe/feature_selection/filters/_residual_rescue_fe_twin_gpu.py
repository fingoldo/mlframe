"""GPU twins of the least-squares solvers of ``_residual_rescue_fe``: ``_ols_solve`` (normal equations of a design) and ``_solve_normal_equations`` (a Gram system).

Three kernels, one module per type. ``gram_rhs`` forms ``A'A`` and ``A'B`` with one thread per output entry, each summing over the rows in double. ``jacobi_eig`` is a single block that diagonalises the symmetric Gram matrix with cyclic Jacobi rotations; the rotations are sequential, so thread 0 runs them on global scratch, and the eigenvalues and eigenvectors come out in double to round-off. ``coef_from_eig`` applies the host's rule: the directions with eigenvalue above ``1e-13`` times the largest are kept (for a well-conditioned Gram every direction passes, so the solve and the pseudo-inverse agree), and the solution is ``V diag(1/w) V' rhs`` over them. A Gram whose largest eigenvalue is not positive returns ``None``, and the caller runs the host ``lstsq``, as the host does on ``LinAlgError``.

Type-generic source: ``{REAL}`` is the type of the design and target; the Gram matrix, the eigen-decomposition and the coefficients are double (``acc_t``), because the Gram matrix squares the condition number of the design. Selection equivalence is the bar. The design goes up in row blocks of at most ``_BLOCK_BYTES`` and the partial Gram and right-hand side are added on the device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._device_blocks import item_blocks
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_BLOCK_BYTES = 256 << 20  # device bytes of one row block of the design and the target

_RANK_CUTOFF = 1e-13
_SWEEPS = 100
_SRC = r"""
typedef {ACC} acc_t; // Intentional float64: the Gram matrix squares the design's condition number, so it is formed and solved in 64-bit precision

extern "C" __global__ void gram_rhs(const {REAL}* __restrict__ A, const int rows, const int p, const {REAL}* __restrict__ B, const int t,
        acc_t* __restrict__ G, acc_t* __restrict__ R)
{
    const long long e = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long n_g = (long long)p * p;
    const long long n_r = (long long)p * t;
    if (e < n_g) {
        const int i = (int)(e / p), j = (int)(e - (long long)i * p);
        acc_t s = 0;
        for (int r = 0; r < rows; ++r) s += (acc_t)A[(long long)r * p + i] * (acc_t)A[(long long)r * p + j];
        G[e] = s;
    } else if (e < n_g + n_r) {
        const long long f = e - n_g;
        const int i = (int)(f / t), tt = (int)(f - (long long)i * t);
        acc_t s = 0;
        for (int r = 0; r < rows; ++r) s += (acc_t)A[(long long)r * p + i] * (acc_t)B[(long long)r * t + tt];
        R[f] = s;
    }
}

extern "C" __global__ void jacobi_eig(const acc_t* __restrict__ G_in, const int p, acc_t* __restrict__ M, acc_t* __restrict__ V,
        acc_t* __restrict__ w, int* __restrict__ info)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int i = 0; i < p * p; ++i) {
        M[i] = G_in[i];
        V[i] = (i / p == i % p) ? (acc_t)1 : (acc_t)0;
    }
    for (int sweep = 0; sweep < {SWEEPS}; ++sweep) {
        acc_t off = 0, diag = 0;
        for (int i = 0; i < p; ++i) {
            diag += M[i * p + i] * M[i * p + i];
            for (int j = 0; j < p; ++j) if (j != i) off += M[i * p + j] * M[i * p + j];
        }
        if (off <= (acc_t)1e-30 * diag || off == (acc_t)0) break;
        for (int pp = 0; pp < p - 1; ++pp) {
            for (int qq = pp + 1; qq < p; ++qq) {
                const acc_t apq = M[pp * p + qq];
                if (apq == (acc_t)0) continue;
                const acc_t app = M[pp * p + pp], aqq = M[qq * p + qq];
                const acc_t theta = (aqq - app) / ((acc_t)2 * apq);
                const acc_t sg = theta < (acc_t)0 ? (acc_t)-1 : (acc_t)1;
                const acc_t at = theta < (acc_t)0 ? -theta : theta;
                const acc_t tt = sg / (at + sqrt(theta * theta + (acc_t)1));
                const acc_t c = (acc_t)1 / sqrt(tt * tt + (acc_t)1);
                const acc_t s = tt * c;
                for (int k = 0; k < p; ++k) {
                    if (k == pp || k == qq) continue;
                    const acc_t akp = M[k * p + pp], akq = M[k * p + qq];
                    const acc_t nkp = c * akp - s * akq, nkq = s * akp + c * akq;
                    M[k * p + pp] = nkp; M[pp * p + k] = nkp;
                    M[k * p + qq] = nkq; M[qq * p + k] = nkq;
                }
                M[pp * p + pp] = c * c * app - (acc_t)2 * c * s * apq + s * s * aqq;
                M[qq * p + qq] = s * s * app + (acc_t)2 * c * s * apq + c * c * aqq;
                M[pp * p + qq] = (acc_t)0;
                M[qq * p + pp] = (acc_t)0;
                for (int k = 0; k < p; ++k) {
                    const acc_t vkp = V[k * p + pp], vkq = V[k * p + qq];
                    V[k * p + pp] = c * vkp - s * vkq;
                    V[k * p + qq] = s * vkp + c * vkq;
                }
            }
        }
    }
    acc_t wmax = 0;
    for (int i = 0; i < p; ++i) {
        w[i] = M[i * p + i];
        if (w[i] > wmax) wmax = w[i];
    }
    info[0] = wmax > (acc_t)0 ? 0 : -1;
}

extern "C" __global__ void coef_from_eig(const acc_t* __restrict__ V, const acc_t* __restrict__ w, const acc_t* __restrict__ R, const int p,
        const int t, const int* __restrict__ info, acc_t* __restrict__ coef)
{
    const long long e = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (e >= (long long)p * t || info[0] != 0) return;
    const int i = (int)(e / t), tt = (int)(e - (long long)i * t);
    acc_t wmax = 0;
    for (int k = 0; k < p; ++k) if (w[k] > wmax) wmax = w[k];
    acc_t s = 0;
    for (int k = 0; k < p; ++k) {
        if (!(w[k] > (acc_t)1e-13 * wmax)) continue;
        acc_t z = 0;
        for (int j = 0; j < p; ++j) z += V[j * p + k] * R[j * t + tt];
        s += V[i * p + k] * z / w[k];
    }
    coef[e] = s;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()
_NP_REAL = {"double": np.float64, "float": np.float32}  # Intentional float64: the double entry is the float64 criterion type
_MAX_SWEEPS = 100


def _kernels(cp: Any, real: str) -> dict:
    """The three kernels compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double").replace("{SWEEPS}", str(_MAX_SWEEPS))  # Intentional float64: accumulator type
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES[real] = {n: mod.get_function(n) for n in ("gram_rhs", "jacobi_eig", "coef_from_eig")}
        return _MODULES[real]  # type: ignore[no-any-return]


def _solve_from_gram(cp: Any, K: dict, G: Any, R: Any, p: int, t: int) -> "np.ndarray | None":
    """Coefficients ``(p, t)`` of the Gram system ``G w = R`` on the device, or ``None`` when the Gram matrix has no positive eigenvalue."""
    M = cp.zeros(p * p, dtype=cp.float64)  # Intentional float64: Jacobi work matrix
    V = cp.zeros(p * p, dtype=cp.float64)  # Intentional float64: eigenvectors
    w = cp.zeros(p, dtype=cp.float64)  # Intentional float64: eigenvalues
    info = cp.zeros(1, dtype=cp.int32)
    K["jacobi_eig"]((1,), (1,), (G, cp.int32(p), M, V, w, info))
    if int(info.get()[0]) != 0:
        return None
    coef = cp.zeros(p * t, dtype=cp.float64)  # Intentional float64: coefficients in double precision
    n_e = p * t
    tb = threads_for(K["coef_from_eig"], n_e)
    K["coef_from_eig"](((n_e + tb - 1) // tb,), (tb,), (V, w, R, cp.int32(p), cp.int32(t), info, coef))
    return coef.get().reshape(p, t)  # type: ignore[no-any-return]


def ols_solve_dev(A: np.ndarray, B: np.ndarray, real: str = "double") -> "np.ndarray | None":
    """Device twin of ``_ols_solve``: least-squares coefficients of the design ``A`` (rows, p) for ``B`` (rows,) or (rows, t).

    Returns ``None`` without a usable device, and when the Gram matrix is not positive definite on the eigen-decomposition (the caller then runs ``lstsq``).
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    K = _kernels(cp, real)
    A_h = A if hasattr(A, "shape") else np.asarray(A)
    B_h = B if hasattr(B, "shape") else np.asarray(B)
    rows, p = int(A_h.shape[0]), int(A_h.shape[1])
    B2 = B_h.reshape(rows, -1)
    t = int(B2.shape[1])
    G = cp.zeros(p * p, dtype=cp.float64)  # Intentional float64: Gram matrix in double precision
    R = cp.zeros(p * t, dtype=cp.float64)  # Intentional float64: right-hand side in double precision
    n_e = p * p + p * t
    tb = threads_for(K["gram_rhs"], n_e)
    # row blocks: the Gram and right-hand side are sums over rows, so the device holds at most _BLOCK_BYTES of the design and target at once and adds the partial sums
    for r0, r1 in item_blocks(cp, rows, (p + t) * np.dtype(_NP_REAL[real]).itemsize, _BLOCK_BYTES):
        Ad = cp.ascontiguousarray(cp.asarray(A_h[r0:r1], dtype=_NP_REAL[real]))
        Bd = cp.ascontiguousarray(cp.asarray(B2[r0:r1], dtype=_NP_REAL[real]))
        Gb = cp.empty(p * p, dtype=cp.float64)  # Intentional float64: Gram matrix in double precision
        Rb = cp.empty(p * t, dtype=cp.float64)  # Intentional float64: right-hand side in double precision
        K["gram_rhs"](((n_e + tb - 1) // tb,), (tb,), (Ad, cp.int32(r1 - r0), cp.int32(p), Bd, cp.int32(t), Gb, Rb))
        G += Gb
        R += Rb
    coef = _solve_from_gram(cp, K, G, R, p, t)
    if coef is None:
        return None
    return coef[:, 0] if B_h.ndim == 1 else coef

def solve_normal_equations_dev(G: np.ndarray, rhs: np.ndarray, real: str = "double") -> "np.ndarray | None":
    """Device twin of ``_solve_normal_equations``: the solution of ``G w = rhs`` for a symmetric Gram matrix ``G`` (p, p) and ``rhs`` (p,) or (p, t).

    Returns ``None`` without a usable device, and when the Gram matrix has no positive eigenvalue.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    K = _kernels(cp, real)
    Gh = cp.asarray(G, dtype=cp.float64)  # Intentional float64: the Gram matrix is solved in double precision
    p = Gh.shape[0]
    rs = cp.asarray(rhs, dtype=cp.float64)  # Intentional float64: as above
    rh = rs.reshape(p, -1)
    t = rh.shape[1]
    Gd = cp.ascontiguousarray(Gh).ravel()
    Rd = cp.ascontiguousarray(rh).ravel()
    coef = _solve_from_gram(cp, K, Gd, Rd, p, t)
    if coef is None:
        return None
    return coef[:, 0] if rs.ndim == 1 else coef
