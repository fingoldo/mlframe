"""GPU twin of the diff-basis construction of ``_orthogonal_diff_basis_fe``: the pair difference, the affine domain map and every basis cell.

The host builds each (pair, degree) cell in three steps: ``_enumerate_diff_cells`` mean-fills the two source columns and takes their difference
(non-finite differences are filled with the mean of the finite ones), the basis ``fit`` maps the difference to its domain ``z`` (an affine map for
the bases of this module: fourier and pade standardise, the polynomial bases map to their interval), and ``_evaluate_basis_column`` evaluates the
one-hot cell of each degree on ``z``. The twin has one kernel per step:

* ``pair_diff_{REAL}`` / ``fill_nonfinite_{REAL}``: the mean-fill of the two sources and the difference; the fill of the non-finite differences.
* ``affine_domain_{REAL}``: ``z = (x - p0) / p1`` for every basis of a list, with ``p1 == 0`` mapping the column to ``z = 0`` (the degenerate fit of
  fourier and pade). The parameters are the host ``fit`` parameters (:func:`affine_params`).
* ``diff_basis_cells_{REAL}``: the one-hot cell of degree ``d`` of the four orthogonal polynomial families (probabilists' Hermite, Legendre,
  Chebyshev T, Laguerre), by their standard recurrences.
* ``nonpoly_cells_{REAL}``: the cells of fourier, rbf, sigmoid and pade (the layouts of ``hermite_fe._nonpoly_cells``), per cell with its
  parameters (see the existing ``hermite_fe._nonpoly_cells_gpu``).

Type-generic source: ``{REAL}`` is the value type, one compiled module per type. The polynomial ``fit`` (hermite z-score, legendre / chebyshev /
laguerre interval maps) stays on the host, which hands its ``z`` to :func:`diff_basis_cells_dev`.

Device memory: one source pair or one domain column per call (a column block of width one or two) and the (K, n) cells of the requested degrees; the non-polynomial cells go through the shared hermite_fe block builder, which owns its own column blocks.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from pyutilz.performance.gpu_hw_launch import block_size_for

import numpy as np
import threading

#: Basis codes of the polynomial cell kernel (the four orthogonal polynomial families).
BASIS_CODE = {"hermite": 0, "legendre": 1, "chebyshev": 2, "laguerre": 3}
#: Kind codes of the non-polynomial cell kernel.
NONPOLY_KIND = {"fourier": 0, "rbf": 1, "sigmoid": 2, "pade": 3}

_SRC = r"""
extern "C" __global__ void pair_diff_{REAL}(const {REAL}* __restrict__ a, const {REAL}* __restrict__ b, const long long n,
                                            const {REAL} a_fill, const {REAL} b_fill, {REAL}* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    {REAL} x = a[i];
    {REAL} y = b[i];
    if (!isfinite(x)) x = a_fill;
    if (!isfinite(y)) y = b_fill;
    out[i] = x - y;
}

extern "C" __global__ void fill_nonfinite_{REAL}(const {REAL}* __restrict__ d, const long long n, const {REAL} fill, {REAL}* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const {REAL} v = d[i];
    out[i] = isfinite(v) ? v : fill;
}

extern "C" __global__ void affine_domain_{REAL}(const {REAL}* __restrict__ x, const long long n, const long long K,
                                                const {REAL}* __restrict__ p0, const {REAL}* __restrict__ p1, {REAL}* __restrict__ out)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n * K) return;
    const long long k = idx / n;
    const {REAL} s = p1[k];
    out[idx] = (s > {REAL}(0.0)) ? (x[idx - k * n] - p0[k]) / s : {REAL}(0.0);
}

extern "C" __global__ void diff_basis_cells_{REAL}(
        const {REAL}* __restrict__ z, const long long n, const long long K, const int basis,
        const int* __restrict__ degree, {REAL}* __restrict__ out)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n * K) return;
    const long long k = idx / n;
    const long long r = idx - k * n;
    const {REAL} x = z[r];
    const int d = degree[k];
    {REAL} p_prev = {REAL}(1.0);
    {REAL} p = {REAL}(1.0);
    if (d > 0) {
        p = (basis == 3) ? ({REAL}(1.0) - x) : x;                                                    /* L_1 = 1 - x, P_1 = He_1 = T_1 = x */
        for (int j = 1; j < d; ++j) {
            {REAL} p_next;
            switch (basis) {
                case 0: p_next = x * p - {REAL}(j) * p_prev; break;                                        /* He_{j+1} */
                case 1: p_next = (({REAL}(2 * j + 1)) * x * p - {REAL}(j) * p_prev) / {REAL}(j + 1); break; /* P_{j+1} */
                case 2: p_next = {REAL}(2.0) * x * p - p_prev; break;                                       /* T_{j+1} */
                default: p_next = ((({REAL}(2 * j + 1)) - x) * p - {REAL}(j) * p_prev) / {REAL}(j + 1); break; /* L_{j+1} */
            }
            p_prev = p;
            p = p_next;
        }
    }
    out[idx] = p;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str, name: str) -> Any:
    """The kernel ``name`` compiled for ``real`` (``"double"`` or ``"float"``); one module per type holds every kernel of ``_SRC``."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            _MODULES_BY_REAL[real] = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",))
        return _MODULES_BY_REAL[real].get_function(f"{name}_{real}")


def _dtypes(cp: Any, real: str) -> tuple:
    """``(cupy dtype, numpy scalar type)`` of the value type ``real``."""
    # Intentional float64: the host statistics and the float64 module keep the double criterion; the ``float`` module serves the float32 criterion
    return (cp.float64, np.float64) if real == "double" else (cp.float32, np.float32)


def _launch(cp: Any, kern: Any, total: int, args: tuple) -> None:
    """Launch ``kern`` over ``total`` work items, block size from the device."""
    threads = block_size_for(kern, work_items=total)  # from the device (registers and shared memory of this kernel), not a literal
    kern(((total + threads - 1) // threads,), (threads,), args)


def _finite_mean(cp: Any, v: Any) -> float:
    """Mean of the finite entries of ``v``; 0.0 when there are none (the host fill)."""
    fin = cp.isfinite(v)
    return float(cp.where(fin, v, 0).sum() / max(int(fin.sum()), 1))


def pair_diff_dev(x_a: Any, x_b: Any, real: str = "double") -> Any:
    """Device array: ``x_a - x_b`` with each source's non-finite rows mean-filled by its finite mean, and the non-finite differences filled by the
    mean of the finite differences, as ``_enumerate_diff_cells`` does on the host."""
    import cupy as cp

    dtype, scal = _dtypes(cp, real)
    a = cp.ascontiguousarray(cp.asarray(x_a, dtype=dtype).ravel())
    b = cp.ascontiguousarray(cp.asarray(x_b, dtype=dtype).ravel())
    if a.shape != b.shape:
        raise ValueError("the two source columns differ in length")
    n = int(a.shape[0])
    out = cp.empty(n, dtype=dtype)
    if n == 0:
        return out
    a_fill = _finite_mean(cp, a) if not bool(cp.isfinite(a).all()) else 0.0
    b_fill = _finite_mean(cp, b) if not bool(cp.isfinite(b).all()) else 0.0
    _launch(cp, _kernel(cp, real, "pair_diff"), n, (a, b, cp.int64(n), scal(a_fill), scal(b_fill), out))
    if not bool(cp.isfinite(out).all()):
        d_fill = _finite_mean(cp, out)
        filled = cp.empty(n, dtype=dtype)
        _launch(cp, _kernel(cp, real, "fill_nonfinite"), n, (out, cp.int64(n), scal(d_fill), filled))
        out = filled
    return out


def affine_params(basis: str, params: Mapping[str, Any]) -> tuple:
    """``(p0, p1)`` of the affine domain map ``z = (x - p0) / p1`` of ``basis`` from the host ``fit`` parameters; ``(0, 0)`` for a degenerate fit
    (``z = 0``). The rbf and sigmoid domains are the identity ``(0, 1)``."""
    if basis == "fourier":
        return (0.0, 0.0) if params.get("degenerate") else (float(params["lo"]), float(params["span"]))
    if basis == "pade":
        return (0.0, 0.0) if params.get("degenerate") else (float(params["mean"]), float(params["std"]))
    if basis in ("rbf", "sigmoid"):
        return (0.0, 1.0)
    raise ValueError(f"basis {basis!r} has no affine domain map in the kernel; the polynomial fits stay on the host")


def domain_real(basis: str, real: str = "double") -> str:
    """The value type of the domain ``z`` of ``basis``: the host ``fit`` keeps the input dtype for fourier and casts to the float32 criterion
    dtype (``_crit_np_dtype``) for pade, rbf and sigmoid."""
    return real if basis == "fourier" else "float"


def affine_domain_dev(x: Any, params: Sequence[tuple], real: str = "double") -> Any:
    """``(K, n)`` device array: row ``k`` is ``(x - p0_k) / p1_k`` (``0`` where ``p1_k == 0``) for the ``(p0_k, p1_k)`` of ``params``, in the value
    type ``real`` (pass :func:`domain_real` of the basis)."""
    import cupy as cp

    dtype, scal = _dtypes(cp, real)
    x_d = cp.ascontiguousarray(cp.asarray(x, dtype=dtype).ravel())
    n = int(x_d.shape[0])
    K = len(params)
    out = cp.empty((K, n), dtype=dtype)
    if K == 0 or n == 0:
        return out
    # Intentional float64: host fit parameters are double; the device module casts them to its value type
    p0 = cp.asarray(np.asarray([float(p[0]) for p in params], dtype=np.float64).astype(scal))
    # Intentional float64: host fit parameters are double; the device module casts them to its value type
    p1 = cp.asarray(np.asarray([float(p[1]) for p in params], dtype=np.float64).astype(scal))
    _launch(cp, _kernel(cp, real, "affine_domain"), K * n, (x_d, cp.int64(n), cp.int64(K), p0, p1, out))
    return out


def diff_basis_cells_dev(z: Any, degrees: Sequence[int], basis: str, real: str = "double") -> Any:
    """``(K, n)`` device array: row ``k`` is the degree-``degrees[k]`` cell of the polynomial ``basis`` on the domain values ``z`` (the host ``fit``
    output), equal to ``_evaluate_basis_column``'s cell for the same ``z``."""
    import cupy as cp

    if basis not in BASIS_CODE:
        raise ValueError(f"basis {basis!r} has no polynomial cell in the kernel; use nonpoly_cells_dev for fourier, rbf, sigmoid and pade")
    if any(int(d) < 0 for d in degrees):
        raise ValueError("degrees must be non-negative")
    dtype, _ = _dtypes(cp, real)
    z_d = cp.ascontiguousarray(cp.asarray(z, dtype=dtype).ravel())
    n = int(z_d.shape[0])
    K = len(degrees)
    out = cp.empty((K, n), dtype=dtype)
    if K == 0 or n == 0:
        return out
    deg = cp.asarray(np.asarray([int(d) for d in degrees], dtype=np.int32))
    _launch(cp, _kernel(cp, real, "diff_basis_cells"), K * n, (z_d, cp.int64(n), cp.int64(K), cp.int32(BASIS_CODE[basis]), deg, out))
    return out


def nonpoly_cells_dev(M: Any, basis: str, degrees: Sequence[int]) -> "tuple | None":
    """``(cells (n, C), [(column, degree)] * C)`` of the non-polynomial ``basis`` on the device matrix ``M`` (n, K): the existing
    ``hermite_fe._nonpoly_cells_gpu.nonpoly_block_gpu`` (its cell kernel and parameter build are the device path; no second copy lives here)."""
    import cupy as cp

    from .hermite_fe.shared import nonpoly_block_gpu

    return nonpoly_block_gpu(cp, cp.asarray(M), basis, list(degrees))

__all__ = [
    "BASIS_CODE",
    "NONPOLY_KIND",
    "affine_domain_dev",
    "affine_params",
    "diff_basis_cells_dev",
    "domain_real",
    "nonpoly_cells_dev",
    "pair_diff_dev",
]
