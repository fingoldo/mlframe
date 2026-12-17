"""Device twin of the non-polynomial basis cells (fourier, rbf, sigmoid, pade) of ``_nonpoly_cells``.

Win axis: one launch builds every ``(column, basis, degree)`` cell of a column block, a thread per output element, so it wins wherever the host loop builds a vector per cell (a hundred columns of 100000
rows: milliseconds against seconds); it loses on frames of a few thousand rows where the launch cost dominates (the caller's KTC dispatch decides).

The per-column fit statistics are computed on the device from the (finite) column block: fourier needs the column range, pade the mean and standard deviation, rbf and sigmoid the nine quantile centres /
thresholds (a column sort and the linear interpolation numpy's ``quantile`` uses) plus the Silverman bandwidth / the interquantile slope. Float64 values are evaluated in double; float32 values
in float with a double centring and a double fourier phase (version 3, ``_SRC_F32_V3``, the per-cell scale precomputed; ``MLFRAME_NONPOLY_V2=1`` restores version 2, ``_SRC_F32``, and
``MLFRAME_NONPOLY_ACC64=1`` the double cells).
"""

from __future__ import annotations

import math
import logging
import threading
from typing import Any

import numpy as np

from pyutilz.performance.gpu_hw_launch import block_size_for

from mlframe.feature_selection.filters._operand_scope_memo import memoised
from mlframe.feature_selection.filters._raw_module_cache import RawModuleCache

from ._nonpoly_cells import MAX_CENTRE_DEGREE, NONPOLY_BASES
from mlframe.feature_selection.filters._device_sort_safe import device_argsort, device_sort  # noqa: F401  (thrust aborts the process on a short pool)

logger = logging.getLogger(__name__)

_KIND = {"fourier": 0, "rbf": 1, "sigmoid": 2, "pade": 3}

_SRC = r"""
extern "C" __global__ void nonpoly_cells(const {REAL}* __restrict__ x, const {ACC}* __restrict__ par, const int* __restrict__ cell_col, const int* __restrict__ cell_kind,
                                         const int* __restrict__ cell_deg, const long long n, const int K, const int C, {REAL}* __restrict__ out) {
    const {ACC} two_pi = 6.283185307179586476925286766559;
    // The cell parameters of a block are staged once in shared memory when there are at most 256 cells (the common case); above that the
    // block reads them from global memory. The branch is uniform in the block.
    __shared__ int s_col[256], s_kind[256], s_deg[256];
    __shared__ {ACC} s_p0[256], s_p1[256];
    const bool staged = C <= 256;
    if (staged) {
        for (int t = threadIdx.x; t < C; t += blockDim.x) {
            s_col[t] = cell_col[t]; s_kind[t] = cell_kind[t]; s_deg[t] = cell_deg[t];
            s_p0[t] = par[4 * t]; s_p1[t] = par[4 * t + 1];
        }
        __syncthreads();
    }
    // 64-bit cell index: the output has n * C entries, which passes 2^32 for a wide block of a large frame.
    const unsigned long long UC = (unsigned long long)C;
    const unsigned long long total = (unsigned long long)n * UC;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (unsigned long long)gridDim.x * blockDim.x) {
        const unsigned long long i = idx / UC;
        const int c = (int)(idx - i * UC);
        const int col = staged ? s_col[c] : cell_col[c];
        const {ACC} v = ({ACC})x[i * K + col];
        const {ACC} p0 = staged ? s_p0[c] : par[4 * c];
        const {ACC} p1 = staged ? s_p1[c] : par[4 * c + 1];
        const int d = staged ? s_deg[c] : cell_deg[c];
        {ACC} r = 0.0;
        switch (staged ? s_kind[c] : cell_kind[c]) {
        case 0: {   // fourier: p0 = lo, p1 = span (0 marks a degenerate column, z = 0)
            const {ACC} z = p1 > 0.0 ? (v - p0) / p1 : 0.0;
            const int k = (d + 1) / 2;
            const {ACC} ang = two_pi * ({ACC})k * z;
            r = (d & 1) ? sin(ang) : cos(ang);
            break;
        }
        case 1: {   // rbf: p0 = centre, p1 = 1 / bandwidth^2
            const {ACC} dz = v - p0;
            r = exp(-dz * dz * p1);
            break;
        }
        case 2: {   // sigmoid: p0 = threshold, p1 = slope; the sign-split form never overflows exp
            const {ACC} arg = p1 * (v - p0);
            if (arg >= 0.0) { r = 1.0 / (1.0 + exp(-arg)); } else { const {ACC} e = exp(arg); r = e / (1.0 + e); }
            break;
        }
        default: {  // pade: p0 = mean, p1 = std (0 marks a degenerate column); 1 / (1 + z^d), zero within 1e-3 of a pole
            const {ACC} z = p1 > 0.0 ? (v - p0) / p1 : 0.0;
            {ACC} den = 1.0;
            {ACC} zp = 1.0;
            for (int t = 0; t < d; ++t) zp *= z;
            den = 1.0 + zp;
            r = fabs(den) < 1e-3 ? 0.0 : 1.0 / den;
        }
        }
        out[idx] = ({REAL})r;
    }
}
"""

# Version 2 for float32 values: the transcendentals (sin, cos, exp) and the pade power run in float; the card runs double at a thirtysecond of the float rate,
# and the double cells were a third of the basis router's device time. Only the centring ``v - p0`` stays double (a float centre rounds by 0.06 at 1e6, which
# a narrow sigmoid amplifies), and the fourier phase ``k * z`` is reduced to [-0.5, 0.5] in double before ``sinpif`` / ``cospif``, so the angle error stays near a
# float ulp. The per-cell scale is precomputed: fourier 1 / span, rbf sqrt(1 / bandwidth^2), sigmoid the slope, pade 1 / std (0 keeps the degenerate rule).
_SRC_F32 = r"""
__device__ __forceinline__ {ACC} cell_scale(const int kind, const {ACC} p1) {
    if (kind == 1) return sqrt(p1);
    if (kind == 2) return p1;
    return p1 > 0.0 ? 1.0 / p1 : 0.0;
}

extern "C" __global__ void nonpoly_cells(const {REAL}* __restrict__ x, const {ACC}* __restrict__ par, const int* __restrict__ cell_col, const int* __restrict__ cell_kind,
                                         const int* __restrict__ cell_deg, const long long n, const int K, const int C, {REAL}* __restrict__ out) {
    __shared__ int s_col[256], s_kind[256], s_deg[256];
    __shared__ {ACC} s_p0[256], s_sc[256];
    const bool staged = C <= 256;
    if (staged) {
        for (int t = threadIdx.x; t < C; t += blockDim.x) {
            s_col[t] = cell_col[t]; s_kind[t] = cell_kind[t]; s_deg[t] = cell_deg[t];
            s_p0[t] = par[4 * t]; s_sc[t] = cell_scale(cell_kind[t], par[4 * t + 1]);
        }
        __syncthreads();
    }
    const unsigned long long UC = (unsigned long long)C;
    const unsigned long long total = (unsigned long long)n * UC;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (unsigned long long)gridDim.x * blockDim.x) {
        const unsigned long long i = idx / UC;
        const int c = (int)(idx - i * UC);
        const int kind = staged ? s_kind[c] : cell_kind[c];
        const int col = staged ? s_col[c] : cell_col[c];
        const int d = staged ? s_deg[c] : cell_deg[c];
        const {ACC} p0 = staged ? s_p0[c] : par[4 * c];
        const {ACC} sc = staged ? s_sc[c] : cell_scale(kind, par[4 * c + 1]);
        const {ACC} dv = ({ACC})x[i * K + col] - p0;
        {REAL} r;
        switch (kind) {
        case 0: {   // fourier: sin / cos of 2 pi k z with z = (v - lo) / span; the phase k z is reduced in {ACC}
            const {ACC} u = ({ACC})((d + 1) / 2) * (dv * sc);
            const {REAL} t = ({REAL})(2.0 * (u - rint(u)));
            r = (d & 1) ? sinpif(t) : cospif(t);
            break;
        }
        case 1: {   // rbf: exp(-((v - centre) / bandwidth)^2)
            const {REAL} tt = ({REAL})dv * ({REAL})sc;
            r = expf(-tt * tt);
            break;
        }
        case 2: {   // sigmoid, the sign-split form that never overflows exp
            const {REAL} arg = ({REAL})dv * ({REAL})sc;
            if (arg >= 0.0f) { r = 1.0f / (1.0f + expf(-arg)); } else { const {REAL} e = expf(arg); r = e / (1.0f + e); }
            break;
        }
        default: {  // pade: 1 / (1 + z^d), zero within 1e-3 of a pole
            const {REAL} z = ({REAL})dv * ({REAL})sc;
            {REAL} zp = 1.0f;
            for (int t = 0; t < d; ++t) zp *= z;
            const {REAL} den = 1.0f + zp;
            r = fabsf(den) < 1e-3f ? 0.0f : 1.0f / den;
        }
        }
        out[idx] = r;
    }
}
"""

# Version 3 for float32 values (the default): the cell arithmetic of version 2, with the per-cell scale read from the spare parameter slot ``par[4 * c + 2]``, which the launcher fills with
# ``cell_scale`` once per cell, and no shared-memory staging. Win axis: every shape; version 2 recomputed the scale per ELEMENT above 256 cells (a double sqrt for rbf, a double division for
# fourier and pade) and its staging arrays (7 KB of shared memory per block) cut the occupancy below that. Measured at 30000 rows, degrees 2-3, GTX 1050 Ti: 882 cells rbf 9.4 -> 4.2 ms,
# fourier 10.5 -> 6.7 ms, pade 8.1 -> 4.6 ms; 140 cells rbf 1.39 -> 0.68 ms, fourier 1.70 -> 1.10 ms. The values are those of version 2 bit for bit (the same double sqrt / division, once).
_SRC_F32_V3 = r"""
extern "C" __global__ void nonpoly_cells(const {REAL}* __restrict__ x, const {ACC}* __restrict__ par, const int* __restrict__ cell_col, const int* __restrict__ cell_kind,
                                         const int* __restrict__ cell_deg, const long long n, const int K, const int C, {REAL}* __restrict__ out) {
    const unsigned long long UC = (unsigned long long)C;
    const unsigned long long total = (unsigned long long)n * UC;
    const bool narrow = total < 4294967296ULL;   // a 32-bit split of the index: the 64-bit division is emulated (dozens of instructions per element)
    for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long i;
        int c;
        if (narrow) { const unsigned int ui = (unsigned int)idx / (unsigned int)C; i = ui; c = (int)((unsigned int)idx - ui * (unsigned int)C); }
        else { i = idx / UC; c = (int)(idx - i * UC); }
        const int kind = cell_kind[c];
        const int col = cell_col[c];
        const int d = cell_deg[c];
        const {ACC} p0 = par[4 * c];
        const {ACC} sc = par[4 * c + 2];
        const {ACC} dv = (({ACC})x[i * K + col] - p0) - par[4 * c + 3];   // slot 3: the low part of the centre when {ACC} is the 32-bit type (0 for the 64-bit one)
        {REAL} r;
        switch (kind) {
        case 0: {   // fourier: sin / cos of 2 pi k z with z = (v - lo) / span; the phase k z is reduced in {ACC}
            const {ACC} u = ({ACC})((d + 1) / 2) * (dv * sc);
            const {REAL} t = ({REAL})(({ACC})2.0 * (u - rint(u)));
            r = (d & 1) ? sinpif(t) : cospif(t);
            break;
        }
        case 1: {   // rbf: exp(-((v - centre) / bandwidth)^2)
            const {REAL} tt = ({REAL})dv * ({REAL})sc;
            r = expf(-tt * tt);
            break;
        }
        case 2: {   // sigmoid, the sign-split form that never overflows exp
            const {REAL} arg = ({REAL})dv * ({REAL})sc;
            if (arg >= 0.0f) { r = 1.0f / (1.0f + expf(-arg)); } else { const {REAL} e = expf(arg); r = e / (1.0f + e); }
            break;
        }
        default: {  // pade: 1 / (1 + z^d), zero within 1e-3 of a pole
            const {REAL} z = ({REAL})dv * ({REAL})sc;
            {REAL} zp = 1.0f;
            for (int t = 0; t < d; ++t) zp *= z;
            const {REAL} den = 1.0f + zp;
            r = fabsf(den) < 1e-3f ? 0.0f : 1.0f / den;
        }
        }
        out[idx] = r;
    }
}
"""

_MODULES_BY_REAL = {
    "double": RawModuleCache(_SRC.replace("{REAL}", "double").replace("{ACC}", "double")),
    "float_v3": RawModuleCache(_SRC_F32_V3.replace("{REAL}", "float").replace("{ACC}", "double")),
    # version 3 with the centring, the phase and the scale in float (the default under the float32 criterion dtype: no double arithmetic per element; ``acc_dtype``)
    "float_v3_accf": RawModuleCache(_SRC_F32_V3.replace("{REAL}", "float").replace("{ACC}", "float")),
    "float": RawModuleCache(_SRC_F32.replace("{REAL}", "float").replace("{ACC}", "double")),  # version 2, under MLFRAME_NONPOLY_V2=1
    "float_acc64": RawModuleCache(
        _SRC.replace("{REAL}", "float").replace("{ACC}", "double")
    ),  # version 1 of the float cells (double arithmetic), the reference
}


def _acc64_forced() -> bool:
    """Whether ``MLFRAME_NONPOLY_ACC64=1`` asks for version 1 of the float32 cells (double arithmetic throughout)."""
    import os

    return os.environ.get("MLFRAME_NONPOLY_ACC64", "0").strip().lower() in ("1", "true", "on", "yes")


def _v2_forced() -> bool:
    """Whether ``MLFRAME_NONPOLY_V2=1`` asks for version 2 of the float32 cells (the scale computed per element, the parameters staged in shared memory)."""
    import os

    return os.environ.get("MLFRAME_NONPOLY_V2", "0").strip().lower() in ("1", "true", "on", "yes")


def _module_key(itemsize: int) -> str:
    """The module of the element size: double for double values, version 3 for float32 (version 1 under ``MLFRAME_NONPOLY_ACC64=1``, version 2 under ``MLFRAME_NONPOLY_V2=1``)."""
    if itemsize != 4:
        return "double"
    if _acc64_forced():
        return "float_acc64"
    if _v2_forced():
        return "float"
    from mlframe.feature_selection.filters._kernel_types import acc_dtype

    return "float_v3_accf" if np.dtype(acc_dtype(np.float32)) == np.float32 else "float_v3"


def _fill_cell_scale(cp: Any, par: Any, basis: str) -> None:
    """Write the per-cell scale version 3 reads into ``par[:, 2]``: the ``cell_scale`` of version 2 (rbf ``sqrt(p1)``, sigmoid ``p1``, fourier and pade ``1 / p1`` with 0 kept for a
    degenerate column), the same double operations, once per cell instead of once per element."""
    p1 = par[:, 1]
    if basis == "rbf":
        par[:, 2] = cp.sqrt(p1)
    elif basis == "sigmoid":
        par[:, 2] = p1
    else:
        par[:, 2] = cp.where(p1 > 0.0, 1.0 / cp.where(p1 > 0.0, p1, 1.0), 0.0)


def kernel(cp: Any, real: Any) -> Any:
    """``nonpoly_cells`` compiled for the value type ``real`` (the register-pressure registry compiles it per dtype)."""
    return _MODULES_BY_REAL[_module_key(np.dtype(real).itemsize)].get(cp).get_function("nonpoly_cells")


def _module_for(M: Any) -> Any:
    """The compiled module for the element type of ``M`` (float32 or double)."""
    return _MODULES_BY_REAL[_module_key(M.dtype.itemsize)]


def _quantile_columns(cp: Any, M: Any, fractions: "list[float]") -> Any:
    """``(len(fractions), K)`` linear-interpolation quantiles of every column of the finite ``(n, K)`` matrix ``M``, from one column sort (numpy's ``quantile`` formula)."""
    n = int(M.shape[0])
    # the order statistics by the sort-free radix select (same values, same linear interpolation); the column sort stays the fallback
    from .._gpu_resident_select import _radix_quantiles

    if n > 0 and M.ndim == 2 and M.shape[1] > 0:
        try:
            radix = _radix_quantiles(M, list(fractions))
        except Exception as _silent_exc:
            logger.warning("_nonpoly_cells_gpu.py: radix quantiles failed (%r); the column sort is used", _silent_exc)
            radix = None
        if radix is not None:
            return radix
    srt = device_sort(M, axis=0)
    out = []
    for q in fractions:
        v = q * (n - 1)
        lo = math.floor(v)
        hi = min(lo + 1, n - 1)
        t = v - lo
        # Intentional float64: quantile bounds are read in double
        a = srt[lo].astype(cp.float64)
        # Intentional float64: quantile bounds are read in double
        b = srt[hi].astype(cp.float64)
        diff = b - a
        out.append(b - diff * (1.0 - t) if t >= 0.5 else a + diff * t)
    return cp.stack(out)


def _col_moments(cp: Any, Mc: Any) -> tuple:
    """``(mean, std, min, max)`` of the columns of the C-contiguous ``Mc`` in one fused pass (mean and std in double); the cupy reductions on the double copy when the kernel fails."""
    try:
        from .._column_moments_fused_gpu import column_moments

        return tuple(memoised("column_moments", Mc, lambda: column_moments(cp, Mc)))  # shared with the basis module inside a routing sweep's operand_scope
    except Exception as _silent_exc:
        logger.warning("_nonpoly_cells_gpu.py: fused column moments failed (%r); the cupy reductions are used", _silent_exc)
        Mf = Mc.astype(cp.float64)  # Intentional float64: the fallback statistics are taken in double
        return Mf.mean(axis=0), Mf.std(axis=0), Mc.min(axis=0), Mc.max(axis=0)


def _cell_specs(basis: str, degrees: "list[int]") -> "list[int]":
    """The degrees of ``degrees`` that have a cell for ``basis`` (the centre bases stop at nine)."""
    if basis in ("rbf", "sigmoid"):
        return [d for d in degrees if 1 <= d <= MAX_CENTRE_DEGREE]
    return [d for d in degrees if d >= 1]


def _params_loop_forced() -> bool:
    """Whether ``MLFRAME_NONPOLY_PARAMS_LOOP=1`` asks for the per-degree parameter build (the original form, kept as the reference and the rollback)."""
    import os

    return os.environ.get("MLFRAME_NONPOLY_PARAMS_LOOP", "0").strip().lower() in ("1", "true", "on", "yes")


def _params_repeated(cp: Any, first: Any, second: Any, n_degrees: int) -> Any:
    """``(n_degrees * K, 4)`` parameter rows ``[first, second, 0, 0]`` of every column, the same block repeated for each degree (the fourier and pade cells do not depend on the degree)."""
    f64 = cp.float64  # Intentional float64: the device cell arithmetic runs at double, matching the host reference
    k = int(first.shape[0])
    block = cp.stack([first, second, cp.zeros(k, f64), cp.zeros(k, f64)], axis=1)
    return cp.tile(block, (int(n_degrees), 1))


def _params_by_degree(cp: Any, quant: Any, second: Any, degs: "list[int]") -> Any:
    """``(len(degs) * K, 4)`` parameter rows ``[quant[d - 1], second, 0, 0]`` for every degree ``d`` (degree-major, the columns inside a degree) from ONE gather and ONE stack: the per-degree form
    issued a stack, two zero allocations and an index per degree (about five launches each, nine degrees, 130 blocks of a fit)."""
    f64 = cp.float64  # Intentional float64: the device cell arithmetic runs at double, matching the host reference
    k = int(quant.shape[1])
    firsts = quant[cp.asarray(np.asarray(degs, dtype=np.int64) - 1)]  # (D, K)
    seconds = cp.broadcast_to(second, firsts.shape)
    zeros = cp.zeros(firsts.shape, f64)
    return cp.stack([firsts, seconds, zeros, zeros], axis=2).reshape(len(degs) * k, 4)


def _params_fused_on() -> bool:
    """Whether the per-column statistics and the cell tables come from the one-launch kernels :func:`_column_stats_kernel` and :func:`_build_cells` (default) or from the cupy chains and the
    stack / concatenate / fill form (``MLFRAME_NONPOLY_PARAMS_FUSED=0``, the reference)."""
    import os

    return os.environ.get("MLFRAME_NONPOLY_PARAMS_FUSED", "1").strip().lower() not in ("0", "false", "off", "no")


_SCALE_MODE = {"rbf": 0, "sigmoid": 1, "fourier": 2, "pade": 2}
_BUILD_CELLS: Any = None
_COLUMN_STATS: Any = None
_STATS_MODE = {"fourier": 0, "pade": 1, "rbf": 2, "sigmoid": 3}


def _column_stats_kernel(cp: Any) -> Any:
    """The elementwise kernel that turns a basis's per-column statistics into its parameters in one launch, with the double operations of the cupy chain it replaces in the same order
    (no multiply feeds an add, so nothing contracts into a fused multiply-add and the values are the chain's):

    * fourier (``a, b`` = column min, max): ``first`` = lo, ``second`` = span or 0, ``deg`` = span <= 1e-9 (|lo| + |hi| + 1);
    * pade (``a, b`` = mean, std): ``second`` = std or 0, ``deg`` = std <= 1e-9 (|mean| + 1);
    * rbf (``a`` = std, ``b, c`` = column min, max, ``k1`` = the relative tolerance, ``k2`` = n ** -0.2): ``first`` = the bandwidth, ``second`` = 1 / bandwidth ** 2;
    * sigmoid (``a, b`` = the 0.9 and 0.1 quantiles): ``second`` = 4 / (max(q9 - q1, 1e-12) / 9).
    """
    global _COLUMN_STATS
    if _COLUMN_STATS is None:
        _COLUMN_STATS = cp.ElementwiseKernel(
            # Intentional float64: the parameters are double, as the host fit and the cell builder read them
            "A a, B b, C c, float64 k1, float64 k2, int32 mode",
            # Intentional float64: the outputs are the double parameters of the reference chain
            "float64 first, float64 second, bool deg",
            """
            const double x = (double)a, y = (double)b;
            if (mode == 0) {
                const double span = y - x;
                deg = span <= 1e-9 * (fabs(x) + fabs(y) + 1.0);
                first = x;
                second = deg ? 0.0 : span;
            } else if (mode == 1) {
                deg = y <= 1e-9 * (fabs(x) + 1.0);
                first = x;
                second = deg ? 0.0 : y;
            } else if (mode == 2) {
                const double ab = fabs(y), cb = fabs((double)c);
                const double mag = (ab != ab || ab > cb) ? ab : cb;  // cupy's maximum: a NaN wins, as does the first of two equal values
                const double floor1 = (mag != mag || mag > 1.0) ? mag : 1.0;
                const double bw = x > k1 * mag ? 1.06 * x * k2 : floor1;
                first = bw;
                second = 1.0 / (bw * bw);
                deg = false;
            } else {
                const double d = x - y;
                const double iqr = (d != d || d > 1e-12) ? d : 1e-12;
                first = 0.0;
                second = 4.0 / (iqr / 9.0);
                deg = false;
            }
            """,
            "mlframe_nonpoly_column_stats",
        )
    return _COLUMN_STATS


def _column_stats(cp: Any, basis: str, a: Any, b: Any, c: Any = None, k1: float = 0.0, k2: float = 0.0) -> tuple:
    """``(first, second, deg)`` double / double / bool vectors of :func:`_column_stats_kernel` for ``basis`` (``c`` defaults to ``a`` for the two-input bases)."""
    return tuple(_column_stats_kernel(cp)(a, b, a if c is None else c, float(k1), float(k2), np.int32(_STATS_MODE[basis])))
_DEGREE_TABLES: dict = {}
_DEGREE_TABLES_LOCK = threading.Lock()


def _build_cells_kernel(cp: Any) -> Any:
    """The elementwise kernel that writes, per cell ``c`` (degree-major, columns inside a degree), the parameter row ``[p0, p1, scale, 0]`` and the column / degree / kind tables of
    ``nonpoly_cells``; ``p0`` is ``p0src[(d - 1) * K + col]`` for the centre bases (the quantile rows) and ``p0src[col]`` otherwise, and the scale is the one of :func:`_fill_cell_scale`."""
    global _BUILD_CELLS
    if _BUILD_CELLS is None:
        _BUILD_CELLS = cp.ElementwiseKernel(
            # Intentional float64: the cell parameters are double, as the cells kernel reads them
            "raw float64 p0src, raw float64 second, raw int32 degs, int32 K, int32 per_degree, int32 kind, int32 scale_mode",
            # P: the cells kernel's arithmetic type (each double parameter rounded once to it)
            "raw P par, raw int32 cell_col, raw int32 cell_deg, raw int32 cell_kind",
            """
            const int col = (int)(i % K);
            const int d = degs[i / K];
            const double p0 = per_degree ? p0src[(long long)(d - 1) * K + col] : p0src[col];
            const double p1 = second[col];
            double sc;
            if (scale_mode == 0) sc = sqrt(p1);
            else if (scale_mode == 1) sc = p1;
            else sc = p1 > 0.0 ? 1.0 / p1 : 0.0;
            // slot 3: what rounding the centre to the parameter type dropped (0 for double), so the cells centre as (x - hi) - lo, the double-float difference
            par[4 * i] = p0; par[4 * i + 1] = p1; par[4 * i + 2] = sc; par[4 * i + 3] = p0 - (double)par[4 * i];
            cell_col[i] = col; cell_deg[i] = d; cell_kind[i] = kind;
            """,
            "nonpoly_build_cells",
        )
    return _BUILD_CELLS


def _degree_table(cp: Any, degs: "list[int]") -> Any:
    """The device int32 array of ``degs``, uploaded once per device and degree list (a routing sweep asks the same few lists thousands of times)."""
    key = (int(cp.cuda.Device().id), tuple(degs))
    with _DEGREE_TABLES_LOCK:
        got = _DEGREE_TABLES.get(key)
        if got is None:
            if len(_DEGREE_TABLES) >= 64:
                _DEGREE_TABLES.pop(next(iter(_DEGREE_TABLES)))  # evict-ok: a miss re-uploads a handful of ints
            got = cp.asarray(np.asarray(degs, dtype=np.int32))
            _DEGREE_TABLES[key] = got
    return got


def _build_cells(cp: Any, basis: str, degs: "list[int]", K: int, p0src: Any, second: Any, per_degree: bool, par_dtype: Any = None) -> tuple:
    """``(par (C, 4), cell_col, cell_deg, cell_kind)`` for ``C = K * len(degs)`` cells in one launch, in place of the stack, tile, concatenate, fill and scale launches of the reference build.
    ``par_dtype`` is the cells kernel's arithmetic type (double by default); the parameters are formed in double and rounded once to it."""
    f64 = cp.float64  # Intentional float64: the parameter statistics arrive in double
    C = int(K) * len(degs)
    par = cp.empty((C, 4), dtype=f64 if par_dtype is None else par_dtype)
    cell_col = cp.empty(C, dtype=cp.int32)
    cell_deg = cp.empty(C, dtype=cp.int32)
    cell_kind = cp.empty(C, dtype=cp.int32)
    _build_cells_kernel(cp)(
        cp.ascontiguousarray(p0src, dtype=f64), cp.ascontiguousarray(second, dtype=f64), _degree_table(cp, degs), np.int32(K), np.int32(1 if per_degree else 0),
        np.int32(_KIND[basis]), np.int32(_SCALE_MODE[basis]), par, cell_col, cell_deg, cell_kind, size=C,
    )
    return par, cell_col, cell_deg, cell_kind


def _reference_param_blocks(cp: Any, p0: Any, p1: Any, by_degree: bool, degs: "list[int]") -> list:
    """The ``(K, 4)`` parameter blocks of the reference (unfused) cell build, one per degree: ``p0`` (one row per degree of the ``(9, K)`` quantiles when ``by_degree``, else one ``(K,)`` row for
    every degree), ``p1`` and two zero columns; one stack per degree under ``_params_loop_forced``, else the repeated or by-degree builders."""
    if _params_loop_forced():
        zeros = cp.zeros_like(p1)
        return [cp.stack([p0[d - 1] if by_degree else p0, p1, zeros, zeros], axis=1) for d in degs]
    if by_degree:
        return [_params_by_degree(cp, p0, p1, degs)]
    return [_params_repeated(cp, p0, p1, len(degs))]


def nonpoly_block_gpu(cp: Any, M: Any, basis: str, degrees: "list[int]", *, with_params: bool = False) -> "tuple | None":
    """``(cells (n, C), [(column, degree)] * C)`` of the non-polynomial ``basis`` for the finite ``(n, K)`` device matrix ``M``, or ``None`` when no degree has a cell.

    ``with_params=True`` appends the params dict of every column, as the host ``fit`` of the basis (``bases._fourier_fit`` / ``_pade_fit`` / ``_rbf_fit`` / ``_sigmoid_fit``) records them.

    Column ``c`` of the result is the cell of ``(column, degree)`` listed at position ``c``; the order is degree-major, columns inside a degree.
    """
    if basis not in NONPOLY_BASES:
        raise KeyError(basis)
    degs = _cell_specs(basis, [int(d) for d in degrees])
    if not degs:
        return None
    n, K = int(M.shape[0]), int(M.shape[1])
    # Intentional float64: double alias for the quantile kernel
    f64 = cp.float64
    Mc = cp.ascontiguousarray(M)
    cols_of_cell: list = []
    deg_of_cell: list = []
    par_blocks: list = []
    fused = _params_fused_on()
    if basis == "fourier":
        _mean, _std, mn, mx = _col_moments(cp, Mc)
        if fused:  # one launch for the cast / span / degenerate / where chain below
            lo, p1, degenerate = _column_stats(cp, basis, mn, mx)
        else:
            lo, hi = mn.astype(f64), mx.astype(f64)  # min / max commute with the widening cast: the same values as on the double copy
            span = hi - lo
            degenerate = span <= 1e-9 * (cp.abs(lo) + cp.abs(hi) + 1.0)
            p1 = cp.where(degenerate, 0.0, span)
        stats = (lo, p1, degenerate)
        fused_src = (lo, p1, False)
    elif basis == "pade":
        mean, std, _mn, _mx = _col_moments(cp, Mc)  # double, one pass
        if fused and mean.dtype == f64 and std.dtype == f64:
            _first, p1, degenerate = _column_stats(cp, basis, mean, std)
        else:
            degenerate = std <= 1e-9 * (cp.abs(mean) + 1.0)
            p1 = cp.where(degenerate, 0.0, std)
        stats = (mean, p1, degenerate)
        fused_src = (mean, p1, False)
    else:
        fractions = [float(f) for f in np.linspace(0.1, 0.9, 9)]
        quant = memoised(("quantile_columns", tuple(fractions)), M, lambda: _quantile_columns(cp, M, fractions))  # (9, K); rbf and sigmoid share it in a routing sweep
        if basis == "rbf":
            _mean, std, mn, mx = _col_moments(cp, Mc)  # std and the column range in one pass
            from mlframe.feature_selection.filters._safe_scale import _REL_TOL

            if fused and std.dtype == f64:  # one launch for the magnitude / bandwidth / reciprocal chain below
                bandwidth, second, _deg = _column_stats(cp, basis, std, mn, mx, _REL_TOL, max(n, 1) ** (-0.2))
            else:
                mag = cp.maximum(cp.abs(mn), cp.abs(mx)).astype(f64)  # max |v| from the column min and max, the value of cp.abs(Mf).max(axis=0)
                bandwidth = cp.where(std > _REL_TOL * mag, 1.06 * std * (max(n, 1) ** (-0.2)), cp.maximum(mag, 1.0))
                second = 1.0 / (bandwidth * bandwidth)
        elif fused and quant.dtype == f64:
            _first, second, _deg = _column_stats(cp, basis, quant[8], quant[0])
        else:
            iqr = cp.maximum(quant[8] - quant[0], 1e-12)
            second = 4.0 / (iqr / 9.0)
        stats = (quant, bandwidth if basis == "rbf" else second, None)
        fused_src = (quant, second, True)
    if not fused:
        par_blocks.extend(_reference_param_blocks(cp, *fused_src, degs))
    cols_of_cell.extend(np.arange(K, dtype=np.int32) for _d in degs)
    deg_of_cell.extend(np.full(K, d, dtype=np.int32) for d in degs)
    C = K * len(degs)
    key = _module_key(M.dtype.itemsize)
    par_dtype = cp.float32 if key == "float_v3_accf" else f64  # the arithmetic type of the module the cells run in
    if fused:
        par, cell_col, cell_deg, cell_kind = _build_cells(cp, basis, degs, K, *fused_src, par_dtype=par_dtype)
    else:
        cell_col = cp.asarray(np.concatenate(cols_of_cell))
        cell_deg = cp.asarray(np.concatenate(deg_of_cell))
        cell_kind = cp.full(cell_col.shape, _KIND[basis], dtype=cp.int32)
        par = cp.ascontiguousarray(cp.concatenate(par_blocks, axis=0), dtype=f64)
        if key.startswith("float_v3"):
            _fill_cell_scale(cp, par, basis)
        if par_dtype != f64:
            narrow = par.astype(par_dtype)
            narrow[:, 3] = (par[:, 0] - narrow[:, 0].astype(f64)).astype(par_dtype)  # the low part of the centre, as the fused builder writes it
            par = narrow
    out = cp.empty((n, C), dtype=M.dtype)
    kernel = _MODULES_BY_REAL[key].get(cp).get_function("nonpoly_cells")
    threads = block_size_for(kernel, work_items=n * C)
    blocks = max(1, min((n * C + threads - 1) // threads, 65535 * 4))
    kernel((blocks,), (threads,), (Mc, par, cell_col, cell_kind, cell_deg, np.int64(n), np.int32(K), np.int32(C), out))
    cells = [(int(c), int(d)) for d, c in zip(np.concatenate(deg_of_cell), np.concatenate(cols_of_cell))]
    if not with_params:
        return out, cells
    return out, cells, _host_params(cp, basis, stats)


def _host_params(cp: Any, basis: str, stats: tuple) -> list:
    """The params dict of every column from the device statistics ``stats`` of :func:`nonpoly_block_gpu`, in the form the host ``fit`` of ``basis`` records."""
    from .._fe_usability_signal import _crit_np_dtype

    first, second, degenerate = (None if v is None else cp.asnumpy(v) for v in stats)
    if first is None or second is None:
        raise ValueError(f"{basis}: the device statistics lack a row the params read")
    if basis in ("fourier", "pade"):
        if degenerate is None:
            raise ValueError(f"{basis}: the device statistics lack the degenerate-column flags")
        if basis == "fourier":
            return [dict(lo=float(first[k]), span=float(second[k]), degenerate=bool(degenerate[k])) for k in range(first.shape[0])]
        return [dict(mean=float(first[k]), std=float(second[k]), degenerate=bool(degenerate[k])) for k in range(first.shape[0])]
    centres = np.asarray(first, dtype=_crit_np_dtype())  # (9, K), stored in the criterion dtype as the host fit stores them
    if basis == "rbf":
        return [dict(centres=np.ascontiguousarray(centres[:, k]), bandwidth=float(second[k])) for k in range(centres.shape[1])]
    return [dict(thresholds=np.ascontiguousarray(centres[:, k]), slope=float(second[k])) for k in range(centres.shape[1])]
