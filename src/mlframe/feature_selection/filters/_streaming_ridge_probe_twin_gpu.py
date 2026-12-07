"""GPU twin of ``_streaming_ridge_probe._train_moments``: the mean and the population spread of the first ``sp`` rows of every column, in one fused launch.

The columns are stacked on the device as a ``(p, sp)`` block, rounded to the criterion type first; one block per column then runs the two-pass
reduction in double precision: the mean (non-finite values count as 0, as `
an_to_num`` gives them), then the sum of squared deviations. A column
is constant, and keeps a spread of 1, when ``var <= n eps var + (n mean eps)^2`` with ``eps`` the double machine epsilon, as the host decides.

Type-generic source: ``{REAL}`` is the type of the staged block; the reduction is double on both module types. The block size is the device's choice for the row count, rounded down to a power of two within 256
for the shared-memory tree reduction.
"""

from __future__ import annotations

from typing import Any, Sequence

from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void col_moments_{REAL}(const {REAL}* __restrict__ X, const long long n, double* __restrict__ mean, double* __restrict__ scale)
{
    __shared__ double red[256];
    const long long j = blockIdx.x;
    const {REAL}* col = X + j * n;
    const int tid = threadIdx.x;

    double s = 0.0;
    for (long long r = tid; r < n; r += blockDim.x) {
        double v = (double)col[r];
        if (!isfinite(v)) v = 0.0;
        s += v;
    }
    red[tid] = s;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    const double m = red[0] / (double)n;
    __syncthreads();

    double q = 0.0;
    for (long long r = tid; r < n; r += blockDim.x) {
        double v = (double)col[r];
        if (!isfinite(v)) v = 0.0;
        const double d = v - m;
        q += d * d;
    }
    red[tid] = q;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        const double var = red[0] / (double)n;
        const double eps = 2.220446049250313e-16;
        const double ne = (double)n * m * eps;
        const bool constant = var <= (double)n * eps * var + ne * ne;
        mean[j] = m;
        scale[j] = constant ? 1.0 : sqrt(var);
    }
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            _MODULES_BY_REAL[real] = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",)).get_function(f"col_moments_{real}")
        return _MODULES_BY_REAL[real]


def train_moments_dev(columns: Sequence[Any], sp: int, real: str = "float") -> tuple:
    """Device arrays ``(mean, scale)``, each of length ``len(columns)``, equal to ``_train_moments(columns, sp, rows, dtype)`` on the first ``sp`` rows.

    ``columns``: one 1-D array per column (any float or integer dtype, all of the same length). ``real``: the precision the values are rounded to before
    # Intentional float64: statistic kept in double precision for the selection comparison
    the reduction (``"float"`` for float32, ``"double"`` for float64), the criterion dtype of the host call."""
    import cupy as cp

    # Intentional float64: the ``double`` module rounds the staged block to double precision, as the host does for float64 criteria
    dtype = cp.float64 if real == "double" else cp.float32
    p = len(columns)
    sp = int(sp)
    if p == 0 or sp == 0:
        # Intentional float64: the moments are returned in double precision, as the host returns them
        return cp.zeros(p, dtype=cp.float64), cp.ones(p, dtype=cp.float64)
    block = cp.stack([cp.asarray(c)[:sp].astype(dtype, copy=False) for c in columns])
    block = cp.ascontiguousarray(block)
    # Intentional float64: the mean and the spread are returned in double precision, as the host returns them
    mean = cp.empty(p, dtype=cp.float64)
    # Intentional float64: the mean and the spread are returned in double precision, as the host returns them
    scale = cp.empty(p, dtype=cp.float64)
    kern = _kernel(cp, real)
    # the tree reduction needs a power-of-two block within its 256-entry shared array
    t = 1 << (min(256, threads_for(kern, sp)).bit_length() - 1)
    kern((p,), (t,), (block, cp.int64(sp), mean, scale))
    return mean, scale
