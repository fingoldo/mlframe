"""GPU twin of ``_safe_scale.standardise`` and ``_safe_scale.unit_interval``: fused magnitude-relative scale guards.

``standardise_dev`` (axis 0): one block per column reduces the sum and max|x| in shared memory, reduces the squared deviations in a second
pass over the same block, and a fused elementwise kernel writes the z-score or zero. ``unit_interval_dev``: one block reduces min, max and
max|x| by grid-stride loops, then a fused elementwise kernel rescales or writes zeros. The relative threshold is ``_REL_TOL`` as on the host.

Type: ``{REAL}`` is the value type (``real`` argument, default float64); the accumulators are ``{ACC}``, always float64 because the
degeneracy test compares a spread with ``32 * eps * max|x|`` at double resolution. Block sizes come from ``threads_for``.
Returns ``None`` without CUDA. Selection equivalence is the bar.
"""

from __future__ import annotations

from typing import Any, Optional

from ._safe_scale import _REL_TOL
from ._twin_launch import threads_for

_SRC = r"""
extern "C" __global__ void colscale_stats_{REAL}(const {REAL}* __restrict__ X, const long long n, const int p,
        {ACC}* __restrict__ mean, {ACC}* __restrict__ mag, {ACC}* __restrict__ sd)
{
    extern __shared__ {ACC} sh[];
    const int j = blockIdx.x, T = blockDim.x, tid = threadIdx.x;
    {ACC} s = 0, m = 0;
    for (long long r = tid; r < n; r += T) { {ACC} v = ({ACC})X[r * p + j]; s += v; m = fmax(m, fabs(v)); }
    sh[tid] = s;
    sh[T + tid] = m;
    __syncthreads();
    for (int st = T / 2; st > 0; st >>= 1) {
        if (tid < st) { sh[tid] += sh[tid + st]; sh[T + tid] = fmax(sh[T + tid], sh[T + tid + st]); }
        __syncthreads();
    }
    const {ACC} mu = sh[0] / ({ACC})n;
    const {ACC} mg = sh[T];
    __syncthreads();
    {ACC} q = 0;
    for (long long r = tid; r < n; r += T) { {ACC} d = ({ACC})X[r * p + j] - mu; q += d * d; }
    sh[tid] = q;
    __syncthreads();
    for (int st = T / 2; st > 0; st >>= 1) {
        if (tid < st) sh[tid] += sh[tid + st];
        __syncthreads();
    }
    if (tid == 0) { mean[j] = mu; mag[j] = mg; sd[j] = sqrt(sh[0] / ({ACC})n); }
}

extern "C" __global__ void colscale_apply_{REAL}(const {REAL}* __restrict__ X, const long long total, const int p,
        const {ACC}* __restrict__ mean, const {ACC}* __restrict__ mag, const {ACC}* __restrict__ sd, {REAL}* __restrict__ out)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= total) return;
    const int j = (int)(idx % p);
    const {ACC} sdj = sd[j];
    const bool ok = sdj > ({ACC})RELTOL * mag[j];
    out[idx] = ok ? ({REAL})((({ACC})X[idx] - mean[j]) / sdj) : ({REAL})0;
}

extern "C" __global__ void range_{REAL}(const {REAL}* __restrict__ X, const long long n, {ACC}* __restrict__ st)
{
    extern __shared__ {ACC} sh[];
    const int T = blockDim.x, tid = threadIdx.x;
    {ACC} lo = ({ACC})X[0], hi = lo, m = 0;
    for (long long r = tid; r < n; r += T) {
        {ACC} v = ({ACC})X[r];
        lo = fmin(lo, v);
        hi = fmax(hi, v);
        m = fmax(m, fabs(v));
    }
    sh[tid] = lo;
    sh[T + tid] = hi;
    sh[2 * T + tid] = m;
    __syncthreads();
    for (int s = T / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh[tid] = fmin(sh[tid], sh[tid + s]);
            sh[T + tid] = fmax(sh[T + tid], sh[T + tid + s]);
            sh[2 * T + tid] = fmax(sh[2 * T + tid], sh[2 * T + tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) { st[0] = sh[0]; st[1] = sh[T]; st[2] = sh[2 * T]; }
}

extern "C" __global__ void unit_apply_{REAL}(const {REAL}* __restrict__ X, const long long n, const {ACC}* __restrict__ st, {REAL}* __restrict__ out)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;
    const {ACC} lo = st[0];
    const {ACC} span = st[1] - lo;
    const bool ok = span > ({ACC})RELTOL * st[2];
    out[idx] = ok ? ({REAL})((({ACC})X[idx] - lo) / span) : ({REAL})0;
}
"""

_MODULES: dict = {}


def _cupy() -> Any:
    """The CuPy module when at least one CUDA device is visible, else ``None``."""
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        return cp
    except Exception:
        return None


def _module(cp: Any, real: str) -> Any:
    """The fused kernels compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    if real not in _MODULES:
        src = _SRC.replace("{REAL}", real).replace("{ACC}", "double").replace("RELTOL", repr(float(_REL_TOL)))
        _MODULES[real] = cp.RawModule(code=src, options=("--std=c++14",))
    return _MODULES[real]


def _kernel(cp: Any, real: str, name: str) -> Any:
    """The kernel ``{name}_{real}`` taken from the module compiled for the value type ``real``."""
    return _module(cp, real).get_function(f"{name}_{real}")


def _block(kernel: Any, work: int) -> int:
    """Power-of-two block size from ``threads_for`` (the tree reductions need a power of two)."""
    t = max(32, int(threads_for(kernel, max(1, int(work)))))
    return min(1024, 1 << (t.bit_length() - 1))


def standardise_dev(values: Any, axis: int = 0, real: str = "double") -> Optional[Any]:
    """Device twin of ``standardise(values, axis=0)``: a z-score with zeros in the degenerate columns, or ``None`` without CUDA."""
    cp = _cupy()
    if cp is None:
        return None
    if axis != 0:
        raise ValueError("standardise_dev supports axis=0 only")
    # Intentional float64: the value type is float64 by default, the accumulators are float64 for the relative threshold
    X = cp.ascontiguousarray(cp.asarray(values, dtype=cp.float64 if real == "double" else cp.float32))
    shape = X.shape
    X2 = X.reshape(X.shape[0], -1)
    n, p = int(X2.shape[0]), int(X2.shape[1])
    stats = _kernel(cp, real, "colscale_stats")
    # Intentional float64: per-column statistics are kept in double precision, as the host reductions are
    mean = cp.empty(p, dtype=cp.float64)
    mag = cp.empty(p, dtype=cp.float64)
    sd = cp.empty(p, dtype=cp.float64)
    T = _block(stats, n)
    stats((p,), (T,), (X2, cp.int64(n), cp.int32(p), mean, mag, sd), shared_mem=16 * T)
    out = cp.empty_like(X2)
    total = n * p
    threads = _block(_kernel(cp, real, "colscale_apply"), total)
    _kernel(cp, real, "colscale_apply")(((total + threads - 1) // threads,), (threads,), (X2, cp.int64(total), cp.int32(p), mean, mag, sd, out))
    return out.reshape(shape)


def unit_interval_dev(values: Any, real: str = "double") -> Optional[Any]:
    """Device twin of ``unit_interval(values)``: a rescale to ``[0, 1]``, zeros for a degenerate range, or ``None`` without CUDA."""
    cp = _cupy()
    if cp is None:
        return None
    # Intentional float64: the range and the relative threshold are taken in double precision, as the host does
    X = cp.ascontiguousarray(cp.asarray(values, dtype=cp.float64 if real == "double" else cp.float32).ravel())
    n = int(X.size)
    rng = _kernel(cp, real, "range")
    # Intentional float64: the three range statistics are kept in double precision
    st = cp.empty(3, dtype=cp.float64)
    T = _block(rng, n)
    rng((1,), (T,), (X, cp.int64(n), st), shared_mem=24 * T)
    out = cp.empty_like(X)
    app = _kernel(cp, real, "unit_apply")
    threads = _block(app, n)
    app(((n + threads - 1) // threads,), (threads,), (X, cp.int64(n), st, out))
    return out


__all__ = ["standardise_dev", "unit_interval_dev"]
