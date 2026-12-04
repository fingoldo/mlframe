"""GPU twin of ``_safe_scale.standardise`` and ``_safe_scale.unit_interval``: fused magnitude-relative scale guards.

``standardise_dev`` (axis 0): one block per column reduces the sum and max|x| in shared memory, reduces the squared deviations in a second
pass over the same block, and a fused elementwise kernel writes the z-score or zero. ``unit_interval_dev``: one block reduces min, max and
max|x| by grid-stride loops, then a fused elementwise kernel rescales or writes zeros. The relative threshold is ``_REL_TOL`` as on the host.

Type: ``{REAL}`` is the value type (``real`` argument, default double); the accumulators are ``{ACC}``, always double because the
degeneracy test compares a spread with ``32 * eps * max|x|`` at double resolution. Block sizes come from ``threads_for``.
Returns ``None`` without CUDA. Selection equivalence is the bar.
"""

from __future__ import annotations

from typing import Any, Optional

from ._safe_scale import _REL_TOL
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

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

extern "C" __global__ void colscale_flat_sum_{REAL}(const {REAL}* __restrict__ X, const long long total, const int p, const long long step,
        double* __restrict__ sum, unsigned long long* __restrict__ magbits)
{
    const long long start = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (start >= step) return;
    const int j = (int)(start % p);
    double s = 0, m = 0;
    for (long long i = start; i < total; i += step) { double v = (double)X[i]; s += v; m = fmax(m, fabs(v)); }
    atomicAdd(&sum[j], s);
    atomicMax(&magbits[j], (unsigned long long)__double_as_longlong(m));
}

extern "C" __global__ void colscale_flat_sq_{REAL}(const {REAL}* __restrict__ X, const long long total, const int p, const long long step,
        const double* __restrict__ sum, const long long n, double* __restrict__ sq)
{
    const long long start = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (start >= step) return;
    const int j = (int)(start % p);
    const double mu = sum[j] / (double)n;
    double q = 0;
    for (long long i = start; i < total; i += step) { double d = (double)X[i] - mu; q += d * d; }
    atomicAdd(&sq[j], q);
}

extern "C" __global__ void colscale_flat_fin_{REAL}(const int p, const long long n, const double* __restrict__ sum, const double* __restrict__ sq,
        double* __restrict__ mean, double* __restrict__ sd)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p) return;
    mean[j] = sum[j] / (double)n;
    sd[j] = sqrt(sq[j] / (double)n);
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

extern "C" __global__ void range_multi_{REAL}(const {REAL}* __restrict__ X, const long long n, {ACC}* __restrict__ st)
{
    extern __shared__ {ACC} sh[];
    const int T = blockDim.x, tid = threadIdx.x;
    {ACC} lo = ({ACC})X[0], hi = lo, m = 0;
    for (long long r = (long long)blockIdx.x * T + tid; r < n; r += (long long)gridDim.x * T) {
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
    if (tid == 0) { st[3 * blockIdx.x] = sh[0]; st[3 * blockIdx.x + 1] = sh[T]; st[3 * blockIdx.x + 2] = sh[2 * T]; }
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
_CACHE_LOCK = threading.RLock()


def _cupy() -> Any:
    """The CuPy module when at least one CUDA device is visible, else ``None``."""
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        return cp
    except Exception as exc:
        logger.debug("_cupy: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def _module(cp: Any, real: str) -> Any:
    """The fused kernels compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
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


def standardise_dev(values: Any, axis: int = 0, real: str = "double", variant: str = "auto") -> Optional[Any]:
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
    # Intentional float64: per-column statistics are kept in double precision, as the host reductions are
    mean = cp.empty(p, dtype=cp.float64)
    sd = cp.empty(p, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    if variant == "flat" or (variant == "auto" and n * p >= (1 << 20)):
        # threads walk the flat array (coalesced loads), a fixed column each, and merge their partials by atomics; 4096 threads per column group
        total0 = n * p
        T = 256
        step = max(p, (min(total0, 1 << 16) // p) * p)
        sums = cp.zeros(p, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        sq = cp.zeros(p, dtype=cp.float64)
        magbits = cp.zeros(p, dtype=cp.uint64)
        blocks = ((step + T - 1) // T,)
        _kernel(cp, real, "colscale_flat_sum")(blocks, (T,), (X2, cp.int64(total0), cp.int32(p), cp.int64(step), sums, magbits))
        _kernel(cp, real, "colscale_flat_sq")(blocks, (T,), (X2, cp.int64(total0), cp.int32(p), cp.int64(step), sums, cp.int64(n), sq))
        _kernel(cp, real, "colscale_flat_fin")(((p + 255) // 256,), (256,), (cp.int32(p), cp.int64(n), sums, sq, mean, sd))  # launch-ok: one thread per column of a 1-D finishing kernel; 256 is its design size
        mag = magbits.view(cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    else:
        stats = _kernel(cp, real, "colscale_stats")
        mag = cp.empty(p, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        T = _block(stats, n)
        stats((p,), (T,), (X2, cp.int64(n), cp.int32(p), mean, mag, sd), shared_mem=16 * T)
    out = cp.empty_like(X2)
    total = n * p
    threads = _block(_kernel(cp, real, "colscale_apply"), total)
    _kernel(cp, real, "colscale_apply")(((total + threads - 1) // threads,), (threads,), (X2, cp.int64(total), cp.int32(p), mean, mag, sd, out))
    return out.reshape(shape)


def unit_interval_dev(values: Any, real: str = "double", variant: str = "multi") -> Optional[Any]:
    """Device twin of ``unit_interval(values)``: a rescale to ``[0, 1]``, zeros for a degenerate range, or ``None`` without CUDA."""
    cp = _cupy()
    if cp is None:
        return None
    # Intentional float64: the range and the relative threshold are taken in double precision, as the host does
    X = cp.ascontiguousarray(cp.asarray(values, dtype=cp.float64 if real == "double" else cp.float32).ravel())
    n = int(X.size)
    if variant == "single":
        rng = _kernel(cp, real, "range")
        # Intentional float64: the three range statistics are kept in double precision
        st = cp.empty(3, dtype=cp.float64)
        T = _block(rng, n)
        rng((1,), (T,), (X, cp.int64(n), st), shared_mem=24 * T)
    else:
        # one block of the single-block form left the other multiprocessors idle: blocks reduce a strided share each, the partials fold on the device
        rng = _kernel(cp, real, "range_multi")
        T = _block(rng, n)
        B = max(1, min(64, (n + T - 1) // T))
        part = cp.empty((B, 3), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        rng((B,), (T,), (X, cp.int64(n), part), shared_mem=24 * T)
        st = cp.stack([part[:, 0].min(), part[:, 1].max(), part[:, 2].max()])
    out = cp.empty_like(X)
    app = _kernel(cp, real, "unit_apply")
    threads = _block(app, n)
    app(((n + threads - 1) // threads,), (threads,), (X, cp.int64(n), st, out))
    return out


__all__ = ["standardise_dev", "unit_interval_dev"]
