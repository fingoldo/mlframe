"""GPU twins of the frequency-vector entropies in ``_entropy_kernels``: ``entropy``, ``entropy_miller_madow`` and ``entropy_chao_shen``.

Each is one fused launch: the frequency vector is read once per pass, the masses, the plug-in sums and the singleton and bin counts are block
reductions, and the Chao-Shen coverage correction is evaluated in the kernel. The minimum-occupancy filter and renormalisation follow the host.

Type-generic source: ``{REAL}`` is the frequency type and ``{ACC}`` the accumulator; both are double because the host statistics are compared at
double precision. Block size comes from ``threads_for``; reductions use dynamic shared memory.
"""

from __future__ import annotations

from typing import Any


from .._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
__device__ {ACC} blk_sum({ACC} v, {ACC}* red)
{
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    red[tid] = v;
    __syncthreads();
    int p = 1;
    while (p * 2 <= bd) p *= 2;
    if (tid + p < bd) red[tid] += red[tid + p];
    __syncthreads();
    for (int st = p / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    const {ACC} r = red[0];
    __syncthreads();
    return r;
}

extern "C" __global__ void entropy_freqs(const {REAL}* f, const long long K, const {REAL} mo, const int use_mo, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    {ACC} mass = 0.0;
    for (long long i = tid; i < K; i += bd) {
        const {REAL} v = f[i];
        const bool keep = use_mo ? (v >= mo) : (v > 0);
        if (keep) mass += v;
    }
    mass = blk_sum(mass, red);
    const bool renorm = use_mo && mass > 0.0;
    {ACC} ent = 0.0;
    for (long long i = tid; i < K; i += bd) {
        const {REAL} v = f[i];
        const bool keep = use_mo ? (v >= mo) : (v > 0);
        if (!keep) continue;
        const {ACC} p = renorm ? ({ACC})v / mass : ({ACC})v;
        ent -= log(p) * p;
    }
    ent = blk_sum(ent, red);
    if (tid == 0) out[0] = ent;
}

extern "C" __global__ void entropy_mm_freqs(const {REAL}* f, const long long K, const {REAL} mo, const int use_mo, const {REAL} n_f, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    {ACC} mass = 0.0;
    for (long long i = tid; i < K; i += bd) {
        const {REAL} v = f[i];
        const bool keep = use_mo ? (v >= mo) : (v > 0);
        if (keep) mass += v;
    }
    mass = blk_sum(mass, red);
    const bool renorm = use_mo && mass > 0.0;
    {ACC} h = 0.0;
    {ACC} k = 0.0;
    for (long long i = tid; i < K; i += bd) {
        const {REAL} v = f[i];
        const bool keep = use_mo ? (v >= mo) : (v > 0);
        if (!keep) continue;
        const {ACC} p = renorm ? ({ACC})v / mass : ({ACC})v;
        h -= log(p) * p;
        k += 1.0;
    }
    h = blk_sum(h, red);
    k = blk_sum(k, red);
    if (tid == 0) out[0] = (k <= 1.0) ? h : h + (k - 1.0) / (2.0 * ({ACC})n_f);
}

extern "C" __global__ void entropy_parts_multi(const {REAL}* f, const long long K, const {REAL} mo, const int use_mo, const {ACC} mass, {ACC}* out)
{
    // all blocks: entropy sum and non-empty bin count of a grid-stride share, merged by one atomic per block
    extern __shared__ {ACC} red[];
    const bool renorm = use_mo && mass > 0.0;
    {ACC} h = 0.0, k = 0.0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < K; i += (long long)gridDim.x * blockDim.x) {
        const {REAL} v = f[i];
        const bool keep = use_mo ? (v >= mo) : (v > 0);
        if (!keep) continue;
        const {ACC} p = renorm ? ({ACC})v / mass : ({ACC})v;
        h -= log(p) * p;
        k += 1.0;
    }
    h = blk_sum(h, red);
    k = blk_sum(k, red);
    if (threadIdx.x == 0) { atomicAdd(&out[0], h); atomicAdd(&out[1], k); }
}

extern "C" __global__ void entropy_cs_freqs(const {REAL}* f, const long long K, const {REAL} n_f, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    {ACC} N = 0.0;
    {ACC} f1 = 0.0;
    for (long long i = tid; i < K; i += bd) {
        const {REAL} occ = f[i];
        if (occ > 0) {
            const {ACC} c = rint(({ACC})occ * ({ACC})n_f);
            if (c > 0.0) {
                N += c;
                if (c == 1.0) f1 += 1.0;
            }
        }
    }
    N = blk_sum(N, red);
    f1 = blk_sum(f1, red);
    if (N <= 0.0) {
        if (tid == 0) out[0] = 0.0;
        return;
    }
    const {ACC} C = 1.0 - f1 / N;
    {ACC} h = 0.0;
    for (long long i = tid; i < K; i += bd) {
        const {REAL} occ = f[i];
        if (occ <= 0) continue;
        const {ACC} c = rint(({ACC})occ * ({ACC})n_f);
        if (c <= 0.0) continue;
        if (C <= 1e-12) {
            const {ACC} p = c / N;
            h -= p * log(p);
        } else {
            const {ACC} pa = C * (c / N);
            if (pa <= 0.0) continue;
            const {ACC} denom = pa >= 1.0 ? 1.0 : -expm1(N * log1p(-pa));
            if (denom <= 0.0) continue;
            h -= pa * log(pa) / denom;
        }
    }
    h = blk_sum(h, red);
    if (tid == 0) out[0] = h > 0.0 ? h : 0.0;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, name: str) -> Any:
    """The kernel compiled once per name; ``{REAL}`` and ``{ACC}`` are double on every device."""
    with _CACHE_LOCK:
        if name not in _MODULES:
            code = _SRC.replace("{ACC}", "double").replace("{REAL}", "double")
            _MODULES[name] = cp.RawModule(code=code, options=("--std=c++14",)).get_function(name)
        return _MODULES[name]


def _cuda(cp: Any) -> bool:
    """Return True when CuPy reports at least one CUDA device; any error while querying the runtime counts as no device."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:
        logger.debug("_cuda: %s: %s; the host path serves", type(exc).__name__, exc)
        return False


def _run_one(name: str, freqs, scalars: tuple, cp: Any) -> "float | None":
    """Run the single-block entropy kernel ``name`` over ``freqs`` (flattened to double) and return its scalar result.

    ``scalars`` are the extra kernel arguments that follow the length argument. Returns 0.0 for an empty vector.
    """
    f = cp.ascontiguousarray(cp.asarray(freqs, dtype=cp.float64).ravel())  # Intentional float64: the twin's statistic is compared with the host at double precision
    K = int(f.shape[0])
    out = cp.zeros(1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    if K == 0:
        return 0.0
    kernel = _kernel(cp, name)
    threads = threads_for(kernel, K)
    kernel((1,), (threads,), (f, cp.int64(K), *scalars, out), shared_mem=threads * 8)
    return float(out.get()[0])


def _run_multi(freqs, min_occupancy, cp: Any) -> "tuple[float, float] | None":
    """Entropy sum and non-empty bin count of ``freqs`` by all blocks of the card (the single-block form of ``_run_one`` kept one multiprocessor busy)."""
    f = cp.ascontiguousarray(cp.asarray(freqs, dtype=cp.float64).ravel())  # Intentional float64: the twin's statistic is compared with the host at double precision
    K = int(f.shape[0])
    if K == 0:
        return 0.0, 0.0
    use_mo = 1 if min_occupancy else 0
    mass = float(f[f >= min_occupancy].sum()) if use_mo else 0.0
    out = cp.zeros(2, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kernel = _kernel(cp, "entropy_parts_multi")
    threads = 256
    blocks = max(1, min(96, (K + threads - 1) // threads))
    kernel((blocks,), (threads,), (f, cp.int64(K), cp.float64(float(min_occupancy)), cp.int32(use_mo), cp.float64(mass), out), shared_mem=threads * 8)  # launch-ok: the block reduction of the kernel assumes 256 threads; Intentional float64: the twin's statistic is compared with the host at double precision
    h, k = out.get()
    return float(h), float(k)


def entropy_dev(freqs, min_occupancy=0, variant="multi") -> "float | None":
    """Shannon entropy of ``freqs`` on the device, equal to ``_entropy_kernels.entropy(freqs, min_occupancy)``."""
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    if variant == "single":
        use_mo = 1 if min_occupancy else 0
        return _run_one("entropy_freqs", freqs, (cp.float64(float(min_occupancy)), cp.int32(use_mo)), cp)  # Intentional float64: the twin's statistic is compared with the host at double precision
    multi = _run_multi(freqs, min_occupancy, cp)
    return None if multi is None else multi[0]


def entropy_miller_madow_dev(freqs, n_samples, min_occupancy=0, variant="multi") -> "float | None":
    """Miller-Madow entropy on the device, equal to ``_entropy_kernels.entropy_miller_madow(freqs, n_samples, min_occupancy)``."""
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    if variant == "single":
        use_mo = 1 if min_occupancy else 0
        return _run_one("entropy_mm_freqs", freqs, (cp.float64(float(min_occupancy)), cp.int32(use_mo), cp.float64(float(n_samples))), cp)  # Intentional float64: the twin's statistic is compared with the host at double precision
    multi = _run_multi(freqs, min_occupancy, cp)
    if multi is None:
        return None
    h, k = multi
    return h if k <= 1.0 else h + (k - 1.0) / (2.0 * float(n_samples))


def entropy_chao_shen_dev(freqs, n) -> "float | None":
    """Chao-Shen entropy on the device, equal to ``_entropy_kernels.entropy_chao_shen(freqs, n)``."""
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    return _run_one("entropy_cs_freqs", freqs, (cp.float64(float(n)),), cp)  # Intentional float64: the twin's statistic is compared with the host at double precision


__all__ = ["entropy_dev", "entropy_miller_madow_dev", "entropy_chao_shen_dev"]
