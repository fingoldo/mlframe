"""GPU twins of the class-array scorers in ``_class_mi_kernels``: ``compute_mi_from_classes``, ``compute_su_from_classes``,
``compute_relevance_score`` and ``weighted_class_freqs``.

The joint table is counted by a multi-block grid-stride atomic pass; the MI, SU and entropy sums are one block over the cells, and the weighted
histogram is an atomic pass followed by a normalise pass. ``compute_relevance_score`` dispatches to the SU or MI kernel; its Miller-Madow and
Chao-Shen branches have no device kernel here, so the dispatcher returns ``None`` for them and the host path runs.

Type-generic source: ``{REAL}`` is the frequency and weight type and ``{ACC}`` the accumulator; both are double because the statistics are compared
at double precision. Block size comes from ``threads_for``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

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

extern "C" __global__ void count_joint(const long long* cx, const long long* cy, const long long n, const int Ky, long long* joint)
{
    for (long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x; r < n; r += (long long)gridDim.x * blockDim.x) {
        atomicAdd((unsigned long long*)&joint[cx[r] * Ky + cy[r]], 1ULL);
    }
}

extern "C" __global__ void mi_from_freqs(const long long* joint, const {REAL}* fx, const {REAL}* fy, const int Kx, const int Ky,
                                        const long long n, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const int KK = Kx * Ky;
    const {ACC} n_f = ({ACC})n;
    {ACC} total = 0.0;
    for (int idx = tid; idx < KK; idx += bd) {
        const long long jc = joint[idx];
        if (jc == 0) continue;
        const {ACC} jf = ({ACC})jc * (1.0 / n_f);
        total += jf * log(jf / (({ACC})fx[idx / Ky] * ({ACC})fy[idx % Ky]));
    }
    total = blk_sum(total, red);
    if (tid == 0) out[0] = total;
}

extern "C" __global__ void su_from_freqs(const long long* joint, const {REAL}* fx, const {REAL}* fy, const int Kx, const int Ky,
                                        const long long n, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const int KK = Kx * Ky;
    const {ACC} n_f = ({ACC})n;
    {ACC} mi = 0.0;
    for (int idx = tid; idx < KK; idx += bd) {
        const long long jc = joint[idx];
        if (jc == 0) continue;
        const {ACC} jf = ({ACC})jc * (1.0 / n_f);
        mi += jf * log(jf / (({ACC})fx[idx / Ky] * ({ACC})fy[idx % Ky]));
    }
    mi = blk_sum(mi, red);
    {ACC} hx = 0.0;
    for (int i = tid; i < Kx; i += bd) {
        const {ACC} p = fx[i];
        if (p > 0.0) hx -= p * log(p);
    }
    hx = blk_sum(hx, red);
    {ACC} hy = 0.0;
    for (int j = tid; j < Ky; j += bd) {
        const {ACC} p = fy[j];
        if (p > 0.0) hy -= p * log(p);
    }
    hy = blk_sum(hy, red);
    if (tid == 0) {
        const {ACC} denom = hx + hy;
        const {ACC} m = mi < 0.0 ? 0.0 : mi;
        out[0] = denom <= 1e-12 ? 0.0 : 2.0 * m / denom;
    }
}

extern "C" __global__ void weighted_accum(const long long* classes, const {REAL}* w, const long long n, {ACC}* out, {ACC}* total)
{
    for (long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x; k < n; k += (long long)gridDim.x * blockDim.x) {
        atomicAdd(&out[classes[k]], ({ACC})w[k]);
        atomicAdd(total, ({ACC})w[k]);
    }
}

extern "C" __global__ void weighted_accum_shared(const long long* classes, const {REAL}* w, const long long n, const int nc, {ACC}* out, {ACC}* total)
{
    // one histogram copy per lane of the warp: the threads of a warp never meet on a word, so the shared atomics do not retry
    extern __shared__ {ACC} hist[];
    const int stride = nc + 1, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < 32 * stride; i += blockDim.x) hist[i] = 0.0;
    __syncthreads();
    {ACC}* mine = hist + lane * stride;
    for (long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x; k < n; k += (long long)gridDim.x * blockDim.x) {
        const {ACC} v = ({ACC})w[k];
        atomicAdd(&mine[classes[k]], v);
        atomicAdd(&mine[nc], v);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < stride; i += blockDim.x) {
        {ACC} s = 0.0;
        for (int l = 0; l < 32; ++l) s += hist[l * stride + i];
        if (i < nc) atomicAdd(&out[i], s); else atomicAdd(total, s);
    }
}

extern "C" __global__ void weighted_normalise(const {ACC}* total, const int nc, {ACC}* out)
{
    const {ACC} t = total[0];
    if (t <= 0.0) return;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nc; i += gridDim.x * blockDim.x) out[i] = out[i] / t;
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


def _joint_on_device(cp: Any, classes_x, classes_y, Ky: int, cells: int, n: int):
    """Count the joint class table of ``classes_x`` and ``classes_y`` on the device with the ``count_joint`` atomic kernel.

    ``Ky`` is the number of y classes and ``cells`` the table size ``Kx * Ky``. Returns an int64 device array of ``cells``
    counts, indexed as ``x * Ky + y``.
    """
    cx = cp.ascontiguousarray(cp.asarray(classes_x, dtype=cp.int64))
    cy = cp.ascontiguousarray(cp.asarray(classes_y, dtype=cp.int64))
    joint = cp.zeros(cells, dtype=cp.int64)
    cnt = _kernel(cp, "count_joint")
    threads = threads_for(cnt, n)
    cnt(((n + threads - 1) // threads,), (threads,), (cx, cy, cp.int64(n), cp.int32(Ky), joint))
    return joint


def _score_block(cp: Any, name: str, classes_x, freqs_x, classes_y, freqs_y) -> "float | None":
    """Score two class arrays on the device: build their joint table, run the fused kernel ``name`` over it and return the scalar.

    ``freqs_x`` and ``freqs_y`` are the marginal frequencies of each class array. Returns 0.0 for empty input.
    """
    n = len(classes_x)
    fx = cp.ascontiguousarray(cp.asarray(freqs_x, dtype=cp.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
    fy = cp.ascontiguousarray(cp.asarray(freqs_y, dtype=cp.float64))
    Kx, Ky = int(fx.shape[0]), int(fy.shape[0])
    if n == 0:
        return 0.0
    joint = _joint_on_device(cp, classes_x, classes_y, Ky, Kx * Ky, n)
    out = cp.zeros(1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kernel = _kernel(cp, name)
    threads = threads_for(kernel, Kx * Ky)
    kernel((1,), (threads,), (joint, fx, fy, cp.int32(Kx), cp.int32(Ky), cp.int64(n), out), shared_mem=threads * 8)
    return float(out.get()[0])


def compute_mi_from_classes_dev(classes_x, freqs_x, classes_y, freqs_y, dtype=None) -> "float | None":
    """Plug-in MI on the device, equal to ``_class_mi_kernels.compute_mi_from_classes``."""
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    return _score_block(cp, "mi_from_freqs", classes_x, freqs_x, classes_y, freqs_y)


def compute_su_from_classes_dev(classes_x, freqs_x, classes_y, freqs_y, dtype=None) -> "float | None":
    """Symmetric uncertainty on the device, equal to ``_class_mi_kernels.compute_su_from_classes``."""
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    return _score_block(cp, "su_from_freqs", classes_x, freqs_x, classes_y, freqs_y)


def compute_relevance_score_dev(use_su, classes_x, freqs_x, classes_y, freqs_y, dtype=None, use_mm=False, use_cs=False) -> "float | None":
    """Relevance dispatcher on the device: SU when ``use_su``, else MI; ``None`` for the Miller-Madow and Chao-Shen branches (host path)."""
    if use_cs or use_mm:
        return None
    if use_su:
        return compute_su_from_classes_dev(classes_x, freqs_x, classes_y, freqs_y)
    return compute_mi_from_classes_dev(classes_x, freqs_x, classes_y, freqs_y)


def weighted_class_freqs_dev(classes, weights, n_classes) -> "np.ndarray | None":
    """Weighted class frequencies on the device, equal to ``_class_mi_kernels.weighted_class_freqs(classes, weights, n_classes)``."""
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    cl = cp.ascontiguousarray(cp.asarray(classes, dtype=cp.int64))
    w = cp.ascontiguousarray(cp.asarray(weights, dtype=cp.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
    n = int(cl.shape[0])
    nc = int(n_classes)
    out = cp.zeros(nc, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    total = cp.zeros(1, dtype=cp.float64)
    if n == 0 or nc == 0:
        return out.get()  # type: ignore[no-any-return]
    if nc <= 128:
        # a block-local histogram absorbs the per-row atomics (the global form serialised every row on the same few words)
        acc = _kernel(cp, "weighted_accum_shared")
        threads = 256
        acc((48,), (threads,), (cp.asarray(cl), w, cp.int64(n), cp.int32(nc), out, total), shared_mem=8 * 32 * (nc + 1))
    else:
        acc = _kernel(cp, "weighted_accum")
        threads = threads_for(acc, n)
        acc(((n + threads - 1) // threads,), (threads,), (cp.asarray(cl), w, cp.int64(n), out, total))
    norm = _kernel(cp, "weighted_normalise")
    threads = threads_for(norm, nc)
    norm(((nc + threads - 1) // threads,), (threads,), (total, cp.int32(nc), out))
    return out.get()  # type: ignore[no-any-return]


__all__ = ["compute_mi_from_classes_dev", "compute_su_from_classes_dev", "compute_relevance_score_dev", "weighted_class_freqs_dev"]
