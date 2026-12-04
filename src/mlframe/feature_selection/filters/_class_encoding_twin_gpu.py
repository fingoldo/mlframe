"""GPU twin of ``info_theory._class_encoding.joint_freqs_2var`` and ``joint_entropy_2var``: the joint histogram of a column pair, its normalised non-empty frequencies, and the joint entropy.

Three kernels, one module per type. ``joint_counts`` counts every row into the ``nb_a * nb_b`` cells with 64-bit global atomics, so the pair never gets a merged class array. An out-of-range class id sets a flag that the wrapper turns into the same ``ValueError`` the host raises. ``joint_entropy_reduce`` is a block reduction of ``-p log p`` over the cells in double precision, and ``joint_compact`` writes the non-empty normalised frequencies in ascending class-id order, which is the order the host entropy reads them in.

Device memory: the row-major form streams the pair in row blocks (at most ``_BLOCK_BYTES`` of the two class columns per launch, counts accumulated across blocks); a matrix of at most ``_BLOCK_BYTES`` is read through the resident column-major copy of the resident-operand cache (one copy for every pair of the matrix), a larger one always streams. The histogram itself is nb_a * nb_b cells.

Type-generic source: ``{REAL}`` is the type of the returned frequencies. Selection equivalence is the bar: the device reduction order differs from the host's sequential sum by round-off only.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._fe_resident_operands import resident_column_major
from ._device_blocks import item_blocks
from ._twin_launch import threads_for
import threading

_SRC = r"""
typedef {ACC} acc_t; // Intentional float64: the entropy sum and the normalised probabilities are 64-bit, as the host computes them

__device__ acc_t block_sum(acc_t v, acc_t* red)
{
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const acc_t r = red[0];
    __syncthreads();
    return r;
}

// coalescing-ok: one thread per row of a row-major matrix built for this call; a copy made for one call costs more than the strided read (twin_wiring_candidates.md, strided-read table); a shared column-major copy is read by joint_counts_cm
extern "C" __global__ void joint_counts(const int* __restrict__ factors, const long long n, const int F, const int ia, const int ib,
        const int nb_a, const int nb_b, unsigned long long* __restrict__ counts, int* __restrict__ err)
{
    const long long r = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (r >= n) return;
    const int ca = factors[r * F + ia];
    const int cb = factors[r * F + ib];
    if (ca < 0 || ca >= nb_a || cb < 0 || cb >= nb_b) {
        atomicExch(err, 1);
        return;
    }
    atomicAdd(&counts[ca + cb * nb_a], 1ULL);
}

extern "C" __global__ void joint_counts_cm(const int* __restrict__ factors_t, const long long n, const int ia, const int ib,
        const int nb_a, const int nb_b, unsigned long long* __restrict__ counts, int* __restrict__ err)
{
    const long long r = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (r >= n) return;
    const int ca = factors_t[(long long)ia * n + r];
    const int cb = factors_t[(long long)ib * n + r];
    if (ca < 0 || ca >= nb_a || cb < 0 || cb >= nb_b) {
        atomicExch(err, 1);
        return;
    }
    atomicAdd(&counts[ca + cb * nb_a], 1ULL);
}

extern "C" __global__ void joint_entropy_reduce(const unsigned long long* __restrict__ counts, const long long n, const int size,
        {ACC}* __restrict__ out)
{
    extern __shared__ unsigned char smem[];
    acc_t* red = (acc_t*)smem;
    const int tid = threadIdx.x, bd = blockDim.x;
    const acc_t inv_n = (acc_t)1 / (acc_t)n;
    acc_t part = 0;
    for (int c = tid; c < size; c += bd) {
        const unsigned long long cnt = counts[c];
        if (cnt != 0) {
            const acc_t p = (acc_t)cnt * inv_n;
            part += log(p) * p;
        }
    }
    const acc_t h = block_sum(part, red);
    if (tid == 0) out[0] = -h;
}

extern "C" __global__ void joint_compact(const unsigned long long* __restrict__ counts, const long long n, const int size,
        {REAL}* __restrict__ freqs, int* __restrict__ n_nonzero)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const acc_t inv_n = (acc_t)1 / (acc_t)n;
    int k = 0;
    for (int c = 0; c < size; ++c) {
        const unsigned long long cnt = counts[c];
        if (cnt != 0) {
            freqs[k++] = ({REAL})((acc_t)cnt * inv_n);
        }
    }
    n_nonzero[0] = k;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()
_NP_REAL = {"double": np.float64, "float": np.float32}  # Intentional float64: the double entry is the float64 criterion type
_SHARED_BYTES = 8 * 256
_BLOCK_BYTES = 256 << 20  # device bytes of the two class columns of one row block


def _kernels(cp: Any, real: str) -> dict:
    """The three kernels compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")  # Intentional float64: accumulator type
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES[real] = {n: mod.get_function(n) for n in ("joint_counts", "joint_counts_cm", "joint_entropy_reduce", "joint_compact")}
        return _MODULES[real]  # type: ignore[no-any-return]


def _block(threads: int) -> int:
    """The largest power of two not above ``threads``."""
    b = 1
    while b * 2 <= max(1, threads):
        b *= 2
    return b


def _counts(cp: Any, K: dict, factors_data: np.ndarray, ia: int, ib: int, nb_a: int, nb_b: int, col_major: bool = True) -> tuple:
    """Device joint histogram of the pair ``(ia, ib)``: ``(counts, n, size)``; raises ``ValueError`` on an out-of-range class id, as the host does."""
    n = int(factors_data.shape[0])
    size = int(nb_a) * int(nb_b)
    counts = cp.zeros(max(size, 1), dtype=cp.uint64)
    err = cp.zeros(1, dtype=cp.int32)
    resident = col_major and int(np.asarray(factors_data).size) * 4 <= _BLOCK_BYTES  # a matrix that fits is cached once for every pair; a larger one streams the two columns of the pair
    if resident:
        ft = resident_column_major(factors_data, "class_encoding_factors", dtype=np.int32)
        t = threads_for(K["joint_counts_cm"], n)
        K["joint_counts_cm"](((n + t - 1) // t,), (t,), (ft, cp.int64(n), cp.int32(ia), cp.int32(ib), cp.int32(nb_a), cp.int32(nb_b), counts, err))
    else:
        for r0, r1 in item_blocks(cp, n, 8, _BLOCK_BYTES):
            f = cp.ascontiguousarray(cp.asarray(np.asarray(factors_data)[r0:r1][:, [ia, ib]], dtype=cp.int32))
            t = threads_for(K["joint_counts"], r1 - r0)
            K["joint_counts"](((r1 - r0 + t - 1) // t,), (t,), (f, cp.int64(r1 - r0), cp.int32(2), cp.int32(0), cp.int32(1), cp.int32(nb_a), cp.int32(nb_b), counts, err))
    if int(err.get()[0]):
        raise ValueError("2-var joint kernel: class id out of range for the declared number of bins")
    return counts, n, size


def joint_entropy_2var_dev(factors_data: np.ndarray, ia: int, ib: int, nb_a: int, nb_b: int, real: str = "double") -> "float | None":
    """Device twin of ``joint_entropy_2var``: ``H(X_ia, X_ib)`` in nats, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    K = _kernels(cp, real)
    counts, n, size = _counts(cp, K, factors_data, ia, ib, nb_a, nb_b)
    if n == 0:
        return 0.0
    bd = _block(threads_for(K["joint_entropy_reduce"], size))
    out = cp.zeros(1, dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    K["joint_entropy_reduce"]((1,), (bd,), (counts, cp.int64(n), cp.int32(size), out), shared_mem=8 * bd)
    return float(out.get()[0])


def joint_freqs_2var_dev(factors_data: np.ndarray, ia: int, ib: int, nb_a: int, nb_b: int, real: str = "double") -> "np.ndarray | None":
    """Device twin of ``joint_freqs_2var``: the normalised non-empty joint frequencies in ascending class-id order, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    K = _kernels(cp, real)
    counts, n, size = _counts(cp, K, factors_data, ia, ib, nb_a, nb_b)
    if n == 0:
        return np.zeros(0, dtype=_NP_REAL[real])
    freqs = cp.zeros(max(size, 1), dtype=_NP_REAL[real])
    n_nz = cp.zeros(1, dtype=cp.int32)
    K["joint_compact"]((1,), (1,), (counts, cp.int64(n), cp.int32(size), freqs, n_nz))
    return freqs[: int(n_nz.get()[0])].get()  # type: ignore[no-any-return]
