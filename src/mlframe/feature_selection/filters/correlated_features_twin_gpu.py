"""GPU twin of ``correlated_features._su_pairs_python`` / ``_su_pairs_njit``: the pairwise symmetric-uncertainty matrix from integer codes.

One block per unordered column pair ``(a, b)`` with ``a < b``. The block builds the joint histogram of the two code columns in shared memory with
``atomicAdd`` over the rows, then thread 0 takes the joint entropy and writes ``SU = 2 (H_a + H_b - H_ab) / (H_a + H_b)`` (0 when the denominator is
at most 1e-12, and clipped at 0) to both ``(a, b)`` and ``(b, a)``. The diagonal stays 0. The joint table needs ``ncats[a] * ncats[b]`` cells, so the
shared memory is sized to the largest pair of the call.

Type-generic source: ``{REAL}`` is the type of the entropies and of the output; the histogram counts are exact integers and the entropy sums are double.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void su_pairs_{REAL}(const long long* __restrict__ codes, const long long n, const long long p,
                                           const long long* __restrict__ ncats, const {REAL}* __restrict__ h, {REAL}* __restrict__ su)
{
    extern __shared__ int joint[];
    const long long q = blockIdx.x;
    // map the block index to the upper-triangle pair (a, b), a < b, row by row
    long long a = 0;
    long long rem = q;
    while (rem >= p - 1 - a) {
        rem -= p - 1 - a;
        a++;
    }
    const long long b = a + 1 + rem;
    const long long nb = ncats[b];
    const long long cells = ncats[a] * nb;
    for (long long i = threadIdx.x; i < cells; i += blockDim.x) joint[i] = 0;
    __syncthreads();
    for (long long r = threadIdx.x; r < n; r += blockDim.x) {
        atomicAdd(&joint[codes[r * p + a] * nb + codes[r * p + b]], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double h_ab = 0.0;
        for (long long k = 0; k < cells; k++) {
            const int c = joint[k];
            if (c > 0) {
                const double pr = (double)c / (double)n;
                h_ab -= pr * log(pr);
            }
        }
        const double ha = (double)h[a];
        const double hb = (double)h[b];
        const double denom = ha + hb;
        double val = 0.0;
        if (denom > 1e-12) {
            val = 2.0 * (ha + hb - h_ab) / denom;
            if (val < 0.0) val = 0.0;
        }
        su[a * p + b] = ({REAL})val;
        su[b * p + a] = ({REAL})val;
    }
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            _MODULES_BY_REAL[real] = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",)).get_function(f"su_pairs_{real}")
        return _MODULES_BY_REAL[real]


def su_pairs_dev(codes: Any, ncats: Any, h: Any, real: str = "double") -> Any:
    """``(p, p)`` device matrix equal to ``_su_pairs_python(codes, ncats, h)``.

    ``codes``: ``(n, p)`` integer codes of every column (row-major), ``ncats``: the number of codes of every column, ``h``: the entropy of every column
    (in nats), as the host takes them."""
    import cupy as cp

    # Intentional float64: the ``double`` module keeps the entropies and the SU matrix in double precision, as the host does
    dtype = cp.float64 if real == "double" else cp.float32
    codes_d = cp.ascontiguousarray(cp.asarray(codes, dtype=cp.int64))
    n, p = int(codes_d.shape[0]), int(codes_d.shape[1])
    su = cp.zeros((p, p), dtype=dtype)
    if p < 2 or n == 0:
        return su
    ncats_h = np.asarray(ncats, dtype=np.int64).ravel()
    ncats_d = cp.asarray(ncats_h)
    h_d = cp.ascontiguousarray(cp.asarray(h, dtype=dtype).ravel())
    max_cells = int(max(int(ncats_h[a]) * int(ncats_h[b]) for a in range(p) for b in range(a + 1, p)))
    n_pairs = p * (p - 1) // 2
    _kernel(cp, real)(
        (n_pairs,),
        (threads_for(_kernel(cp, real), n_pairs),),
        (codes_d, cp.int64(n), cp.int64(p), ncats_d, h_d, su),
        shared_mem=max_cells * 4,
    )
    return su
