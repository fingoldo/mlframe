"""GPU twin of ``_fe_sufficient_summary._shannon_entropy_nats``: the plug-in Shannon entropy (nats) of an integer-coded array.

The host function bincounts the non-negative codes and sums ``-p log p`` over the occupied bins. The twin runs two fused launches on the device:
a histogram kernel (one thread per row, ``atomicAdd`` into the bin counts) and an entropy kernel (one thread per bin, ``-p log p`` accumulated
into a double scalar). Counts are exact integers, so the histogram matches ``np.bincount`` bit for bit; the entropy differs from the host only in
the order of the double-precision sum.

Type-generic source: ``{REAL}`` is the probability type of the entropy kernel, one compiled module per type. Selection equivalence is the bar.

Device memory: one column per call (a column block of width one) with the vectors of the same length that the kernel needs, so the footprint is the row count of the call times a few words and does not depend on how many columns the caller scores; the caller's row block bounds it. The count table is one row per code value.
"""

from __future__ import annotations

from typing import Any

from pyutilz.performance.gpu_hw_launch import block_size_for

import numpy as np
import threading

_SRC = r"""
extern "C" __global__ void hist_codes(const long long* __restrict__ codes, const long long n, unsigned long long* __restrict__ counts)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const long long c = codes[i];
    if (c >= 0) atomicAdd(&counts[c], 1ULL);
}

// dtype-ok: the output is the 64-bit accumulator the caller allocates with cp.zeros(dtype=64-bit) just before the launch
extern "C" __global__ void entropy_bins(const unsigned long long* __restrict__ counts, const long long nbins, const {ACC} total,
                                        {ACC}* __restrict__ out)
{
    const long long b = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (b >= nbins) return;
    const unsigned long long c = counts[b];
    if (c == 0ULL) return;
    const {REAL} p = ({REAL})(({ACC})c / total);
    atomicAdd(out, ({ACC})(-p * log(p)));
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernels(cp: Any, real: str) -> tuple:
    """The histogram and entropy kernels compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES_BY_REAL[real] = (mod.get_function("hist_codes"), mod.get_function("entropy_bins"))
        return _MODULES_BY_REAL[real]  # type: ignore[no-any-return]


def shannon_entropy_nats_dev(codes: Any, nbins_hint: int = 0, real: str = "double") -> float:
    """Device twin of ``_shannon_entropy_nats(codes, nbins_hint)``: the entropy in nats as a Python float.

    ``codes`` may be a numpy or cupy integer array; negative codes are skipped as the host does.
    """
    import cupy as cp

    c = cp.ascontiguousarray(cp.asarray(codes).astype(cp.int64).ravel())
    if c.size == 0:
        return 0.0
    minlen = int(max(int(c.max().item()) + 1, int(nbins_hint)))
    hist_k, ent_k = _kernels(cp, real)
    counts = cp.zeros(minlen, dtype=cp.uint64)
    n = int(c.shape[0])
    threads = block_size_for(hist_k, work_items=n)
    hist_k(((n + threads - 1) // threads,), (threads,), (c, cp.int64(n), counts))
    # Intentional float64: entropy and MI are differences of entropies, which need double; the total and the output accumulator are double
    total = float(counts.sum().item())
    if total <= 0:
        return 0.0
    # Intentional float64: entropy accumulator kept in double precision (the host sums in double)
    out = cp.zeros(1, dtype=cp.float64)
    threads = block_size_for(ent_k, work_items=minlen)
    # Intentional float64: statistic kept in double precision for the selection comparison
    ent_k(((minlen + threads - 1) // threads,), (threads,), (counts, cp.int64(minlen), np.float64(total), out))
    return float(out.item())


__all__ = ["shannon_entropy_nats_dev"]
