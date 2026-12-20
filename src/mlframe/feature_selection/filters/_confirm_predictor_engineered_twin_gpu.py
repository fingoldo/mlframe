"""GPU twin of ``_confirm_predictor_engineered._occupied_cells_over``: the number of distinct ``(base class, variables...)`` tuples among the rows.

The host counts the occupied cells of a joint with a bit map (or a hash set for a large span). The twin marks every row's cell in one device
bit map with ``atomicOr`` and then popcounts the words in a second launch of the same module. A code outside its bins, or a cell index outside
``span``, sets a flag and the function returns ``-1`` as the host does, so the caller keeps ``merge_vars``. Only the folded variables go up (a column block of the code matrix).

The kernel is integer-only (the counts are exact), so it has no float type and the ``{REAL}`` placeholder is absent; one compiled module serves
every call. Selection equivalence is the bar: the count is equal to the host count for every input.

Criterion dtype: none, the kernel is integer-only (no float operand, so no ``crit_float_dtype`` choice applies).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pyutilz.performance.gpu_hw_launch import block_size_for
import threading

#: Largest cell span the device bit map takes (matches the host ``_MAX_CELL_SPAN``): 2**28 bits is 32 MB on the device.
_MAX_CELL_SPAN = 1 << 28

_SRC = r"""
extern "C" __global__ void occ_mark(
        const {XT}* __restrict__ base, const int* __restrict__ fdT, const long long n, const long long F,
        const long long* __restrict__ vars, const long long V, const long long* __restrict__ nbins, const long long span,
        unsigned long long* __restrict__ bits, int* __restrict__ bad)
{
    // fdT is the factor codes column-major (F rows of n): consecutive threads read consecutive rows of one column
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    {XT} key = base[i];
    for (long long k = 0; k < V; ++k) {
        const long long v = vars[k];
        const long long code = (long long)fdT[v * n + i];
        if (code < 0 || code >= nbins[v]) { atomicExch(bad, 1); return; }
        key = key * nbins[v] + code;
    }
    if (key >= span) { atomicExch(bad, 1); return; }
    atomicOr(&bits[key >> 6], 1ULL << (key & 63));
}

extern "C" __global__ void occ_popcount(const unsigned long long* __restrict__ bits, const long long words,
                                       unsigned long long* __restrict__ total)
{
    const long long w = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (w >= words) return;
    const unsigned long long c = (unsigned long long)__popcll(bits[w]);
    if (c) atomicAdd(total, c);
}
"""

_MODULE: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernels(cp: Any) -> tuple:
    """The two kernels of the module, compiled once per process."""
    with _CACHE_LOCK:
        if "mod" not in _MODULE:
            mod = cp.RawModule(code=_SRC.replace("{XT}", "long long"), options=("--std=c++14",))
            _MODULE["mod"] = (mod.get_function("occ_mark"), mod.get_function("occ_popcount"))
        return _MODULE["mod"]  # type: ignore[no-any-return]


def occupied_cells_dev(base_classes: Any, factors_data: Any, vars_indices: Any, factors_nbins: Any, span: int) -> int:
    """Device twin of ``_occupied_cells_over``: distinct ``(base class, variables...)`` tuples among the rows, or ``-1`` when a code falls outside its bins.

    ``base_classes`` is ``(n,)`` integer classes, ``factors_data`` the ``(n, F)`` integer codes, ``vars_indices`` the columns folded in, ``factors_nbins``
    their bin counts, ``span`` the cell space (``base classes x bins of the folded variables``). Raises ``ValueError`` when ``span`` exceeds the device
    bit map, so the caller keeps the host path.
    """
    import cupy as cp

    if span > _MAX_CELL_SPAN:
        raise ValueError("cell span exceeds the device bit map; the host counts it")
    base = cp.ascontiguousarray(cp.asarray(base_classes, dtype=cp.int64).ravel())
    n = int(base.shape[0])
    if n == 0:
        return 0
    # column block: only the folded variables go up, so device memory is (n, V) whatever the width F of the code matrix is
    vars_h = np.asarray(vars_indices.get() if hasattr(vars_indices, "get") else vars_indices, dtype=np.int64).ravel()
    nb_h = np.asarray(factors_nbins.get() if hasattr(factors_nbins, "get") else factors_nbins, dtype=np.int64).ravel()
    from ._fast_host_ops import take_columns

    fdT = cp.ascontiguousarray(cp.asarray(take_columns(factors_data, vars_h), dtype=cp.int32).T)  # (V, n): the kernel reads the codes of one variable across the rows
    F = int(fdT.shape[0])
    vars_d = cp.arange(F, dtype=cp.int64)
    nb_d = cp.ascontiguousarray(cp.asarray(nb_h[vars_h]))
    words = (int(span) + 63) >> 6
    bits = cp.zeros(words, dtype=cp.uint64)
    bad = cp.zeros(1, dtype=cp.int32)
    total = cp.zeros(1, dtype=cp.uint64)
    k_mark, k_pop = _kernels(cp)
    threads = block_size_for(k_mark, work_items=n)
    k_mark(
        ((n + threads - 1) // threads,), (threads,),
        (base, fdT, cp.int64(n), cp.int64(F), vars_d, cp.int64(int(vars_d.shape[0])), nb_d, cp.int64(int(span)), bits, bad),
    )
    if int(bad.get()[0]):
        return -1
    threads_p = block_size_for(k_pop, work_items=words)
    k_pop(((words + threads_p - 1) // threads_p,), (threads_p,), (bits, cp.int64(words), total))
    return int(total.get()[0])


__all__ = ["occupied_cells_dev"]
