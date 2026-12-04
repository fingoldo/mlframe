"""GPU twin of ``_target_encoding_fe._per_cat_centered_moments_njit``: per-category ``(cnt, mean, m2, m3, m4)`` of a target column in two fused launches.

The host function is a two-pass centred accumulation: a pass gives the per-category count and sum, the means follow, and a second pass accumulates
``(y - mean[cat])**k`` for k = 2, 3, 4 directly (no algebraic expansion, so no cancellation on large offsets). The twin keeps that structure: the
first kernel scatters count and sum with ``atomicAdd``, the second scatters the centred powers, both one thread per row on a grid-stride loop.
The accumulators are double precision on both module types, as on the host; ``{REAL}`` is the type of the target values only.

Type-generic source: ``{REAL}`` is the value type, one compiled module per type. Selection equivalence is the bar (the atomic order differs from the
sequential host sum, so the values agree to rounding, not bit for bit).

Device memory: one column per call (a column block of width one) with the vectors of the same length that the kernel needs, so the footprint is the row count of the call times a few words and does not depend on how many columns the caller scores; the caller's row block bounds it. The per-category moment tables are one row per category.
"""

from __future__ import annotations

from typing import Any


from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void te_sums_{REAL}(const long long n, const long long* __restrict__ inverse, const {REAL}* __restrict__ y,
                                          {ACC}* __restrict__ cnt, {ACC}* __restrict__ s1)
{
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const long long c = inverse[i];
        atomicAdd(&cnt[c], 1.0);
        atomicAdd(&s1[c], ({ACC})y[i]);
    }
}

extern "C" __global__ void te_centered_{REAL}(const long long n, const long long* __restrict__ inverse, const {REAL}* __restrict__ y,
                                              const {ACC}* __restrict__ mean, {ACC}* __restrict__ m2, {ACC}* __restrict__ m3, {ACC}* __restrict__ m4)
{
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const long long c = inverse[i];
        const {ACC} d = ({ACC})y[i] - mean[c];
        const {ACC} d2 = d * d;
        atomicAdd(&m2[c], d2);
        atomicAdd(&m3[c], d2 * d);
        atomicAdd(&m4[c], d2 * d2);
    }
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernels(cp: Any, real: str) -> tuple:
    """The two fused kernels compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            mod = cp.RawModule(code=_SRC.replace("{REAL}", real).replace("{ACC}", "double"), options=("--std=c++14",))
            _MODULES_BY_REAL[real] = (mod.get_function(f"te_sums_{real}"), mod.get_function(f"te_centered_{real}"))
        return _MODULES_BY_REAL[real]  # type: ignore[no-any-return]


def per_cat_centered_moments_dev(inverse: Any, y: Any, n_cats: int, real: str = "double") -> tuple:
    """Device arrays ``(cnt, mean, m2, m3, m4)``, each of length `
_cats``, equal to ``_per_cat_centered_moments_njit(inverse, y, n_cats)``.

    ``inverse``: the category code of every row (integers in ``[0, n_cats)``). ``y``: the target of every row. ``real`` selects the value type of ``y``."""
    import cupy as cp

    # Intentional float64: the centred moments are accumulated in double precision (two-pass), as on the host
    acc = cp.float64
    inv = cp.ascontiguousarray(cp.asarray(inverse, dtype=cp.int64).ravel())
    # Intentional float64: the ``double`` module reads the target in double precision, as the host does
    dtype = cp.float64 if real == "double" else cp.float32
    y_d = cp.ascontiguousarray(cp.asarray(y, dtype=dtype).ravel())
    n = int(inv.shape[0])
    n_cats = int(n_cats)
    cnt = cp.zeros(n_cats, dtype=acc)
    s1 = cp.zeros(n_cats, dtype=acc)
    m2 = cp.zeros(n_cats, dtype=acc)
    m3 = cp.zeros(n_cats, dtype=acc)
    m4 = cp.zeros(n_cats, dtype=acc)
    if n == 0 or n_cats == 0:
        return cnt, cnt.copy(), m2, m3, m4
    sum_k, centred_k = _kernels(cp, real)
    threads = threads_for(sum_k, n)
    grid = ((n + threads - 1) // threads,)
    sum_k(grid, (threads,), (cp.int64(n), inv, y_d, cnt, s1))
    # the per-category mean of an empty category is 0, as on the host
    mean = cp.where(cnt > 0.0, s1 / cp.maximum(cnt, 1.0), 0.0)
    centred_k(grid, (threads,), (cp.int64(n), inv, y_d, mean, m2, m3, m4))
    return cnt, mean, m2, m3, m4
