"""GPU twin of the plug-in mutual-information terms of ``_cat_triple_fe.triple_interaction_information``: ``II3(a, b, c; y)``.

The host builds seven plug-in MIs ``I(joint; y)`` (the three-way joint, the three pair joints, the three singles) and combines them as
``I(abc) - (I(ab) + I(ac) + I(bc)) + (I(a) + I(b) + I(c))``, each MI floored at zero. The twin runs them in one fused launch: block ``t`` owns
term ``t`` and its threads stride over the rows once, counting the joint cell, the x-marginal and the y-marginal with ``atomicAdd`` into one
device buffer per table; a second launch sums ``c * log(c * n / (cx * cy))`` over the cells of each term in shared memory and floors it at zero.

Inputs are dense categorical codes (``0 .. K-1``) and dense target classes, the same codes the host builds in ``_dense_codes`` and
``_bin_target``. The host ``_plug_in_mi`` is invariant to the label order, so the value equals the host value up to the rounding of the
logs. Selection equivalence is the bar.

Type-generic source: ``{REAL}`` is the accumulator type, one compiled module per type.

Device memory: three code columns and the target per call (a column block of width four), and the cell tables of the triple (bounded by the product of the three cardinalities); the caller's row block bounds the rest.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading

#: Largest device table (joint cells times the target classes) the twin takes; beyond it the host path runs.
_MAX_CELLS = 1 << 27

#: The seven MI terms as bit masks over (a, b, c): bit 1 is a, bit 2 is b, bit 4 is c; order is abc, ab, ac, bc, a, b, c.
_TERM_MASKS = (7, 3, 5, 6, 1, 2, 4)

_SRC = r"""
extern "C" __global__ void ii3_count(
        const long long* __restrict__ ca, const long long* __restrict__ cb, const long long* __restrict__ cc,
        const long long* __restrict__ y, const long long n, const long long ny,
        const int* __restrict__ mask, const long long* __restrict__ ka, const long long* __restrict__ kb, const long long* __restrict__ kc,
        const long long* __restrict__ off_cell, const long long* __restrict__ off_x, const long long* __restrict__ off_y,
        long long* __restrict__ cells, long long* __restrict__ cx, long long* __restrict__ cy)
{
    const int t = blockIdx.y;
    const int m = mask[t];
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride) {
        long long key = 0;
        if (m & 1) key = key * ka[0] + ca[i];
        if (m & 2) key = key * kb[0] + cb[i];
        if (m & 4) key = key * kc[0] + cc[i];
        const long long yi = y[i];
        atomicAdd((unsigned long long*)&cells[off_cell[t] + key * ny + yi], 1ULL);
        atomicAdd((unsigned long long*)&cx[off_x[t] + key], 1ULL);
        atomicAdd((unsigned long long*)&cy[off_y[t] + yi], 1ULL);
    }
}

extern "C" __global__ void ii3_mi(
        const long long* __restrict__ cells, const long long* __restrict__ cx, const long long* __restrict__ cy,
        const long long* __restrict__ off_cell, const long long* __restrict__ off_x, const long long* __restrict__ off_y,
        const long long* __restrict__ kx_t, const long long n, const long long ny,
        {REAL}* __restrict__ out)
{
    const int t = blockIdx.x;
    const long long ncell = kx_t[t] * ny;
    __shared__ {REAL} sh[256];
    {REAL} acc = {REAL}(0.0);
    const {REAL} nn = (({REAL})n);
    for (long long j = threadIdx.x; j < ncell; j += blockDim.x) {
        const long long c = cells[off_cell[t] + j];
        if (c > 0) {
            const long long x = j / ny;
            const long long yv = j - x * ny;
            const {REAL} num = ({REAL})c * nn;
            const {REAL} den = ({REAL})cx[off_x[t] + x] * ({REAL})cy[off_y[t] + yv];
            acc += ({REAL})c * log(num / den);
        }
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const {REAL} mi = sh[0] / nn;
        out[t] = mi > ({REAL})0.0 ? mi : ({REAL})0.0;
    }
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernels(cp: Any, real: str) -> tuple:
    """The two kernels compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            mod = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",))
            _MODULES_BY_REAL[real] = (mod.get_function("ii3_count"), mod.get_function("ii3_mi"))
        return _MODULES_BY_REAL[real]  # type: ignore[no-any-return]


def _dense_k(*codes: Any) -> int:
    """Cardinality of the codes: ``max + 1`` (``1`` for empty input)."""
    return max(1, max((int(c.max()) + 1 if c.size else 1) for c in codes))


def ii3_dev(ca: Any, cb: Any, cc: Any, y_codes: Any, n_y: int, real: str = "double") -> float:
    """Device twin of the II3 of ``triple_interaction_information`` computed from dense codes: ``I(abc;y) - (I(ab;y)+I(ac;y)+I(bc;y)) + (I(a;y)+I(b;y)+I(c;y))``.

    ``ca``, ``cb``, ``cc`` are the dense non-negative codes of the three categoricals and ``y_codes`` the dense target classes in ``[0, n_y)``. Raises
    ``ValueError`` when the joint tables exceed the device budget, so the caller keeps the host path.
    """
    import cupy as cp

    a = cp.ascontiguousarray(cp.asarray(ca, dtype=cp.int64).ravel())
    b = cp.ascontiguousarray(cp.asarray(cb, dtype=cp.int64).ravel())
    c = cp.ascontiguousarray(cp.asarray(cc, dtype=cp.int64).ravel())
    y = cp.ascontiguousarray(cp.asarray(y_codes, dtype=cp.int64).ravel())
    n = int(a.shape[0])
    if n == 0:
        return 0.0
    ka, kb, kc = _dense_k(a), _dense_k(b), _dense_k(c)
    comp_k = {1: ka, 2: kb, 4: kc}
    kx_t = np.empty(len(_TERM_MASKS), dtype=np.int64)
    for t, m in enumerate(_TERM_MASKS):
        kx_t[t] = int(np.prod([comp_k[bit] for bit in (1, 2, 4) if m & bit], dtype=np.int64))
    cell_sizes = kx_t * int(n_y)
    if int(cell_sizes.sum()) > _MAX_CELLS:
        raise ValueError("joint tables exceed the device budget; the host computes the II3")
    off_cell = np.concatenate(([0], np.cumsum(cell_sizes)[:-1])).astype(np.int64)
    off_x = np.concatenate(([0], np.cumsum(kx_t)[:-1])).astype(np.int64)
    off_y = np.arange(len(_TERM_MASKS), dtype=np.int64) * int(n_y)
    cells = cp.zeros(int(cell_sizes.sum()), dtype=cp.int64)
    cx = cp.zeros(int(kx_t.sum()), dtype=cp.int64)
    cy = cp.zeros(len(_TERM_MASKS) * int(n_y), dtype=cp.int64)
    # Intentional float64: the MI terms are accumulated in double precision (the ``float`` module serves the float32 criterion)
    real_dt = cp.float64 if real == "double" else cp.float32
    out = cp.zeros(len(_TERM_MASKS), dtype=real_dt)
    k_count, k_mi = _kernels(cp, real)
    ca_d, cb_d, cc_d, y_d = (cp.asarray(v) for v in (a, b, c, y))
    mask_d = cp.asarray(np.array(_TERM_MASKS, dtype=np.int32))
    ka_d, kb_d, kc_d = (cp.asarray(np.array([k], dtype=np.int64)) for k in (ka, kb, kc))
    offc_d, offx_d, offy_d, kxt_d = (cp.asarray(v) for v in (off_cell, off_x, off_y, kx_t))
    threads = threads_for(k_count, int(ca.shape[0]))
    blocks = min(1024, (n + threads - 1) // threads)
    k_count((blocks, len(_TERM_MASKS)), (threads,), (ca_d, cb_d, cc_d, y_d, np.int64(n), np.int64(n_y), mask_d, ka_d, kb_d, kc_d, offc_d, offx_d, offy_d, cells, cx, cy))
    k_mi((len(_TERM_MASKS),), (threads,), (cells, cx, cy, offc_d, offx_d, offy_d, kxt_d, np.int64(n), np.int64(n_y), out))
    # Intentional float64: the II3 combination is summed in double precision, as the host does
    mi = out.get().astype(np.float64)
    return float(mi[0] - (mi[1] + mi[2] + mi[3]) + (mi[4] + mi[5] + mi[6]))


__all__ = ["ii3_dev"]
