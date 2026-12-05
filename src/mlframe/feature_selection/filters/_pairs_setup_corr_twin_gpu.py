"""GPU twin of the pair correlations in ``_feature_engineering_pairs._pairs_setup``: the absolute Pearson of the rank-1 product ``wa * wb`` with the target, and of each factor.

``_prewarp_pair_synergy_gain`` takes ``|corr(wa*wb, y)| - max(|corr(wa, y)|, |corr(wb, y)|)``, and the held-out check of ``_fit_prewarp_and_gate_med_part1`` takes
``|corr(f(a)*g(b), y)|``. Both are one fused kernel here: one block per candidate pair reads ``wa``, ``wb`` and ``y`` once, forms the product in registers, takes the two means
and then the centred sums of the three series against ``y`` with block reductions, and writes ``(|corr(wa*wb, y)|, |corr(wa, y)|, |corr(wb, y)|)``.

A series with a standard deviation below ``1e-12`` gives 0, as the host ``_ac`` helper does. The caller applies its own ``nan_to_num`` and forms the gain.

Type-generic source: ``{REAL}`` is the type of the warped operands and the target, one compiled module per type; the sums are double (``{ACC}``), since the verdict is compared with a
threshold. Selection equivalence is the bar.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._device_blocks import item_blocks
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_BLOCK_BYTES = 256 << 20  # device bytes of one pair block of the two (P, n) operands

_SRC = r"""
typedef {ACC} acc_t; // Intentional float64: the means and the centred sums are accumulated in 64-bit, and the correlations are compared with a threshold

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

// one block per pair p: out[3p + 0] = |corr(wa*wb, y)|, out[3p + 1] = |corr(wa, y)|, out[3p + 2] = |corr(wb, y)|; 0 for a series with std below 1e-12
extern "C" __global__ void pair_synergy_corr_{REAL}(const {REAL}* __restrict__ WA, const {REAL}* __restrict__ WB, const {REAL}* __restrict__ Y,
        const long long n, const long long P, acc_t* __restrict__ out)
{
    extern __shared__ acc_t red[];
    const long long p = blockIdx.x;
    if (p >= P) return;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const {REAL}* wa = WA + p * n;
    const {REAL}* wb = WB + p * n;
    acc_t sy = 0, sa = 0, sb = 0, sp = 0;
    for (long long i = tid; i < n; i += bd) {
        const acc_t a = (acc_t)wa[i], b = (acc_t)wb[i], y = (acc_t)Y[i];
        sy += y;
        sa += a;
        sb += b;
        sp += a * b;
    }
    const acc_t my = block_sum(sy, red) / (acc_t)n;
    const acc_t ma = block_sum(sa, red) / (acc_t)n;
    const acc_t mb = block_sum(sb, red) / (acc_t)n;
    const acc_t mp = block_sum(sp, red) / (acc_t)n;
    acc_t vy = 0, va = 0, vb = 0, vp = 0, cya = 0, cyb = 0, cyp = 0;
    for (long long i = tid; i < n; i += bd) {
        const acc_t a = (acc_t)wa[i], b = (acc_t)wb[i], y = (acc_t)Y[i];
        const acc_t dy = y - my, da = a - ma, db = b - mb, dp = a * b - mp;
        vy += dy * dy;
        va += da * da;
        vb += db * db;
        vp += dp * dp;
        cya += da * dy;
        cyb += db * dy;
        cyp += dp * dy;
    }
    vy = block_sum(vy, red);
    va = block_sum(va, red);
    vb = block_sum(vb, red);
    vp = block_sum(vp, red);
    cya = block_sum(cya, red);
    cyb = block_sum(cyb, red);
    cyp = block_sum(cyp, red);
    if (tid == 0) {
        const acc_t nn = (acc_t)n;
        const bool y_const = sqrt(vy / nn) < (acc_t)1e-12;
        const acc_t sdy = sqrt(vy);
        acc_t r[3];
        r[0] = (y_const || sqrt(vp / nn) < (acc_t)1e-12) ? (acc_t)0 : fabs(cyp / (sqrt(vp) * sdy));
        r[1] = (y_const || sqrt(va / nn) < (acc_t)1e-12) ? (acc_t)0 : fabs(cya / (sqrt(va) * sdy));
        r[2] = (y_const || sqrt(vb / nn) < (acc_t)1e-12) ? (acc_t)0 : fabs(cyb / (sqrt(vb) * sdy));
        out[3 * p + 0] = r[0];
        out[3 * p + 1] = r[1];
        out[3 * p + 2] = r[2];
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The synergy kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")  # Intentional float64: accumulator type
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES[real] = mod.get_function(f"pair_synergy_corr_{real}")
        return _MODULES[real]


def _block(kern: Any, work: int) -> int:
    """Threads per block from the device, rounded down to a power of two (the block reduction needs one)."""
    t = max(32, int(threads_for(kern, max(1, int(work)))))
    return 1 << (t.bit_length() - 1)


def pair_synergy_corr_dev(wa: np.ndarray, wb: np.ndarray, y: np.ndarray, real: str = "double") -> "np.ndarray | None":
    """Device twin of the three absolute correlations for every candidate pair: ``wa`` and ``wb`` are ``(P, n)`` warped operands, ``y`` the ``(n,)`` target.

    Returns ``(P, 3)`` double ``[|corr(wa*wb, y)|, |corr(wa, y)|, |corr(wb, y)|]``, or ``None`` without a usable device.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    dtype = cp.float64 if real == "double" else cp.float32  # Intentional float64: the twin's statistic is compared with the host at double precision
    wa_h = wa if hasattr(wa, "shape") else np.asarray(wa)
    wb_h = wb if hasattr(wb, "shape") else np.asarray(wb)
    P, n = int(wa_h.shape[0]), int(wa_h.shape[1])
    if P == 0:
        return np.zeros((0, 3), dtype=np.float64)  # Intentional float64: statistic output kept in double precision
    Y_d = cp.asarray(y, dtype=dtype).ravel()
    result = np.empty((P, 3), dtype=np.float64)  # Intentional float64: statistic output kept in double precision
    kern = _kernel(cp, real)
    t = _block(kern, n)
    # pair blocks (a column block of the pair operands): the pairs are independent, so the device holds at most _BLOCK_BYTES of the two operand blocks at once whatever P is
    for p0, p1 in item_blocks(cp, P, (2 * n + 3) * 8, _BLOCK_BYTES):
        rows = p1 - p0
        A_d = cp.ascontiguousarray(cp.asarray(wa_h[p0:p1], dtype=dtype))
        B_d = cp.ascontiguousarray(cp.asarray(wb_h[p0:p1], dtype=dtype))
        out = cp.empty(3 * rows, dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
        kern((rows,), (t,), (A_d, B_d, Y_d, cp.int64(n), cp.int64(rows), out), shared_mem=t * 8)  # Intentional float64: shared accumulators are 8 bytes
        result[p0:p1] = out.reshape(rows, 3).get()
    return result


__all__ = ["pair_synergy_corr_dev"]
