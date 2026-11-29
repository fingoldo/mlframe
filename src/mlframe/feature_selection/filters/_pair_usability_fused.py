"""All forms of a pair in one warp: the float32 pair-usability |corr| kernel that reads the rows of a pair once per pass, not once per form.

``batch_pair_usability_corr_gpu``'s warp kernel gives one warp to each (pair, form): the five pair forms of one pair read the same three rows (``y``, ``x0``, ``x1``) five times in each of the two passes (the
mean pass and the centred-moment pass), and a warp does a few flops per loaded element. Here one warp takes the whole pair: each pass loads a row triple once, evaluates every form from it, and keeps the
per-form counts and sums in registers (``NF`` is a compile-time constant, the forms are unrolled). The arithmetic of every form is the generic kernel's term for term (the same strided per-lane partial sums in
the same order, the same shuffle reduction, the same guards), so the values are equal to it: 0.0 maximum difference over every pair and form at 5000 to 100000 rows and 300 to 40000 pairs, and 3.4 to 3.7 times
faster (150000 pairs x 5 forms x 30000 rows: 4.17 s -> 1.15 s on a GTX 1050 Ti). float32 only (the double path stays on the generic kernel). The generic kernel is kept: ``MLFRAME_USABILITY_CORR_KERNEL=warp``
selects it.
"""

from __future__ import annotations

import threading
from typing import Any, cast

import numpy as np

_SRC = r"""
extern "C" __global__ void pair_corr_fused(const {REAL}* __restrict__ y, const {REAL}* __restrict__ ops, const long long* __restrict__ pa, const long long* __restrict__ pb,
    const int n_rows, const int n_pairs, const {ACC} eps, const {REAL} cv2, {REAL}* __restrict__ out) {
    const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long p = gid >> 5;
    const int lane = threadIdx.x & 31;
    if (p >= n_pairs) return;
    const {REAL}* x0p = ops + pa[p] * (long long)n_rows;
    const {REAL}* x1p = ops + pb[p] * (long long)n_rows;
    const {REAL} nanf_ = __int_as_float(0x7fc00000);
    int cnt[NF];
    {REAL} sa[NF], sv[NF];
#pragma unroll
    for (int f = 0; f < NF; ++f) { cnt[f] = 0; sa[f] = 0.f; sv[f] = 0.f; }
    for (int i = lane; i < n_rows; i += 32) {
        const {REAL} yi = y[i], x0 = x0p[i], x1 = x1p[i];
        {REAL} v[NF];
        FORMS
        const bool yf = isfinite(yi);
#pragma unroll
        for (int f = 0; f < NF; ++f) { if (yf && isfinite(v[f])) { cnt[f] += 1; sa[f] += yi; sv[f] += v[f]; } }
    }
#pragma unroll
    for (int f = 0; f < NF; ++f) {
        for (int o = 16; o > 0; o >>= 1) {
            cnt[f] += __shfl_down_sync(0xFFFFFFFF, cnt[f], o);
            sa[f] += __shfl_down_sync(0xFFFFFFFF, sa[f], o);
            sv[f] += __shfl_down_sync(0xFFFFFFFF, sv[f], o);
        }
        cnt[f] = __shfl_sync(0xFFFFFFFF, cnt[f], 0);
        sa[f] = __shfl_sync(0xFFFFFFFF, sa[f], 0);
        sv[f] = __shfl_sync(0xFFFFFFFF, sv[f], 0);
    }
    {REAL} ma[NF], mv[NF], saa[NF], svv[NF], sav[NF];
#pragma unroll
    for (int f = 0; f < NF; ++f) {
        const {REAL} inv = 1.f / ({REAL})(cnt[f] < 1 ? 1 : cnt[f]);
        ma[f] = sa[f] * inv; mv[f] = sv[f] * inv; saa[f] = 0.f; svv[f] = 0.f; sav[f] = 0.f;
    }
    for (int i = lane; i < n_rows; i += 32) {
        const {REAL} yi = y[i], x0 = x0p[i], x1 = x1p[i];
        {REAL} v[NF];
        FORMS
        const bool yf = isfinite(yi);
#pragma unroll
        for (int f = 0; f < NF; ++f) {
            if (yf && isfinite(v[f])) { const {REAL} da = yi - ma[f], dv = v[f] - mv[f]; saa[f] += da * da; svv[f] += dv * dv; sav[f] += da * dv; }
        }
    }
#pragma unroll
    for (int f = 0; f < NF; ++f) {
        for (int o = 16; o > 0; o >>= 1) {
            saa[f] += __shfl_down_sync(0xFFFFFFFF, saa[f], o);
            svv[f] += __shfl_down_sync(0xFFFFFFFF, svv[f], o);
            sav[f] += __shfl_down_sync(0xFFFFFFFF, sav[f], o);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int f = 0; f < NF; ++f) {
            {REAL} r = 0.f;
            if (cnt[f] >= 2) {
                const {REAL} fc = ({REAL})cnt[f];
                if (!(saa[f] <= fc * cv2 * ma[f] * ma[f] || svv[f] <= fc * cv2 * mv[f] * mv[f])) {
                    const {REAL} den = sqrtf(saa[f]) * sqrtf(svv[f]);
                    if (den > 0.f) { const {REAL} c = sav[f] / den; if (isfinite(c)) r = c < 0.f ? -c : c; }
                }
            }
            out[p * NF + f] = r;
        }
    }
}
"""

#: C expression of each form id (``batch_pair_usability_corr_gpu.FORM_*``), the near-zero divisor giving NaN as ``_eval_form_nan`` does.
_FORM_C = {
    0: "x0",
    1: "x1",
    2: "x0 * x0",
    3: "x1 * x1",
    4: "((double)fabsf(x1) >= eps ? x0 / x1 : nanf_)",
    5: "((double)fabsf(x0) >= eps ? x1 / x0 : nanf_)",
    6: "((double)fabsf(x1) >= eps ? (x0 * x0) / x1 : nanf_)",
    7: "((double)fabsf(x0) >= eps ? (x1 * x1) / x0 : nanf_)",
    8: "x0 * x1",
}
_KERNELS: dict = {}
_LOCK = threading.Lock()
_THREADS = 128


def _kernel_for(cp: Any, form_ids: "tuple[int, ...]") -> Any:
    """The kernel compiled for exactly these forms (compiled once per form list)."""
    with _LOCK:
        kernel = _KERNELS.get(form_ids)
        if kernel is None:
            forms = "\n        ".join(f"v[{k}] = {_FORM_C[f]};" for k, f in enumerate(form_ids))
            module = cp.RawModule(code=f"#define NF {len(form_ids)}\n" + _SRC.replace("{REAL}", "float").replace("{ACC}", "double").replace("FORMS", forms))
            kernel = _KERNELS[form_ids] = module.get_function("pair_corr_fused")
        return kernel


def fused_pair_corr_f32(y: Any, operand_matrix: Any, pair_a: Any, pair_b: Any, form_ids: np.ndarray, eps: float, cv2: float) -> "np.ndarray | None":
    """``(n_pairs, n_forms)`` float32 |corr| of every pair and form, from float32 device or host arrays (``operand_matrix`` ``(operands, rows)`` row-major, pair indices into its rows); ``None`` when a form
    id is unknown (the caller runs the generic kernel). Equal to the generic warp kernel's float32 values."""
    import cupy as cp

    ids = tuple(int(f) for f in np.asarray(form_ids).ravel())
    if not ids or any(f not in _FORM_C for f in ids):
        return None
    y_d = cp.ascontiguousarray(cp.asarray(y, dtype=cp.float32))
    ops_d = cp.ascontiguousarray(cp.asarray(operand_matrix, dtype=cp.float32))
    pa = cp.ascontiguousarray(cp.asarray(pair_a, dtype=cp.int64))
    pb = cp.ascontiguousarray(cp.asarray(pair_b, dtype=cp.int64))
    n_pairs, n_rows = int(pa.shape[0]), int(y_d.shape[0])
    out = cp.empty((n_pairs, len(ids)), dtype=cp.float32)
    if n_pairs == 0:
        return cast(np.ndarray, cp.asnumpy(out))
    blocks = (n_pairs * 32 + _THREADS - 1) // _THREADS
    # Intentional float64: the near-zero divisor threshold crosses as a double, as the kernel declares
    _kernel_for(cp, ids)((blocks,), (_THREADS,), (y_d, ops_d, pa, pb, np.int32(n_rows), np.int32(n_pairs), np.float64(eps), np.float32(cv2), out))  # launch-ok: one warp a (pair, form) and four warps a block: the lane mapping needs a multiple of 32
    return cast(np.ndarray, cp.asnumpy(out))
