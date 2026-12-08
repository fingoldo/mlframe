"""Per-column preparation of the parity scan for a block of float32 columns on the device: the 1 % / 99 % quantiles (the period grid), the finiteness and the raw-column mutual information.

``hybrid_parity_fe_with_recipes`` took, per column on the host: a finite test and two copies down the strided column, ``np.nanquantile`` for the grid, and ``_raw_mi`` (a ``np.unique``, 11 quantile edges, a
searchsorted and the contingency pass): 500 columns, 3 s of the stage at 100000 rows. One radix sort of the block's packed (value, row) keys gives every column in sorted order and the fused kernel ``parity_prep``
reads it once: the quantiles with numpy's linear interpolation (``(n - 1) q``, the ``lerp`` of numpy), the distinct-value count (exact level codes when at most ``_BINS`` of them, else the codes of the unique
quantile edges, ``searchsorted(edges, v, 'right') - 1`` clipped) and the plug-in MI against the class codes in shared memory, with the host's formula and term order. float32 columns and at most ``NC`` classes only; a column
with a non-finite value is flagged for the host. ``parity_prep_njit`` is the host twin of the kernel.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numba
import numpy as np

from ._kernel_types import render
from ._raw_module_cache import RawModuleCache

logger = logging.getLogger(__name__)

__all__ = ["parity_prep_block", "parity_prep_njit", "use_device_parity_prep"]

BINS = 10
NC = 8
_THREADS = 256
_BLOCK_BYTES = 192 << 20

_KERNEL_SRC = r"""
#define BINS 10
#define NC 8
__device__ __forceinline__ {REAL} from_mono(unsigned int u) { return __uint_as_float((u >> 31) ? (u & 0x7fffffffu) : ~u); }
__device__ __forceinline__ {ACC} val_at(const unsigned long long* k, long long i) { return ({ACC})from_mono((unsigned int)(k[i] >> 32)); }
__device__ {ACC} quantile_at(const unsigned long long* k, int n, {ACC} q) {
    // numpy 'linear': virtual index (n - 1) q, gamma its fraction, the lerp taken from the nearer end
    const {ACC} pos = ({ACC})(n - 1) * q;
    long long i0 = (long long)floor(pos);
    {ACC} gamma = pos - ({ACC})i0;
    long long i1 = i0 + 1 < n ? i0 + 1 : n - 1;
    const {ACC} a = val_at(k, i0), b = val_at(k, i1);
    const {ACC} diff = b - a;
    {ACC} r = a + diff * gamma;
    if (gamma >= 0.5) r = b - diff * (1.0 - gamma);
    return r;
}
extern "C" __global__ void parity_prep(const unsigned long long* __restrict__ keys, const unsigned char* __restrict__ ycls, {ACC}* __restrict__ out_lo, {ACC}* __restrict__ out_hi,
                                       {ACC}* __restrict__ out_mi, int* __restrict__ out_ok, const int n, const int ny) {
    // one block per column; keys ascending (value bits << 32 | row)
    __shared__ int starts[256];
    __shared__ int joint[BINS * NC];
    __shared__ {ACC} edges[BINS + 1];
    __shared__ int ok_sh, levels_sh, m_sh;
    const unsigned long long* k = keys + (long long)blockIdx.x * n;
    const int chunk = (n + (int)blockDim.x - 1) / (int)blockDim.x;
    const int lo_i = (int)threadIdx.x * chunk;
    const int hi_i = min(n, lo_i + chunk);
    for (int t = threadIdx.x; t < BINS * NC; t += blockDim.x) joint[t] = 0;
    if (threadIdx.x == 0) {
        const {ACC} vmin = val_at(k, 0), vmax = val_at(k, n - 1);
        ok_sh = (isfinite(vmin) && isfinite(vmax)) ? 1 : 0;
        out_ok[blockIdx.x] = ok_sh;
        if (ok_sh) {
            out_lo[blockIdx.x] = quantile_at(k, n, 0.01);
            out_hi[blockIdx.x] = quantile_at(k, n, 0.99);
        }
    }
    __syncthreads();
    if (!ok_sh) return;
    int c = 0;
    for (int i = lo_i; i < hi_i; ++i) if (i == 0 || (unsigned int)(k[i] >> 32) != (unsigned int)(k[i - 1] >> 32)) ++c;
    starts[threadIdx.x] = c;
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0;
        for (int t = 0; t < (int)blockDim.x; ++t) { const int v = starts[t]; starts[t] = run; run += v; }
        levels_sh = run;
        if (run > BINS) {
            int m = 0;
            {ACC} prev = 0.0;
            for (int j = 0; j <= BINS; ++j) {
                const {ACC} q = (j == BINS) ? 1.0 : ({ACC})j * 0.1;
                const {ACC} e = quantile_at(k, n, q);
                if (m == 0 || e != prev) { edges[m++] = e; prev = e; }
            }
            m_sh = m;
        } else {
            m_sh = 0;
        }
    }
    __syncthreads();
    const int levels = levels_sh, m = m_sh;
    int code_run = 0;
    const int off = starts[threadIdx.x];
    for (int i = lo_i; i < hi_i; ++i) {
        int code;
        if (levels <= BINS) {
            if (i == 0 || (unsigned int)(k[i] >> 32) != (unsigned int)(k[i - 1] >> 32)) ++code_run;
            code = off + code_run - 1;
        } else if (m <= 2) {
            code = 0;
        } else {
            const {ACC} v = val_at(k, i);
            int cnt = 0;
            for (int j = 0; j < m; ++j) cnt += (edges[j] <= v) ? 1 : 0;
            code = cnt - 1;
            if (code < 0) code = 0;
            if (code > m - 2) code = m - 2;
        }
        const int cls = (int)ycls[(int)(k[i] & 0xffffffffULL)];
        atomicAdd(&joint[code * NC + cls], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nx = levels <= BINS ? (levels > 0 ? levels : 1) : (m - 1 > 0 ? m - 1 : 1);
        int px[BINS], py[NC];
        for (int a = 0; a < BINS; ++a) px[a] = 0;
        for (int b = 0; b < NC; ++b) py[b] = 0;
        for (int a = 0; a < nx; ++a) for (int b = 0; b < ny; ++b) { px[a] += joint[a * NC + b]; py[b] += joint[a * NC + b]; }
        {ACC} mi = 0.0;
        for (int a = 0; a < nx; ++a) {
            if (px[a] == 0) continue;
            for (int b = 0; b < ny; ++b) {
                const int nab = joint[a * NC + b];
                if (nab == 0) continue;
                mi += (({ACC})nab / ({ACC})n) * log((({ACC})nab * ({ACC})n) / (({ACC})px[a] * ({ACC})py[b]));
            }
        }
        out_mi[blockIdx.x] = mi;
    }
}
"""

_MODULE = RawModuleCache(
    render(_KERNEL_SRC, real=np.float32, acc=np.float64)
)  # Intentional float64: quantile edges, interpolation and the MI sum are taken in double as on the host


@numba.njit(cache=True, nogil=True)
def parity_prep_njit(v: np.ndarray, y_codes: np.ndarray, n_classes: int) -> np.ndarray:
    """Host twin of ``parity_prep`` for one all-finite column: ``[q01, q99, raw_mi]`` with numpy's linear interpolation, the level / edge codes and the plug-in MI of the host ``_raw_mi``."""
    s = np.sort(v.astype(np.float64))
    n = s.shape[0]
    res = np.zeros(3)

    def quant(q):
        """The ``q`` quantile of the sorted column with numpy's linear interpolation."""
        pos = (n - 1) * q
        i0 = int(np.floor(pos))
        g = pos - i0
        i1 = i0 + 1 if i0 + 1 < n else n - 1
        a = s[i0]
        b = s[i1]
        d = b - a
        r = a + d * g
        if g >= 0.5:
            r = b - d * (1.0 - g)
        return r

    res[0] = quant(0.01)
    res[1] = quant(0.99)
    levels = 1
    for i in range(1, n):
        if s[i] != s[i - 1]:
            levels += 1
    codes = np.zeros(n, dtype=np.int64)
    if levels <= BINS:
        uniq = np.empty(levels)
        c = 0
        uniq[0] = s[0]
        for i in range(1, n):
            if s[i] != s[i - 1]:
                c += 1
                uniq[c] = s[i]
        for i in range(n):
            codes[i] = np.searchsorted(uniq, v[i])
        nx = levels
    else:
        edges = np.empty(BINS + 1)
        m = 0
        for j in range(BINS + 1):
            q = 1.0 if j == BINS else j * 0.1
            e = quant(q)
            if m == 0 or e != edges[m - 1]:
                edges[m] = e
                m += 1
        for i in range(n):
            if m <= 2:
                codes[i] = 0
            else:
                code = int(np.searchsorted(edges[:m], v[i], side="right")) - 1
                codes[i] = min(max(code, 0), m - 2)
        nx = max(m - 1, 1)
    joint = np.zeros((nx, n_classes), dtype=np.int64)
    for i in range(n):
        joint[codes[i], y_codes[i]] += 1
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    mi = 0.0
    for a in range(nx):
        if px[a] == 0:
            continue
        for b in range(n_classes):
            nab = joint[a, b]
            if nab == 0:
                continue
            mi += (nab / n) * np.log((nab * n) / (px[a] * py[b]))
    res[2] = mi
    return res


def parity_prep_block(columns: "list[np.ndarray]", y_codes: np.ndarray) -> "tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None":
    """``(lo, hi, raw_mi, finite)`` per float32 column (``lo`` / ``hi`` the 1 % / 99 % quantiles); the other entries of a non-finite column are unset. ``None`` when the device cannot take the block."""
    k = len(columns)
    if k == 0:
        return np.empty(0), np.empty(0), np.empty(0), np.empty(0, dtype=bool)
    ny = int(y_codes.max()) + 1
    n = int(columns[0].shape[0])
    if ny > NC or n < 2 or any(c.dtype != np.float32 or c.shape[0] != n for c in columns):
        return None
    try:
        import cupy as cp

        from ._orthogonal_univariate_fe._heldout_gate_gpu import _sorted_keys

        ycls = cp.asarray(np.ascontiguousarray(y_codes, dtype=np.uint8))
        lo = np.zeros(k)
        hi = np.zeros(k)
        mi = np.zeros(k)
        fin = np.zeros(k, dtype=bool)
        # column block: packed keys, sort scratch and rewritten keys (about ten 8-byte arrays of the block) stay under _BLOCK_BYTES
        per_block = max(1, _BLOCK_BYTES // max(1, n * 8 * 10))
        kern = _MODULE.get(cp).get_function("parity_prep")
        for s in range(0, k, per_block):
            part = columns[s : s + per_block]
            keys = _sorted_keys(cp, cp.asarray(np.stack(part)))
            o_lo = cp.zeros(len(part), dtype=cp.float64)
            o_hi = cp.zeros(len(part), dtype=cp.float64)
            o_mi = cp.zeros(len(part), dtype=cp.float64)
            o_ok = cp.zeros(len(part), dtype=cp.int32)
            kern((len(part),), (_THREADS,), (keys, ycls, o_lo, o_hi, o_mi, o_ok, np.int32(n), np.int32(ny)))
            lo[s : s + len(part)], hi[s : s + len(part)], mi[s : s + len(part)] = cp.asnumpy(o_lo), cp.asnumpy(o_hi), cp.asnumpy(o_mi)
            fin[s : s + len(part)] = cp.asnumpy(o_ok) != 0
        return lo, hi, mi, fin
    except Exception as exc:
        logger.warning("parity prep: device pass failed (%s: %s); the columns prepare on the host", type(exc).__name__, exc)
        return None


_SWEEP_COLS = 64
_SWEEP_ROWS = [5_000, 30_000, 100_000]
_SALT = 1
DEVICE_FALLBACK_ROWS = 10**12


def work_equivalent_rows(n: int, cols: int) -> int:
    """The row count of the ``_SWEEP_COLS``-wide sweep that holds as many cells as ``n x cols``."""
    return max(1, (int(n) * int(cols)) // _SWEEP_COLS)


def _sweep_inputs(dims: dict) -> tuple:
    """Float32 ``(_SWEEP_COLS, n)`` columns, a quarter of them with few levels (fixed seed)."""
    n = int(dims["n_samples"])
    x = np.random.default_rng(0).standard_normal((_SWEEP_COLS, n)).astype(np.float32)
    x[::4] = np.round(x[::4])
    return (x,)


def _codes(n: int) -> np.ndarray:
    """The fixed class codes of the sweep."""
    return (np.random.default_rng(1).random(n) > 0.5).astype(np.int64)


def _sweep_host(x):
    """The per-column host preparation on the edge pool, as the scan runs it."""
    from ._edge_pool import map_on_edge_pool

    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    yc = _codes(x.shape[1])
    return np.array(map_on_edge_pool(lambda row: parity_prep_njit(row, yc, 2), list(x)), dtype=np.float64)


def _sweep_device(x):
    """The device block preparation."""
    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    got = parity_prep_block(list(x), _codes(x.shape[1]))
    if got is None:
        return np.zeros((x.shape[0], 3))
    return np.stack([got[0], got[1], got[2]], axis=1)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    from ._ktc_fallback import host_device_sweep, rows_fallback

    _SPEC: Any = kernel_tuner(
        kernel_name="parity_prep_backend",
        variant_fns=(),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-9, atol=1e-12),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="parity_prep_backend",
    )
except Exception as _exc:
    logger.warning("kernel_tuner spec build for parity_prep_backend failed: %s", _exc)
    _SPEC = None


def use_device_parity_prep(n: int, cols: int) -> bool:
    """Whether ``cols`` preparations of ``n``-row columns run on the device: ``MLFRAME_PARITY_PREP_DEVICE`` forces, else the swept per-host verdict, else the host."""
    forced = os.environ.get("MLFRAME_PARITY_PREP_DEVICE", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    n_eq = min(work_equivalent_rows(n, cols), max(_SWEEP_ROWS))
    if _SPEC is None:
        return n_eq >= DEVICE_FALLBACK_ROWS
    try:
        return str(_SPEC.choose(n_samples=n_eq)) == "device"
    except Exception as exc:
        logger.debug("parity_prep_backend: KTC choose() failed (%s); the host answers", exc)
        return n_eq >= DEVICE_FALLBACK_ROWS
