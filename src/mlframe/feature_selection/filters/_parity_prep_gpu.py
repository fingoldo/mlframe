"""Per-column preparation of the parity scan for a block of float32 columns on the device: the 1 % / 99 % quantiles (the period grid), the finiteness and the raw-column mutual information.

``hybrid_parity_fe_with_recipes`` took, per column on the host: a finite test and two copies down the strided column, ``np.nanquantile`` for the grid, and ``_raw_mi`` (a ``np.unique``, 11 quantile edges, a
searchsorted and the contingency pass): 500 columns, 3 s of the stage at 100000 rows. One radix sort of the block's packed (value, row) keys gives every column in sorted order and the fused kernel ``parity_prep``
reads it once: the quantiles with numpy's linear interpolation (``(n - 1) q``, the ``lerp`` of numpy), the distinct-value count (exact level codes when at most ``_BINS`` of them, else the codes of the unique
quantile edges, ``searchsorted(edges, v, 'right') - 1`` clipped) and the plug-in MI against the class codes in shared memory, with the host's formula and term order. float32 columns and at most ``NC`` classes only; a column
with a non-finite value is flagged for the host. ``parity_prep_njit`` is the host twin of the kernel.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Any

import numba
import numpy as np

from ._ktc_fallback import scaled_rows

from ._kernel_types import render
from ._raw_module_cache import RawModuleCache
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

__all__ = ["parity_prep_block", "parity_prep_njit", "use_device_parity_prep"]

BINS = 10
NC = 8
_THREADS = 256
_BLOCKS_PER_COLUMN = 8
_BLOCK_BYTES = 192 << 20

_KERNEL_SRC = r"""
#define BINS 10
#define NC 8
#define TILE 256
__device__ __forceinline__ {REAL} from_mono(unsigned int u) { return __uint_as_float((u >> 31) ? (u & 0x7fffffffu) : ~u); }
__device__ __forceinline__ {ACC} val_at(const unsigned long long* k, long long i) { return ({ACC})from_mono((unsigned int)(k[i] >> 32)); }
__device__ __forceinline__ unsigned int to_mono({REAL} v) { const unsigned int u = __float_as_uint(v); return (u >> 31) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ unsigned int hi_at(const unsigned long long* k, long long i) { return (unsigned int)(k[i] >> 32); }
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
__device__ __forceinline__ int span_begin(const int blk, const int nblk, const int n) { return (int)(((long long)n * blk) / nblk); }

// pass 1, grid (blocks per column, columns): the number of value starts in each span (coalesced reads), and in block 0 the finiteness and the 1 % / 99 % quantiles
extern "C" __global__ void parity_levels(const unsigned long long* __restrict__ keys, int* __restrict__ starts, {ACC}* __restrict__ out_lo, {ACC}* __restrict__ out_hi,
                                         int* __restrict__ out_ok, const int n) {
    __shared__ int warp_sum[8];
    const unsigned long long* k = keys + (long long)blockIdx.y * n;
    const int s0 = span_begin(blockIdx.x, gridDim.x, n), s1 = span_begin(blockIdx.x + 1, gridDim.x, n);
    int c = 0;
    for (int i = s0 + (int)threadIdx.x; i < s1; i += blockDim.x) c += (i == 0 || hi_at(k, i) != hi_at(k, i - 1)) ? 1 : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xffffffffu, c, off);
    if ((threadIdx.x & 31) == 0) warp_sum[threadIdx.x >> 5] = c;
    __syncthreads();
    if (threadIdx.x == 0) {
        int tot = 0;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w) tot += warp_sum[w];
        starts[blockIdx.y * gridDim.x + blockIdx.x] = tot;
        if (blockIdx.x == 0) {
            const {ACC} vmin = val_at(k, 0), vmax = val_at(k, n - 1);
            const int ok = (isfinite(vmin) && isfinite(vmax)) ? 1 : 0;
            out_ok[blockIdx.y] = ok;
            if (ok) { out_lo[blockIdx.y] = quantile_at(k, n, 0.01); out_hi[blockIdx.y] = quantile_at(k, n, 0.99); }
        }
    }
}

// pass 2, grid (blocks per column, columns): the code of every row of the span (level rank, or the unique quantile edges below it), counted against the row's class into the column's table
extern "C" __global__ void parity_codes(const unsigned long long* __restrict__ keys, const int* __restrict__ starts, const int* __restrict__ out_ok,
                                        int* __restrict__ joint, int* __restrict__ out_m, const int n) {
    __shared__ int jt[BINS * NC];
    __shared__ unsigned int edge_key[BINS + 1];  // the order key of the smallest value of the data type not below each unique edge: a value is >= edge exactly when its key is >= this one
    __shared__ int warp_tot[8], levels_sh, m_sh, off_sh, run_sh;
    const int col = blockIdx.y;
    if (!out_ok[col]) return;
    const unsigned long long* k = keys + (long long)col * n;
    const int s0 = span_begin(blockIdx.x, gridDim.x, n), s1 = span_begin(blockIdx.x + 1, gridDim.x, n);
    for (int t = threadIdx.x; t < BINS * NC; t += blockDim.x) jt[t] = 0;
    if (threadIdx.x == 0) {
        int lv = 0, off = 0;
        for (int b = 0; b < (int)gridDim.x; ++b) { const int v = starts[col * gridDim.x + b]; if (b < (int)blockIdx.x) off += v; lv += v; }
        levels_sh = lv; off_sh = off; run_sh = 0;
        int m = 0;
        if (lv > BINS) {
            {ACC} prev = 0.0;
            for (int j = 0; j <= BINS; ++j) {
                const {ACC} q = (j == BINS) ? 1.0 : ({ACC})j * 0.1;
                const {ACC} e = quantile_at(k, n, q);
                if (m == 0 || e != prev) {
                    {REAL} f = ({REAL})e;
                    if (({ACC})f < e) f = nextafter(f, __uint_as_float(0x7f800000u));
                    edge_key[m++] = to_mono(f);
                    prev = e;
                }
            }
        }
        m_sh = m;
        if (blockIdx.x == 0) out_m[col] = m;
    }
    __syncthreads();
    const int levels = levels_sh, m = m_sh;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int base = s0; base < s1; base += TILE) {
        const int i = base + (int)threadIdx.x;
        const bool live = i < s1;
        int code = 0, cls = 0;
        if (live) cls = (int)(k[i] & 7ULL);  // the class rides in the key
        if (levels <= BINS) {
            int flag = (live && (i == 0 || hi_at(k, i) != hi_at(k, i - 1))) ? 1 : 0;
            int incl = flag;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
            if (lane == 31) warp_tot[warp] = incl;
            __syncthreads();
            int wpre = 0, total = 0;
            for (int w = 0; w < (int)(blockDim.x >> 5); ++w) { if (w < warp) wpre += warp_tot[w]; total += warp_tot[w]; }
            code = off_sh + run_sh + wpre + incl - 1;
            __syncthreads();
            if (threadIdx.x == 0) run_sh += total;
        } else if (m <= 2) {
            code = 0;
        } else if (live) {
            const unsigned int key = hi_at(k, i);
            int cnt = 0;
            #pragma unroll
            for (int j = 0; j <= BINS; ++j) cnt += (j < m && edge_key[j] <= key) ? 1 : 0;
            code = cnt - 1;
            if (code < 0) code = 0;
            if (code > m - 2) code = m - 2;
        }
        if (live) atomicAdd(&jt[code * NC + cls], 1);
        __syncthreads();
    }
    for (int t = threadIdx.x; t < BINS * NC; t += blockDim.x) if (jt[t]) atomicAdd(&joint[col * BINS * NC + t], jt[t]);
}

// pass 3, one thread per column: the plug-in MI of the (code, class) table in the host's term order
extern "C" __global__ void parity_mi(const int* __restrict__ joint, const int* __restrict__ starts, const int* __restrict__ out_m, const int* __restrict__ out_ok, {ACC}* __restrict__ out_mi,
                                     const int ncols, const int nblk, const int n, const int ny) {
    // one warp per column: the lanes read the column's table and level starts coalesced, lane 0 then sums the terms in the host's order
    __shared__ int jt[BINS * NC];
    const int col = blockIdx.x;
    if (col >= ncols || !out_ok[col]) return;
    for (int t = threadIdx.x; t < BINS * NC; t += 32) jt[t] = joint[col * BINS * NC + t];
    int lv = 0;
    for (int b = threadIdx.x; b < nblk; b += 32) lv += starts[col * nblk + b];
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) lv += __shfl_xor_sync(0xffffffffu, lv, d);
    __syncwarp();
    if (threadIdx.x != 0) return;
    const int m = out_m[col];
    const int nx = lv <= BINS ? (lv > 0 ? lv : 1) : (m - 1 > 0 ? m - 1 : 1);
    int px[BINS], py[NC];
    for (int a = 0; a < BINS; ++a) px[a] = 0;
    for (int b = 0; b < NC; ++b) py[b] = 0;
    for (int a = 0; a < nx; ++a) for (int b = 0; b < ny; ++b) { px[a] += jt[a * NC + b]; py[b] += jt[a * NC + b]; }
    {ACC} mi = 0.0;
    for (int a = 0; a < nx; ++a) {
        if (px[a] == 0) continue;
        for (int b = 0; b < ny; ++b) {
            const int nab = jt[a * NC + b];
            if (nab == 0) continue;
            mi += (({ACC})nab / ({ACC})n) * log((({ACC})nab * ({ACC})n) / (({ACC})px[a] * ({ACC})py[b]));
        }
    }
    out_mi[col] = mi;
}
"""

_MODULE = RawModuleCache(
    # Intentional float64: accumulators and order statistics in double precision
    render(_KERNEL_SRC, real=np.float32, acc=np.float64)
)  # Intentional float64: quantile edges, interpolation and the MI sum are taken in double as on the host


@numba.njit(cache=True, nogil=True)
def _linear_quantile(s: np.ndarray, q: float) -> float:
    """The ``q`` quantile of the sorted column ``s`` with numpy's linear interpolation."""
    n = s.shape[0]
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
    return float(r)


@numba.njit(cache=True, nogil=True)
def _level_or_edge_codes(s: np.ndarray, v: np.ndarray) -> tuple:
    """``(codes, count)`` of the column ``v`` (``s`` its sorted copy): the level codes when it has at most ``BINS`` distinct values, else the codes of the unique quantile edges."""
    n = s.shape[0]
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
        return codes, levels
    edges = np.empty(BINS + 1)
    m = 0
    for j in range(BINS + 1):
        q = 1.0 if j == BINS else j * 0.1
        e = _linear_quantile(s, q)
        if m == 0 or e != edges[m - 1]:
            edges[m] = e
            m += 1
    for i in range(n):
        if m <= 2:
            codes[i] = 0
        else:
            code = int(np.searchsorted(edges[:m], v[i], side="right")) - 1
            codes[i] = min(max(code, 0), m - 2)
    return codes, max(m - 1, 1)


@numba.njit(cache=True, nogil=True)
def _plug_in_mi(codes: np.ndarray, y_codes: np.ndarray, nx: int, n_classes: int) -> float:
    """Plug-in MI of the codes against the class codes, in the host ``_raw_mi`` term order."""
    n = codes.shape[0]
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
    return mi


@numba.njit(cache=True, nogil=True)
def parity_prep_njit(v: np.ndarray, y_codes: np.ndarray, n_classes: int) -> np.ndarray:
    """Host twin of ``parity_prep`` for one all-finite column: ``[q01, q99, raw_mi]`` with numpy's linear interpolation, the level / edge codes and the plug-in MI of the host ``_raw_mi``."""
    # Intentional float64: accumulators and order statistics in double precision
    s = np.sort(v.astype(np.float64))
    res = np.zeros(3)
    res[0] = _linear_quantile(s, 0.01)
    res[1] = _linear_quantile(s, 0.99)
    codes, nx = _level_or_edge_codes(s, v)
    res[2] = _plug_in_mi(codes, y_codes, nx, n_classes)
    return res


@oom_resilient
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
        mod = _MODULE.get(cp)
        k_levels, k_codes, k_mi = mod.get_function("parity_levels"), mod.get_function("parity_codes"), mod.get_function("parity_mi")
        s = 0
        while s < k:
            part = columns[s : s + per_block]
            kp = len(part)
            try:
                keys = _sorted_keys(cp, cp.asarray(np.stack(part)), ycls)
                # Intentional float64: accumulators and order statistics in double precision
                o_lo = cp.zeros(kp, dtype=cp.float64)
                # Intentional float64: accumulators and order statistics in double precision
                o_hi = cp.zeros(kp, dtype=cp.float64)
                # Intentional float64: accumulators and order statistics in double precision
                o_mi = cp.zeros(kp, dtype=cp.float64)
                o_ok = cp.zeros(kp, dtype=cp.int32)
                o_m = cp.zeros(kp, dtype=cp.int32)
                starts = cp.zeros(kp * _BLOCKS_PER_COLUMN, dtype=cp.int32)
                joint = cp.zeros(kp * BINS * NC, dtype=cp.int32)
                grid = (_BLOCKS_PER_COLUMN, kp)
                k_levels(
                    grid, (_THREADS,), (keys, starts, o_lo, o_hi, o_ok, np.int32(n))
                )  # launch-ok: the kernel keeps per-warp partials in fixed shared arrays sized for this block, so the block is exactly this many threads
                k_codes(
                    grid, (_THREADS,), (keys, starts, o_ok, joint, o_m, np.int32(n))
                )  # launch-ok: the kernel keeps per-warp partials in fixed shared arrays sized for this block, so the block is exactly this many threads
                k_mi(
                    (kp,), (32,), (joint, starts, o_m, o_ok, o_mi, np.int32(kp), np.int32(_BLOCKS_PER_COLUMN), np.int32(n), np.int32(ny))
                )  # launch-ok: the kernel keeps per-warp partials in fixed shared arrays sized for this block, so the block is exactly this many threads
                lo[s : s + len(part)], hi[s : s + len(part)], mi[s : s + len(part)] = cp.asnumpy(o_lo), cp.asnumpy(o_hi), cp.asnumpy(o_mi)
                fin[s : s + len(part)] = cp.asnumpy(o_ok) != 0
            except cp.cuda.memory.OutOfMemoryError:
                if per_block == 1:
                    raise
                per_block = max(1, per_block // 2)  # a concurrent stage holds the pool: retry the same columns in a narrower block
                cp.get_default_memory_pool().free_all_blocks()
                continue
            s += kp
        return lo, hi, mi, fin
    except Exception as exc:
        reraise_oom(exc)
        logger.warning("parity prep: device pass failed (%s: %s); the columns prepare on the host", type(exc).__name__, exc)
        return None


_SWEEP_COLS = 64
_SWEEP_ROWS = [5_000, 30_000, 100_000]
_SALT = 2
DEVICE_FALLBACK_ROWS = 10**12


# The row count of the ``_SWEEP_COLS``-wide sweep that holds as many cells as ``n x cols``.
work_equivalent_rows = functools.partial(scaled_rows, width=_SWEEP_COLS)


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
    # Intentional float64: accumulators and order statistics in double precision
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
