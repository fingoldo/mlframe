"""Held-out cubic R^2 gate of the extra-basis scan, for a block of columns on the device.

``_heldout_smooth_r2_fast`` ranked every column (compiled radix order), then solved a 4 x 4 normal system on the training rows and scored the validation rows: 500 calls and 3.3 s of thread
time at 100000 x 500 with the device idle. :func:`heldout_r2_block` does the same for a ``(k, n)`` block: average ranks from a sort and two ``searchsorted`` passes, the power sums
``sum z^0..z^6`` and ``sum y z^0..z^3`` of the training rows in double, a batched solve and the validation squared error. A column the device cannot settle (a constant or non-finite one,
a singular system) is returned in ``host_mask`` for the host function.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable

import numba
import numpy as np

from mlframe.feature_selection.filters._device_sort_safe import sort_room
from mlframe.feature_selection.filters._kernel_types import render
from mlframe.feature_selection.filters._raw_module_cache import RawModuleCache
from .._ktc_fallback import equivalent_rows_for

logger = logging.getLogger(__name__)

__all__ = ["heldout_r2_block", "prefetch_heldout_r2", "use_device_heldout_gate", "heldout_moments_njit"]

_BLOCK_BYTES = 192 << 20
_THREADS = 128
_NSUM = 22
_TIE_WALK = 64
_BLOCKS_PER_COLUMN = 8

_KERNEL_SRC = r"""
extern "C" __global__ void heldout_sums(const unsigned long long* __restrict__ keys, const unsigned char* __restrict__ is_val, const {ACC}* __restrict__ yfull,
                                        {ACC}* __restrict__ out, int* __restrict__ flag, const int n, const int walk_cap) {
    // grid (blocks per column, columns), the blocks of a column add into its out row; keys: ascending (monotone value bits << 32 | row) of the column; out: per column 7 train power sums, 4 train y-moments, 7 val power sums, 4 val y-moments
    __shared__ {ACC} sh[8][22];
    const unsigned long long* k = keys + (long long)blockIdx.y * n;
    {ACC} at[11], av[11];
    #pragma unroll
    for (int t = 0; t < 11; ++t) { at[t] = 0.0; av[t] = 0.0; }
    int bad = 0;
    const {ACC} scale = 2.0 / ({ACC})(n > 1 ? n - 1 : 1);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const unsigned int hi = (unsigned int)(k[i] >> 32);
        int lo = i, up = i, w = 0;
        while (lo > 0 && (unsigned int)(k[lo - 1] >> 32) == hi) { --lo; if (++w > walk_cap) { bad = 1; break; } }
        w = 0;
        while (up < n - 1 && (unsigned int)(k[up + 1] >> 32) == hi) { ++up; if (++w > walk_cap) { bad = 1; break; } }
        const int row = (int)((k[i] & 0xffffffffULL) >> 3);
        const {ACC} z = 0.5 * ({ACC})(lo + up) * scale - 1.0;
        const {ACC} y = yfull[row];
        {ACC} pw[7];
        pw[0] = 1.0;
        #pragma unroll
        for (int m = 1; m < 7; ++m) pw[m] = pw[m - 1] * z;
        if (is_val[row]) {
            #pragma unroll
            for (int m = 0; m < 7; ++m) av[m] += pw[m];
            #pragma unroll
            for (int m = 0; m < 4; ++m) av[7 + m] += y * pw[m];
        } else {
            #pragma unroll
            for (int m = 0; m < 7; ++m) at[m] += pw[m];
            #pragma unroll
            for (int m = 0; m < 4; ++m) at[7 + m] += y * pw[m];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int t = 0; t < 11; ++t) {
            at[t] += __shfl_down_sync(0xffffffffu, at[t], off);
            av[t] += __shfl_down_sync(0xffffffffu, av[t], off);
        }
    }
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        #pragma unroll
        for (int t = 0; t < 11; ++t) { sh[warp][t] = at[t]; sh[warp][11 + t] = av[t]; }
    }
    __syncthreads();
    if (threadIdx.x < 22) {
        {ACC} tot = 0.0;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w) tot += sh[w][threadIdx.x];
        atomicAdd(&out[blockIdx.y * 22 + threadIdx.x], tot);
    }
    if (bad) atomicOr(&flag[blockIdx.y], 1);
}
"""

_MODULE = RawModuleCache(render(_KERNEL_SRC, acc=np.float64))  # Intentional float64: the moments feed a 4 x 4 normal system compared with the host kernel


@numba.njit(cache=True, nogil=True)
def heldout_moments_njit(sorted_vals: np.ndarray, order: np.ndarray, is_val: np.ndarray, yfull: np.ndarray) -> np.ndarray:
    """Host twin of ``heldout_sums`` for one column: the 22 moments (train ``sum z^0..6``, ``sum y z^0..3``, then the validation ones) from the sorted values, their row order and the row flags."""
    n = sorted_vals.shape[0]
    out = np.zeros(22)
    scale = 2.0 / max(n - 1, 1)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        z = 0.5 * (i + j) * scale - 1.0
        for t in range(i, j + 1):
            row = order[t]
            y = yfull[row]
            base = 11 if is_val[row] else 0
            p = 1.0
            for m in range(7):
                out[base + m] += p
                if m < 4:
                    out[base + 7 + m] += y * p
                p *= z
        i = j + 1
    return out


def _kernel(cp: Any) -> Any:
    """The compiled sums kernel (per process)."""
    return _MODULE.get(cp).get_function("heldout_sums")


def _sorted_keys(cp: Any, xs: Any, tag: Any = None) -> Any:
    """``(k, n)`` uint64 keys, ascending per row: the order-preserving float32 bits of the value (``-0.0`` folded into ``0.0``) over the row index.

    The block is sorted in ONE radix sort of the flattened keys ``column << (32 + rb + 3) | value << (rb + 3) | row << 3 | tag`` (cb / rb the bits of the column and row counts: 32 + cb + rb + 3 <= 64), so a block
    costs a handful of launches instead of the 8 a column of per-row sorts did; equal values keep row order (a stable order). The sorted keys are rewritten as ``value << 32 | row << 3 | tag`` (the row
    index shifted left by three, ``tag`` the optional 3-bit label of each row, 0 when none), so a reader that needs a per-row label finds it in the key instead of gathering it by row.
    """
    k, n = int(xs.shape[0]), int(xs.shape[1])
    u = (xs.astype(cp.float32) + cp.float32(0.0)).view(cp.uint32)
    mono = cp.where((u >> 31) == 1, ~u, u | cp.uint32(0x80000000)).astype(cp.uint64)
    rb = max(1, (n - 1).bit_length()) + 3
    cb = max(1, (k - 1).bit_length())
    rows = cp.arange(n, dtype=cp.uint64) << cp.uint64(3)
    if tag is not None:
        rows = rows | cp.asarray(tag).astype(cp.uint64)
    if 32 + cb + rb > 64:  # too wide to pack the column: sort the rows one by one
        keys = (mono << cp.uint64(32)) | rows[None, :]
        for j in range(k):
            with sort_room(keys[j]):  # a short pool raises out of memory here instead of aborting inside thrust
                keys[j].sort()
        return keys
    flat = (cp.arange(k, dtype=cp.uint64)[:, None] << cp.uint64(32 + rb)) | (mono << cp.uint64(rb)) | rows[None, :]
    flat = flat.ravel()
    with sort_room(flat):  # a short pool raises out of memory here instead of aborting inside thrust
        flat = cp.sort(flat)
    out = (((flat >> cp.uint64(rb)) & cp.uint64(0xFFFFFFFF)) << cp.uint64(32)) | (flat & cp.uint64((1 << rb) - 1))
    return out.reshape(k, n)


def heldout_r2_block(cp: Any, xs: Any, prep: tuple) -> "tuple[np.ndarray, np.ndarray]":
    """``(r2, host_mask)`` of the rows of the ``(k, n)`` device block ``xs`` against ``prep`` of ``_heldout_smooth_r2_prep``; ``host_mask`` marks rows the host function must score.

    Per row: one sort of the packed (value, row) keys, then one fused kernel reads the sorted keys once and accumulates the average-rank power sums of the training and validation rows;
    the held-out squared error follows from them and the solved 4 x 4 normal system (``sse = sum y^2 - 2 c.W + c.V.c``)."""
    va, _tr, y_tr, yv, sst = prep
    k, n = int(xs.shape[0]), int(xs.shape[1])
    # Intentional float64: power sums up to z^6 accumulate in double (float32 loses the high moments)
    rng = (xs.max(axis=1) - xs.min(axis=1)).astype(cp.float64)
    host = ~cp.isfinite(rng) | (rng <= 1e6 * 1e-12)
    keys = _sorted_keys(cp, xs)
    is_val = cp.asarray(np.ascontiguousarray(va), dtype=cp.uint8)
    # Intentional float64: power sums up to z^6 accumulate in double (float32 loses the high moments)
    yfull = cp.empty(n, dtype=cp.float64)
    # Intentional float64: power sums up to z^6 accumulate in double (float32 loses the high moments)
    yfull[cp.asarray(np.ascontiguousarray(~va))] = cp.asarray(np.ascontiguousarray(y_tr, dtype=np.float64))
    # Intentional float64: power sums up to z^6 accumulate in double (float32 loses the high moments)
    yfull[cp.asarray(np.ascontiguousarray(va))] = cp.asarray(np.ascontiguousarray(yv, dtype=np.float64))
    # Intentional float64: power sums up to z^6 accumulate in double (float32 loses the high moments)
    out = cp.zeros((k, _NSUM), dtype=cp.float64)
    flag = cp.zeros(k, dtype=cp.int32)
    _kernel(cp)(
        (_BLOCKS_PER_COLUMN, k), (_THREADS,), (keys, is_val, yfull, out, flag, np.int32(n), np.int32(_TIE_WALK))
    )  # launch-ok: the kernel keeps per-warp partials in fixed shared arrays sized for this block, so the block is exactly this many threads
    idx = np.array([[6 - r - c for c in range(4)] for r in range(4)])
    a = out[:, idx]
    b = out[:, 7:11][:, ::-1]
    coef = cp.linalg.solve(a, b[:, :, None])[:, :, 0]
    vs = out[:, 11:18]
    vw = out[:, 18:22]
    # Intentional float64: power sums up to z^6 accumulate in double (float32 loses the high moments)
    y2 = float(np.sum(np.asarray(yv, dtype=np.float64) ** 2))
    c = coef[:, ::-1]
    sse = y2 - 2.0 * (c * vw).sum(axis=1) + (c[:, :, None] * c[:, None, :] * vs[:, (np.arange(4)[:, None] + np.arange(4)[None, :])]).sum(axis=(1, 2))
    r2 = 1.0 - sse / float(sst)
    host = host | ~cp.isfinite(r2) | (flag != 0)
    return cp.asnumpy(r2), cp.asnumpy(host)


def prefetch_heldout_r2(columns: "dict[str, np.ndarray]", prep: tuple, fit_host: Callable[[np.ndarray, tuple], float]) -> "dict[str, float]":
    """``{column: held-out R^2}`` of the all-finite ``columns`` (one dtype, row count that of ``prep``); a column the device leaves is scored by ``fit_host(x, prep)``; ``{}`` when the device fails."""
    if not columns:
        return {}
    try:
        import cupy as cp

        names = list(columns)
        n = int(columns[names[0]].shape[0])
        if n != prep[0].size or any(columns[c].dtype != np.float32 for c in names):  # the keys are float32 bits: double columns would tie differently
            return {}
        # column block: the keys, flags and moments of a block stay under _BLOCK_BYTES
        per_block = max(1, _BLOCK_BYTES // max(1, n * 8 * 12))
        out: "dict[str, float]" = {}
        for s in range(0, len(names), per_block):
            part = names[s : s + per_block]
            dev = cp.asarray(np.stack([columns[c] for c in part]))
            try:
                r2, host = heldout_r2_block(cp, dev, prep)
            except cp.linalg.LinAlgError:
                r2, host = np.zeros(len(part)), np.ones(len(part), dtype=bool)
            for j, c in enumerate(part):
                out[c] = float(fit_host(columns[c], prep)) if host[j] else float(r2[j])
        return out
    except Exception as exc:
        logger.warning("held-out gate prefetch: device scoring failed (%s: %s); the columns score one by one", type(exc).__name__, exc)
        return {}


_SWEEP_COLS = 64
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [5_000, 30_000, 100_000, 300_000]
_SALT = 4
DEVICE_FALLBACK_ROWS = 10**12


work_equivalent_rows = equivalent_rows_for(_SWEEP_COLS)  # the sweep row count holding as many cells as an n x cols call


def _sweep_inputs(dims: dict) -> tuple:
    """Float32 ``(_SWEEP_COLS, n)`` columns, half of them with a smooth link to a fixed target (fixed seed)."""
    n = int(dims["n_samples"])
    rng = np.random.default_rng(0)
    x = rng.standard_normal((_SWEEP_COLS, n)).astype(np.float32)
    return (x,)


def _prep(n: int) -> tuple:
    """The held-out prep of a fixed float32 target of ``n`` rows."""
    from ._orth_extra_basis_fe import _heldout_smooth_r2_prep

    y = np.random.default_rng(1).standard_normal(n).astype(np.float32)
    return _heldout_smooth_r2_prep(y)  # type: ignore[return-value]


def _sweep_host(x):
    """The per-column host gate on the edge pool, as the scan runs it."""
    from ._orth_extra_basis_fe import _heldout_smooth_r2_fast

    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    from .._edge_pool import map_on_edge_pool

    prep = _prep(x.shape[1])
    # Intentional float64: power sums up to z^6 accumulate in double (float32 loses the high moments)
    return np.array(map_on_edge_pool(lambda row: _heldout_smooth_r2_fast(row, prep), list(x)), dtype=np.float64)  # the pool the fit scores on


def _sweep_device(x):
    """The device block gate."""
    from ._orth_extra_basis_fe import _heldout_smooth_r2_fast

    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    got = prefetch_heldout_r2({str(i): row for i, row in enumerate(x)}, _prep(x.shape[1]), _heldout_smooth_r2_fast)
    # Intentional float64: power sums up to z^6 accumulate in double (float32 loses the high moments)
    return np.array([got[str(i)] for i in range(x.shape[0])], dtype=np.float64)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    from .._ktc_fallback import host_device_sweep, rows_fallback

    _SPEC: Any = kernel_tuner(
        kernel_name="heldout_gate_backend",
        variant_fns=(),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-4, atol=1e-5),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="heldout_gate_backend",
    )
except Exception as _exc:
    logger.warning("kernel_tuner spec build for heldout_gate_backend failed: %s", _exc)
    _SPEC = None


def use_device_heldout_gate(n: int, cols: int) -> bool:
    """Whether ``cols`` gates of ``n``-row columns run on the device: ``MLFRAME_HELDOUT_GATE_DEVICE`` forces, else the swept per-host verdict (device against the pooled host), else the host."""
    forced = os.environ.get("MLFRAME_HELDOUT_GATE_DEVICE", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    n_eq = min(work_equivalent_rows(n, cols), max(_SWEEP_ROWS))
    if _SPEC is None:
        return n_eq >= DEVICE_FALLBACK_ROWS
    try:
        return str(_SPEC.choose(n_samples=n_eq)) == "device"
    except Exception as exc:
        logger.debug("heldout_gate_backend: KTC choose() failed (%s); the host answers", exc)
        return n_eq >= DEVICE_FALLBACK_ROWS
