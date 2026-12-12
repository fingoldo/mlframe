"""``(lo, span)`` of the Fourier axis of every scanned column, fitted together on the device.

``_fit_fourier_for_col`` (heavy-tail verdict, then the MAD-anchored or the min / max axis) ran once per column and power on the edge pool: about 1100 calls and 6 s of thread time inside the
3 s wall of the extra-basis scan at 100000 x 500, with the device idle. :func:`fit_axes_block` evaluates the same rule for a ``(k, n)`` block of finite columns in a few reductions
(``_detect_heavy_tail_numpy`` and ``_robust_lo_hi`` of ``hermite_fe/_hermite_robust``: median, 1.4826 MAD, the ``10 x`` outer band, its share and gap test, ``3 x`` scale bounds). A column whose MAD
collapses (the IQR fallback of ``_robust_scale``) is left to the host function. The values are the ones baked into the recipes and replayed verbatim, so fit and replay stay consistent.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numba
import numpy as np

from mlframe.feature_selection.filters._kernel_types import render
from mlframe.feature_selection.filters._raw_module_cache import RawModuleCache
from mlframe.utils.numeric_floors import ROBUST_SCALE_FLOOR

logger = logging.getLogger(__name__)

__all__ = ["fit_axes_block", "prefetch_axis_fits", "use_device_axis_fit", "median_pair_njit"]

_BLOCK_BYTES = 256 << 20

_KERNEL_SRC = r"""
__device__ __forceinline__ unsigned int to_mono(const {REAL} v) {
    unsigned int u = __float_as_uint(v);
    return (u >> 31) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ {REAL} from_mono(unsigned int u) {
    return __uint_as_float((u >> 31) ? (u & 0x7fffffffu) : ~u);
}
extern "C" __global__ void median_pair(const {REAL}* __restrict__ x, {REAL}* __restrict__ out, const int n, const int r1, const int r2) {
    // one block per column: the values of sorted ranks r1 and r2 (the middle pair) by a 4-pass radix select on the order-preserving bits
    __shared__ int hist[256];
    __shared__ unsigned int prefix_sh;
    __shared__ int rank_sh;
    const {REAL}* row = x + (long long)blockIdx.x * n;
    for (int which = 0; which < 2; ++which) {
        unsigned int prefix = 0u, mask = 0u;
        int rank = which == 0 ? r1 : r2;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
            __syncthreads();
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const unsigned int u = to_mono(row[i]);
                if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                int cum = 0, b = 0;
                for (; b < 255; ++b) { if (cum + hist[b] > rank) break; cum += hist[b]; }
                rank_sh = rank - cum;
                prefix_sh = prefix | ((unsigned int)b << shift);
            }
            __syncthreads();
            rank = rank_sh;
            prefix = prefix_sh;
            mask |= 0xffu << shift;
            __syncthreads();
        }
        if (threadIdx.x == 0) out[blockIdx.x * 2 + which] = from_mono(prefix);
        __syncthreads();
    }
}
"""

_MODULE = RawModuleCache(render(_KERNEL_SRC, real=np.float32))
_THREADS = 256


@numba.njit(cache=True, nogil=True)
def median_pair_njit(row: np.ndarray) -> np.ndarray:
    """Host twin of ``median_pair`` for one column: the values of the two middle sorted ranks."""
    s = np.sort(row)
    n = s.shape[0]
    return np.array([s[(n - 1) // 2], s[n // 2]])


def _medians(cp: Any, xs: Any) -> Any:
    """Row medians of the ``(k, n)`` block: the radix-select kernel for float32 (the mean of the two middle values, as ``cupy.median`` takes), ``cupy.median`` for any other dtype."""
    if xs.dtype != cp.float32 or not xs.flags.c_contiguous:
        return cp.median(xs, axis=1)
    k, n = int(xs.shape[0]), int(xs.shape[1])
    out = cp.empty((k, 2), dtype=cp.float32)
    _MODULE.get(cp).get_function("median_pair")((k,), (_THREADS,), (xs, out, np.int32(n), np.int32((n - 1) // 2), np.int32(n // 2)))  # launch-ok: the kernel keeps per-warp partials in fixed shared arrays sized for this block, so the block is exactly this many threads
    return ((out[:, 0] + out[:, 1]) * cp.float32(0.5)).astype(cp.float32)


def fit_axes_block(cp: Any, xs: Any) -> "tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]":
    """``(lo, span, host_mask, value_range)`` of the rows of the finite ``(k, n)`` device block ``xs``; ``host_mask`` marks the rows (MAD collapsed, or under 8 values) the host function must fit; ``value_range`` is ``max - min`` of each row in double."""
    from mlframe.feature_selection.filters.hermite_fe.shared import (
        ROBUST_AXIS_GAP as _ROBUST_AXIS_GAP,
        ROBUST_AXIS_K as _ROBUST_AXIS_K,
        ROBUST_AXIS_MAX_FRAC as _ROBUST_AXIS_MAX_FRAC,
        ROBUST_AXIS_OUTER_K as _ROBUST_AXIS_OUTER_K,
        robust_axis_enabled as _robust_axis_enabled,
    )

    k, n = int(xs.shape[0]), int(xs.shape[1])
    mn = xs.min(axis=1).astype(cp.float64)  # Intentional float64: (lo, span) are baked into recipes and replayed in double
    mx = xs.max(axis=1).astype(cp.float64)
    lo = mn
    value_range = mx - mn
    span = cp.maximum(value_range, 1e-12)
    host = cp.zeros(k, dtype=bool)
    if _robust_axis_enabled() and n >= 8:
        med = _medians(cp, xs)
        dev = cp.abs(xs - med[:, None])
        # Intentional float64: robust scale and bulk edges in double, as the host fit
        scale = 1.4826 * _medians(cp, dev).astype(cp.float64)
        degenerate = scale <= ROBUST_SCALE_FLOOR
        thr = (_ROBUST_AXIS_OUTER_K * scale).astype(xs.dtype)
        outer = dev > thr[:, None]
        n_outer = outer.sum(axis=1)
        big = cp.asarray(np.inf, dtype=xs.dtype)
        # Intentional float64: robust scale and bulk edges in double, as the host fit
        bulk_edge = cp.where(outer, -big, dev).max(axis=1).astype(cp.float64)
        # Intentional float64: robust scale and bulk edges in double, as the host fit
        outer_min = cp.where(outer, dev, big).min(axis=1).astype(cp.float64)
        heavy = (n_outer > 0) & (n_outer <= _ROBUST_AXIS_MAX_FRAC * n) & ((outer_min / cp.maximum(bulk_edge, 1e-12)) >= _ROBUST_AXIS_GAP) & ~degenerate
        # Intentional float64: robust scale and bulk edges in double, as the host fit
        med64 = med.astype(cp.float64)
        rlo = med64 - _ROBUST_AXIS_K * scale
        rhi = med64 + _ROBUST_AXIS_K * scale
        lo = cp.where(heavy, rlo, lo)
        span = cp.where(heavy, cp.maximum(rhi - rlo, 1e-12), span)
        host = degenerate
    return cp.asnumpy(lo), cp.asnumpy(span), cp.asnumpy(host), cp.asnumpy(value_range)


def prefetch_axis_fits(
    columns: "dict[str, np.ndarray]", powers: "tuple[int, ...]", fit_host: Any, ranges: "dict | None" = None
) -> "dict[tuple[str, int], tuple[float, float]]":
    """``{(column, power): (lo, span)}`` for the all-finite ``columns`` (``{name: values}``, one dtype) and the integer ``powers``; ``{}`` when the device is not usable.

    A row the device leaves to the host (collapsed MAD) is fitted by ``fit_host`` on the powered values. A column with a non-finite value (or whose power overflows) gets no entry; when ``ranges`` is a dict it
    receives ``{(column, power): max - min}`` of every fitted column, so a caller can skip its own finite and spread passes over the strided host column."""
    if not columns:
        return {}
    try:
        import cupy as cp

        names = list(columns)
        first = columns[names[0]]
        # column block: operand, powered copy and deviations of a block stay under _BLOCK_BYTES
        per_block = max(1, _BLOCK_BYTES // max(1, int(first.shape[0]) * int(first.dtype.itemsize) * 3))
        out: "dict[tuple[str, int], tuple[float, float]]" = {}
        for p in powers:
            for s in range(0, len(names), per_block):
                part = names[s : s + per_block]
                dev = cp.asarray(np.stack([columns[c] for c in part]))
                if int(p) != 1:
                    dev = cp.power(dev, int(p))
                if not bool(cp.isfinite(dev).all()):  # an overflowing power: the host path decides these columns
                    ok = cp.asnumpy(cp.isfinite(dev).all(axis=1))
                else:
                    ok = np.ones(len(part), dtype=bool)
                lo, span, host, rng_v = fit_axes_block(cp, dev)
                for j, c in enumerate(part):
                    if not ok[j]:
                        continue
                    if ranges is not None:
                        ranges[(c, int(p))] = float(rng_v[j])
                    if host[j]:
                        xp = columns[c] if int(p) == 1 else np.power(columns[c], int(p))
                        out[(c, int(p))] = tuple(float(v) for v in fit_host(xp))  # type: ignore[assignment]
                    else:
                        out[(c, int(p))] = (float(lo[j]), float(span[j]))
        return out
    except Exception as exc:  # the per-column fit answers
        logger.warning("fourier axis prefetch: device fit failed (%s: %s); the columns fit one by one", type(exc).__name__, exc)
        return {}


_SWEEP_FITS = 64
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [5_000, 30_000, 100_000, 300_000]
_SALT = 2
DEVICE_FALLBACK_ROWS = 10**12


def work_equivalent_rows(n: int, fits: int) -> int:
    """The row count of the ``_SWEEP_FITS``-wide sweep that holds as many cells as ``n x fits``."""
    return max(1, (int(n) * int(fits)) // _SWEEP_FITS)


def _sweep_inputs(dims: dict) -> tuple:
    """Float32 ``(_SWEEP_FITS, n)`` columns, a fifth of them with injected spikes (fixed seed)."""
    n = int(dims["n_samples"])
    rng = np.random.default_rng(0)
    x = rng.standard_normal((_SWEEP_FITS, n)).astype(np.float32)
    x[::5, : max(1, n // 200)] *= 1e4
    return (x,)


def _sweep_host(x):
    """The per-column host fit."""
    from ._orth_extra_basis_fe import _fit_fourier_for_col

    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    # Intentional float64: robust scale and bulk edges in double, as the host fit
    return np.array([_fit_fourier_for_col(row) for row in x], dtype=np.float64)


def _sweep_device(x):
    """The device block fit."""
    from ._orth_extra_basis_fe import _fit_fourier_for_col

    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    got = prefetch_axis_fits({str(i): row for i, row in enumerate(x)}, (1,), _fit_fourier_for_col)
    # Intentional float64: robust scale and bulk edges in double, as the host fit
    return np.array([got[(str(i), 1)] for i in range(x.shape[0])], dtype=np.float64)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    from .._ktc_fallback import host_device_sweep, rows_fallback

    _SPEC: Any = kernel_tuner(
        kernel_name="fourier_axis_fit_backend",
        variant_fns=(),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-4, atol=1e-5),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="fourier_axis_fit_backend",
    )
except Exception as _exc:
    logger.warning("kernel_tuner spec build for fourier_axis_fit_backend failed: %s", _exc)
    _SPEC = None


def use_device_axis_fit(n: int, fits: int) -> bool:
    """Whether ``fits`` axis fits of ``n``-row columns run on the device: ``MLFRAME_FOURIER_AXIS_FIT_DEVICE`` forces, else the swept per-host verdict, else the host."""
    forced = os.environ.get("MLFRAME_FOURIER_AXIS_FIT_DEVICE", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    n_eq = min(work_equivalent_rows(n, fits), max(_SWEEP_ROWS))
    if _SPEC is None:
        return n_eq >= DEVICE_FALLBACK_ROWS
    try:
        return str(_SPEC.choose(n_samples=n_eq)) == "device"
    except Exception as exc:
        logger.debug("fourier_axis_fit_backend: KTC choose() failed (%s); the host answers", exc)
        return n_eq >= DEVICE_FALLBACK_ROWS
