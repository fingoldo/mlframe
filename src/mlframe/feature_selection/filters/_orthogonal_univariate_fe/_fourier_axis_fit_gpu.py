"""``(lo, span)`` of the Fourier axis of every scanned column, fitted together on the device.

``_fit_fourier_for_col`` (heavy-tail verdict, then the MAD-anchored or the min / max axis) ran once per column and power on the edge pool: about 1100 calls and 6 s of thread time inside the
3 s wall of the extra-basis scan at 100000 x 500, with the device idle. :func:`fit_axes_block` evaluates the same rule for a ``(k, n)`` block of finite columns in a few reductions
(``_detect_heavy_tail_numpy`` and ``_robust_lo_hi`` of ``hermite_fe/_hermite_robust``: median, 1.4826 MAD, the ``10 x`` outer band, its share and gap test, ``3 x`` scale bounds). A column whose MAD
collapses (the IQR fallback of ``_robust_scale``) is left to the host function. The values are the ones baked into the recipes and replayed verbatim, so fit and replay stay consistent.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["fit_axes_block", "prefetch_axis_fits"]

_BLOCK_BYTES = 256 << 20


def fit_axes_block(cp: Any, xs: Any) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """``(lo, span, host_mask)`` of the rows of the finite ``(k, n)`` device block ``xs``; ``host_mask`` marks the rows (MAD collapsed, or under 8 values) the host function must fit."""
    from mlframe.feature_selection.filters.hermite_fe._hermite_robust import (
        _ROBUST_AXIS_GAP,
        _ROBUST_AXIS_K,
        _ROBUST_AXIS_MAX_FRAC,
        _ROBUST_AXIS_OUTER_K,
        _robust_axis_enabled,
    )

    k, n = int(xs.shape[0]), int(xs.shape[1])
    mn = xs.min(axis=1).astype(cp.float64)
    mx = xs.max(axis=1).astype(cp.float64)
    lo = mn
    span = cp.maximum(mx - mn, 1e-12)
    host = cp.zeros(k, dtype=bool)
    if _robust_axis_enabled() and n >= 8:
        med = cp.median(xs, axis=1)
        dev = cp.abs(xs - med[:, None])
        scale = 1.4826 * cp.median(dev, axis=1).astype(cp.float64)
        degenerate = scale <= 1e-12
        thr = (_ROBUST_AXIS_OUTER_K * scale).astype(xs.dtype)
        outer = dev > thr[:, None]
        n_outer = outer.sum(axis=1)
        big = cp.asarray(np.inf, dtype=xs.dtype)
        bulk_edge = cp.where(outer, -big, dev).max(axis=1).astype(cp.float64)
        outer_min = cp.where(outer, dev, big).min(axis=1).astype(cp.float64)
        heavy = (n_outer > 0) & (n_outer <= _ROBUST_AXIS_MAX_FRAC * n) & ((outer_min / cp.maximum(bulk_edge, 1e-12)) >= _ROBUST_AXIS_GAP) & ~degenerate
        med64 = med.astype(cp.float64)
        rlo = med64 - _ROBUST_AXIS_K * scale
        rhi = med64 + _ROBUST_AXIS_K * scale
        lo = cp.where(heavy, rlo, lo)
        span = cp.where(heavy, cp.maximum(rhi - rlo, 1e-12), span)
        host = degenerate
    return cp.asnumpy(lo), cp.asnumpy(span), cp.asnumpy(host)


def prefetch_axis_fits(columns: "dict[str, np.ndarray]", powers: "tuple[int, ...]", fit_host: Any) -> "dict[tuple[str, int], tuple[float, float]]":
    """``{(column, power): (lo, span)}`` for the all-finite ``columns`` (``{name: values}``, one dtype) and the integer ``powers``; ``{}`` when the device is not usable.

    A row the device leaves to the host (collapsed MAD) is fitted by ``fit_host`` on the powered values."""
    if not columns:
        return {}
    try:
        import cupy as cp

        names = list(columns)
        first = columns[names[0]]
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
                lo, span, host = fit_axes_block(cp, dev)
                for j, c in enumerate(part):
                    if not ok[j]:
                        continue
                    if host[j]:
                        xp = columns[c] if int(p) == 1 else np.power(columns[c], int(p))
                        out[(c, int(p))] = tuple(float(v) for v in fit_host(xp))  # type: ignore[assignment]
                    else:
                        out[(c, int(p))] = (float(lo[j]), float(span[j]))
        return out
    except Exception as exc:  # the per-column fit answers
        logger.warning("fourier axis prefetch: device fit failed (%s: %s); the columns fit one by one", type(exc).__name__, exc)
        return {}
