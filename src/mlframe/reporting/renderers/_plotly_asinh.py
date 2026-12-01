"""asinh axis support for the plotly renderer (plotly has no native asinh axis type).

The matplotlib twin sets an ``asinh`` axis scale. Plotly cannot, so the data are transformed to ``arcsinh(v / linear_width)`` and the
axis is labelled with the original values at ``0`` and ``+-10^k`` ticks, mirroring ``matplotlib._apply_asinh_x`` (audit 38-F6).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, List, Optional, Tuple

import numpy as np

from mlframe.reporting.spec import LinePanelSpec

TickKw = Optional[Tuple[List[float], List[str]]]


def asinh_t(values: Any, linear_width: float) -> np.ndarray:
    """Forward transform ``arcsinh(v / linear_width)`` (NaN-preserving)."""
    lw = max(float(linear_width), 1e-12)
    return np.asarray(np.arcsinh(np.asarray(values, dtype=np.float64) / lw))


def asinh_ticks(lo: float, hi: float, linear_width: float) -> TickKw:
    """Tick positions (transformed) and labels (original values) at 0 and +-10^k, at least 1 asinh unit apart; ``None`` when fewer than 2."""
    lw = max(float(linear_width), 1e-12)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return None
    k0 = int(np.floor(np.log10(lw)))
    cand = sorted({0.0, *(s * 10.0**k for k in range(k0 + 1, k0 + 18) for s in (-1.0, 1.0))})
    cand = [v for v in cand if lo <= v <= hi]
    ticks: List[float] = [0.0] if lo <= 0.0 <= hi else []
    for v in sorted(cand, key=abs):
        if all(abs(float(np.arcsinh(v / lw)) - float(np.arcsinh(t / lw))) >= 1.0 for t in ticks):
            ticks.append(v)
    ticks.sort()
    if len(ticks) < 2:
        return None
    return [float(np.arcsinh(v / lw)) for v in ticks], [f"{v:g}" for v in ticks]


def _flat_finite(arrs: Any) -> np.ndarray:
    """Concatenate the finite values of one array or a tuple of arrays."""
    seq = arrs if isinstance(arrs, tuple) else (arrs,)
    parts = [np.asarray(a, dtype=np.float64).ravel() for a in seq]
    cat = np.concatenate(parts) if parts else np.empty(0)
    return np.asarray(cat[np.isfinite(cat)])


def asinh_line_spec(p: LinePanelSpec) -> Tuple[LinePanelSpec, TickKw, TickKw]:
    """Return ``(spec, x_ticks, y_ticks)``: ``p`` with its asinh axes transformed to linear ones, plus the tick overrides to apply."""
    x_asinh = getattr(p, "xscale", "linear") == "asinh"
    y_asinh = p.yscale == "asinh"
    if not (x_asinh or y_asinh):
        return p, None, None
    changes: dict = {}
    x_ticks: TickKw = None
    y_ticks: TickKw = None
    if y_asinh:
        yv = _flat_finite(p.y)
        nz = np.abs(yv[yv != 0])
        lw = float(np.percentile(nz, 10)) if nz.size else 1.0
        ys = p.y if isinstance(p.y, tuple) else (p.y,)
        new_y = tuple(asinh_t(v, lw) for v in ys)
        changes["y"] = new_y if isinstance(p.y, tuple) else new_y[0]
        if p.band is not None:
            changes["band"] = (asinh_t(p.band[0], lw), asinh_t(p.band[1], lw))
        if p.ylim is not None:
            changes["ylim"] = (float(asinh_t(p.ylim[0], lw)), float(asinh_t(p.ylim[1], lw)))
        if yv.size:
            y_ticks = asinh_ticks(float(yv.min()), float(yv.max()), lw)
        changes["yscale"] = "linear"
    if x_asinh:
        lwx = float(getattr(p, "xscale_linear_width", 1.0))
        xv = _flat_finite(p.x)
        if isinstance(p.x, tuple):
            changes["x"] = tuple(asinh_t(v, lwx) for v in p.x)
        else:
            changes["x"] = asinh_t(p.x, lwx)
        if p.band is not None and "band" not in changes:
            changes["band"] = p.band
        if p.xlim is not None:
            changes["xlim"] = (float(asinh_t(p.xlim[0], lwx)), float(asinh_t(p.xlim[1], lwx)))
        if xv.size:
            x_ticks = asinh_ticks(float(xv.min()), float(xv.max()), lwx)
        changes["xscale"] = "linear"
    return replace(p, **changes), x_ticks, y_ticks
