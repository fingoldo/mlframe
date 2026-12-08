"""Held-out cubic R^2 gate of the extra-basis scan, for a block of columns on the device.

``_heldout_smooth_r2_fast`` ranked every column (compiled radix order), then solved a 4 x 4 normal system on the training rows and scored the validation rows: 500 calls and 3.3 s of thread
time at 100000 x 500 with the device idle. :func:`heldout_r2_block` does the same for a ``(k, n)`` block: average ranks from a sort and two ``searchsorted`` passes, the power sums
``sum z^0..z^6`` and ``sum y z^0..z^3`` of the training rows in float64, a batched solve and the validation squared error. A column the device cannot settle (a constant or non-finite one,
a singular system) is returned in ``host_mask`` for the host function.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["heldout_r2_block", "prefetch_heldout_r2"]

_BLOCK_BYTES = 192 << 20


def heldout_r2_block(cp: Any, xs: Any, prep: tuple) -> "tuple[np.ndarray, np.ndarray]":
    """``(r2, host_mask)`` of the rows of the ``(k, n)`` device block ``xs`` against ``prep`` of ``_heldout_smooth_r2_prep``; ``host_mask`` marks rows the host function must score."""
    va, _tr, y_tr, yv, sst = prep
    k, n = int(xs.shape[0]), int(xs.shape[1])
    va_d = cp.asarray(np.ascontiguousarray(va))
    tr_d = ~va_d
    ytr = cp.asarray(np.ascontiguousarray(y_tr, dtype=np.float64))
    yva = cp.asarray(np.ascontiguousarray(yv, dtype=np.float64))
    rng = (xs.max(axis=1) - xs.min(axis=1)).astype(cp.float64)
    host = ~cp.isfinite(rng) | (rng <= 1e6 * 1e-12)
    ranks = cp.empty((k, n), dtype=cp.float64)
    for j in range(k):
        s = cp.sort(xs[j])
        ranks[j] = (cp.searchsorted(s, xs[j], side="left") + cp.searchsorted(s, xs[j], side="right") - 1) * 0.5
    z = ranks * (2.0 / max(n - 1, 1)) - 1.0
    ztr = z[:, tr_d]
    pw = [cp.ones_like(ztr)]
    for _ in range(6):
        pw.append(pw[-1] * ztr)
    s_sum = cp.stack([p.sum(axis=1) for p in pw], axis=1)
    rhs = cp.stack([(pw[i] * ytr[None, :]).sum(axis=1) for i in range(4)], axis=1)
    idx = np.array([[6 - r - c for c in range(4)] for r in range(4)])
    a = s_sum[:, idx]
    b = rhs[:, ::-1]
    coef = cp.linalg.solve(a, b[:, :, None])[:, :, 0]
    zva = z[:, va_d]
    pred = ((coef[:, 0:1] * zva + coef[:, 1:2]) * zva + coef[:, 2:3]) * zva + coef[:, 3:4]
    sse = ((yva[None, :] - pred) ** 2).sum(axis=1)
    r2 = 1.0 - sse / float(sst)
    host = host | ~cp.isfinite(r2)
    return cp.asnumpy(r2), cp.asnumpy(host)


def prefetch_heldout_r2(columns: "dict[str, np.ndarray]", prep: tuple, fit_host: Callable[[np.ndarray, tuple], float]) -> "dict[str, float]":
    """``{column: held-out R^2}`` of the all-finite ``columns`` (one dtype, row count that of ``prep``); a column the device leaves is scored by ``fit_host(x, prep)``; ``{}`` when the device fails."""
    if not columns:
        return {}
    try:
        import cupy as cp

        names = list(columns)
        n = int(columns[names[0]].shape[0])
        if n != prep[0].size:
            return {}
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
