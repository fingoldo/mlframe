"""The fixed-grid Fourier legs of every scanned column built in blocks, on the device or by the numba block twin, instead of one numpy sin / cos / std chain per column and frequency.

``generate_extra_basis_features`` scans its columns on the edge pool; the per-column Fourier step used to compute ``z``, two ``sincos`` legs per frequency and their standard deviations on
the host while the device stood idle (about 2.5 s of idle wall at 100000 x 500). The scan now registers the legs as placeholders in the output dictionaries (so the output order is the
serial one) and :func:`fill_fourier_legs` computes them all: the names go in blocks of at most ``BLOCK_BYTES`` of output, each block by ``fourier_block_cuda`` when the kernel-tuning entry
``fourier_block_backend`` prefers it, else by ``fourier_block_host``. A leg whose standard deviation is not above 1e-12 is dropped with its metadata, as the per-column code did.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from ._extra_basis_fourier_cuda import block_preferred, fourier_block_cuda
from ._fourier_block_host import fourier_block_host

logger = logging.getLogger(__name__)

__all__ = ["fill_fourier_legs", "BLOCK_BYTES"]

#: Output bytes of one block of names (the device holds the block plus its stacked sources; the host twin returns the same array).
BLOCK_BYTES = 256 << 20
_STD_FLOOR = 1e-12


def _params(metas: "list[dict]", dtype: Any) -> tuple:
    """The per-name parameter vectors of the block kernels (``lo``, ``span``, ``w``, ``cosine``, ``power``), in the element type."""
    lo = np.array([float(m["lo"]) for m in metas], dtype=dtype)
    span = np.array([max(float(m["span"]), 1e-12) for m in metas], dtype=dtype)
    w = np.array([(2.0 * math.pi) * float(m["freq"]) for m in metas], dtype=dtype)
    cosine = np.array([1 if m["kind"] == "cos" else 0 for m in metas], dtype=np.int64)
    power = np.array([int(m["power"]) for m in metas], dtype=np.int64)
    return lo, span, w, cosine, power


def _host_block(sources: "list[np.ndarray]", slot: "list[int]", metas: "list[dict]") -> "tuple[np.ndarray, np.ndarray]":
    """``(legs, keep)`` of one block by the numba twin: the ``(names, rows)`` legs and whether each has a standard deviation above the floor."""
    from ._orth_extra_basis_fe_generate import _std_vs

    xs = np.ascontiguousarray(np.stack(sources))
    lo, span, w, cosine, power = _params(metas, xs.dtype)
    k = len(metas)
    legs = fourier_block_host(xs, np.asarray(slot, dtype=np.int64), cosine, power, np.zeros(k, dtype=np.int64), lo, span, np.zeros(k, dtype=xs.dtype), np.ones(k, dtype=xs.dtype), w)
    keep = np.fromiter((_std_vs(legs[j], _STD_FLOOR) > _STD_FLOOR for j in range(k)), dtype=bool, count=k)
    return legs, keep


def _device_block(sources: "list[np.ndarray]", slot: "list[int]", metas: "list[dict]") -> "tuple[np.ndarray, np.ndarray] | None":
    """``(legs, keep)`` of one block on the device, or ``None`` when the device declines (no device, or the kernel failed)."""
    try:
        import cupy as cp
    except ImportError:
        return None
    try:
        dev = [cp.asarray(np.ascontiguousarray(s)) for s in sources]
        out = fourier_block_cuda(cp, [dev[i] for i in slot], metas)
        if out is None:
            return None
        keep = np.asarray(cp.asnumpy(out.std(axis=1) > _STD_FLOOR), dtype=bool)
        legs = np.empty(out.shape, dtype=out.dtype)  # the constant legs are dropped by the caller, so only the kept rows cross the bus
        kept = np.flatnonzero(keep)
        if kept.size:
            legs[kept] = cp.asnumpy(out if kept.size == keep.size else out[cp.asarray(kept)])
        return legs, keep
    except Exception as exc:  # the host twin answers for the block
        logger.warning("fourier legs block: device build failed (%s: %s); the numba twin builds it", type(exc).__name__, exc)
        return None


def fill_fourier_legs(out_cols: dict, meta: dict, names: "list[str]", xs: "dict[str, np.ndarray]") -> None:
    """Replace the ``None`` placeholders of ``names`` in ``out_cols`` by their legs and drop (from ``out_cols`` and ``meta``) the ones that are constant.

    ``meta[name]`` carries ``src`` (a key of ``xs``), ``kind``, ``freq``, ``lo``, ``span`` and ``power``; ``xs`` are the finite source columns, all of one length and dtype.
    """
    if not names:
        return
    first = xs[meta[names[0]]["src"]]
    per_block = max(1, BLOCK_BYTES // max(1, int(first.shape[0]) * int(first.dtype.itemsize)))
    for start in range(0, len(names), per_block):
        part = names[start : start + per_block]
        metas = [meta[nm] for nm in part]
        order: "dict[str, int]" = {}
        slot = [order.setdefault(m["src"], len(order)) for m in metas]
        sources = [xs[c] for c in order]
        built = _device_block(sources, slot, metas) if block_preferred(len(part)) else None
        legs, keep = built if built is not None else _host_block(sources, slot, metas)
        for j, nm in enumerate(part):
            if keep[j]:
                out_cols[nm] = legs[j]
            else:
                del out_cols[nm]
                del meta[nm]
