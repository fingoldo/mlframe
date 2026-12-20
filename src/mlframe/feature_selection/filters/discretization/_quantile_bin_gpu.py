"""Quantile binning of a finite float32 block on the device, with the codes of the host radix kernel.

:func:`quantile_bin_block_radix` sorts every column on the host (an LSD radix sort per column on the cores), reads numpy's linear-interpolation quantile edges off the sorted copy and counts, per
value, the distinct inner edges at or below it. Here the existing device twin ``_qbin_block_gpu.sync_free_qbin_codes_block`` selects the order statistics, interpolates the edges in double and counts on the device;
the same codes. The KTC entry picks the side by row count; the host
radix kernel is the twin and the reference.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mlframe.feature_selection.filters._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [20_000, 100_000, 500_000]
_SWEEP_COLS = 64
_SWEEP_BINS = 10


def quantile_codes_device(v: np.ndarray, n_bins: int, two_class: bool) -> Any:
    """The ``(columns, n)`` codes of :func:`quantile_bin_block_radix` for the finite float32 block ``v`` from the existing device twin ``_qbin_block_gpu.sync_free_qbin_codes_block`` (radix-selected order
    statistics, edges in double, one counting thread per value; int8 on the way back when the codes fit), or ``None`` without a usable device."""
    try:
        import cupy as cp
    except ImportError:
        return None
    from .._qbin_block_gpu import sync_free_qbin_codes_block

    k, n = int(v.shape[0]), int(v.shape[1])
    if k == 0 or n == 0:
        return cp.zeros((k, n), dtype=cp.int16)
    dt = np.int8 if int(n_bins) <= 126 else np.int16
    codes = sync_free_qbin_codes_block(cp, cp.asarray(np.ascontiguousarray(v, dtype=np.float32)), int(n_bins), edge_double=True, two_class=bool(two_class), out_dtype=dt)
    return codes.astype(dt, copy=False)


def _host(vt: np.ndarray, n_bins: Any, two_class: Any) -> np.ndarray:
    """The host radix kernel on the ``(columns, n)`` block whose transpose is ``vt``."""
    from ._quantile_radix import quantile_bin_block_radix

    v = np.ascontiguousarray(np.asarray(vt).T)
    codes = np.empty(v.shape, dtype=np.int16)
    quantile_bin_block_radix(v, int(n_bins), codes, bool(two_class))
    return codes


def _dev(vt: np.ndarray, n_bins: Any, two_class: Any) -> Any:
    """The device codes of the block whose transpose is ``vt`` (``None`` without a device)."""
    return quantile_codes_device(np.asarray(vt).T, int(n_bins), bool(two_class))


def _sweep_inputs(dims: dict) -> tuple:
    """A ``(n, 64)`` transposed block of Gaussian columns with a few discrete ones (fixed seed), ten bins, one class below three edges."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    v = rng.standard_normal((_SWEEP_COLS, n)).astype(np.float32)
    v[::8] = np.round(v[::8])
    return np.ascontiguousarray(v).T, _SWEEP_BINS, False


_SPEC, _auto = column_entry(__name__, "quantile_bin_block_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=1)


def quantile_bin_block_auto(v: np.ndarray, n_bins: int, codes: np.ndarray, two_class: bool = True) -> None:
    """Fill ``codes`` with the quantile codes of the finite float32 block ``v`` ``(columns, n)`` on the side the cache picks for ``n`` rows."""
    out = _auto(np.asarray(v).T, int(n_bins), bool(two_class))
    codes[...] = out.get() if hasattr(out, "get") else out


__all__ = ["_SPEC", "_SWEEP_ROWS", "quantile_bin_block_auto", "quantile_codes_device"]
