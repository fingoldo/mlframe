"""Kernel-tuning entry of the group-blocked plug-in MI (``_group_blocked_mi``: per-group joint tables and their size-weighted mean): host njit against the device twin, swept in every placement.
The key is the row count."""

from __future__ import annotations

import numpy as np

from .._ktc_entry import column_entry
from ._group_blocked_mi_twin_gpu import group_blocked_mi_dev as _dev_fn
from ._group_mi import _group_blocked_mi as _host_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 8_000_000]
_SWEEP_GROUPS = 200
_SWEEP_BINS = 8


def _host(cx, cy, sort_idx, offsets, k_x=_SWEEP_BINS, k_y=_SWEEP_BINS, min_rows=20, size_weighted=True, use_mm=True):
    """The host group-blocked MI as a one-element array."""
    return np.asarray([_host_fn(np.asarray(cx), np.asarray(cy), np.asarray(sort_idx), np.asarray(offsets), int(k_x), int(k_y), int(min_rows), bool(size_weighted), bool(use_mm))])


def _dev(cx, cy, sort_idx, offsets, k_x=_SWEEP_BINS, k_y=_SWEEP_BINS, min_rows=20, size_weighted=True, use_mm=True):
    """The device group-blocked MI as a one-element array (None when the device cannot take it)."""
    r = _dev_fn(cx, cy, sort_idx, offsets, int(k_x), int(k_y), int(min_rows), bool(size_weighted), bool(use_mm))
    return None if r is None else np.asarray([r])


def _sweep_inputs(dims: dict) -> tuple:
    """Two 8-bin code columns related inside ``_SWEEP_GROUPS`` equal groups, the row order sorted by group and the group offsets (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    cx = rng.integers(0, _SWEEP_BINS, n).astype(np.int32)
    cy = ((cx + rng.integers(0, 3, n)) % _SWEEP_BINS).astype(np.int32)
    return cx, cy, np.arange(n, dtype=np.int64), np.linspace(0, n, _SWEEP_GROUPS + 1).astype(np.int64)


_SPEC, _auto = column_entry(__name__, "group_blocked_mi_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12)


def group_blocked_mi_auto(cx: np.ndarray, cy: np.ndarray, sort_idx: np.ndarray, offsets: np.ndarray, k_x: int, k_y: int, min_rows: int, size_weighted: bool, use_mm: bool) -> float:
    """The group-blocked MI on the side the cache picks for the row count."""
    return float(_auto(cx, cy, sort_idx, offsets, int(k_x), int(k_y), int(min_rows), bool(size_weighted), bool(use_mm))[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "group_blocked_mi_auto"]
