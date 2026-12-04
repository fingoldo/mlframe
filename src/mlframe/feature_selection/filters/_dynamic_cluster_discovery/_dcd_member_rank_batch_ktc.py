"""Kernel-tuning entry of ``_dcd_member_rank_batch._mi_loop_parallel`` (unconditional ``I(X_j; Y)`` of every candidate column against a merged target): host njit against the
device twin, swept in every placement. The first operand is the ``(n, F)`` bin-code matrix, which carries the row count as the key; the device refuses a table above the
shared-memory limit and the host answers."""

from __future__ import annotations

import numpy as np

from .._ktc_entry import column_entry
from ._dcd_member_rank_batch import _mi_loop_parallel as _host_fn
from ._dcd_member_rank_batch_twin_gpu import mi_loop_parallel_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_COLUMNS = 24
_SWEEP_BINS = 8


def _host(factors_data, cand, y, nbins) -> np.ndarray:
    """The host MI of every candidate as a ``(len(cand),)`` array."""
    return np.asarray(_host_fn(factors_data, np.asarray(cand, dtype=np.int64), np.asarray(y, dtype=np.int64), np.asarray(nbins, dtype=np.int64)))


def _dev(factors_data, cand, y, nbins):
    """The device MI of every candidate (None without a usable device or beyond the shared-memory limit)."""
    return _dev_fn(factors_data, cand, y, nbins)


def _sweep_inputs(dims: dict) -> tuple:
    """A bin-code matrix whose columns depend on the first two (the target) to different degrees (fixed seed): ``(codes, candidates, target columns, bin counts)``."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    fd = rng.integers(0, _SWEEP_BINS, size=(n, _SWEEP_COLUMNS)).astype(np.int32)
    flip = rng.random((n, _SWEEP_COLUMNS)) < np.linspace(0.0, 0.9, _SWEEP_COLUMNS)[None, :]
    fd[:, 2:] = np.where(flip[:, 2:], fd[:, 2:], fd[:, :1])
    return fd, np.arange(2, _SWEEP_COLUMNS, dtype=np.int64), np.asarray([0, 1], dtype=np.int64), np.full(_SWEEP_COLUMNS, _SWEEP_BINS, dtype=np.int64)


_SPEC, _auto = column_entry(__name__, "mi_loop_parallel_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def mi_loop_parallel_auto(factors_data: np.ndarray, cand: np.ndarray, y: np.ndarray, nbins: np.ndarray) -> np.ndarray:
    """``I(X_j; Y)`` of every candidate column on the side the cache picks for the row count."""
    return _auto(factors_data, cand, y, nbins)  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "mi_loop_parallel_auto"]
