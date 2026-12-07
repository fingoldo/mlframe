"""Kernel-tuning entry of ``_gather_code_columns`` (``out[j] = table[slots[j]]``, the code rows of a permuted-target binner): host parallel copy against the device twin, swept in
every placement. The key is the row length of the table."""

from __future__ import annotations

import logging

import numpy as np

from .._gather_code_columns_twin_gpu import gather_code_columns_dev as _dev_fn
from .._ktc_entry import column_entry
from ._null_binner import _gather_code_columns as _host_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
logger = logging.getLogger(__name__)


_SWEEP_ROWS = [100_000, 1_000_000, 4_000_000]


def _sweep_inputs(dims: dict) -> tuple:
    """A (64, n) int8 code table and twenty-four slots into it (fixed seed)."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 32, (64, int(dims["n_samples"]))).astype(np.int8), rng.integers(0, 64, 24).astype(np.int64)


def _host(table, slots):
    """The host gather into a fresh block."""
    out = np.empty((int(np.shape(slots)[0]), int(np.shape(table)[1])), dtype=np.int8)
    _host_fn(np.asarray(table), np.asarray(slots), out)
    return out


def _dev(table, slots):
    """The device gather (None without a device)."""
    out = np.empty((int(slots.shape[0]), int(table.shape[1])), dtype=np.int8)
    return _dev_fn(table, slots, out)


_SPEC, _auto = column_entry(__name__, "gather_code_columns_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0)


def gather_code_columns_auto(table: np.ndarray, slots: np.ndarray, out: np.ndarray) -> None:
    """``out[j] = table[slots[j]]`` on the side the cache picks for the row length; ``out`` is filled in place either way."""
    if _SPEC is not None:
        try:
            if str(_SPEC.choose(n_samples=int(out.shape[1]))) == "device":
                dev = _dev_fn(table, slots, out)
                if dev is not None:
                    out[...] = dev
                    return
        except Exception as exc:  # the cache is optional: the host gather stands
            logger.debug("device cache unavailable (%s: %s); the host gather stands", type(exc).__name__, exc)
    _host_fn(table, slots, out)


__all__ = ["_SPEC", "_SWEEP_ROWS", "gather_code_columns_auto"]
