"""Kernel-tuning entry of ``_missingness_fe._bitpack_rows_njit`` (per-row bit-pack of a missingness block into one int64): njit host against the device twin, swept in every
placement. Both sides return the ``(n,)`` int64 word vector; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._missingness_fe import _bitpack_rows_njit as _host_fn
from ._missingness_fe_twin_gpu import bitpack_rows_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 10_000_000]
_SWEEP_K = 12


def _host(arr) -> np.ndarray:
    """The host per-row words."""
    return np.asarray(_host_fn(np.ascontiguousarray(np.asarray(arr))))


def _sweep_inputs(dims: dict) -> tuple:
    """An ``(n, k)`` boolean missingness block (fixed seed)."""
    rng = np.random.default_rng(0)
    return (rng.random((int(dims["n_samples"]), _SWEEP_K)) < 0.3,)


_SPEC, _auto = column_entry(__name__, "bitpack_rows_backend", _host, _dev_fn, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=1)


def bitpack_rows_auto(arr: np.ndarray) -> np.ndarray:
    """The per-row bit-pack of an ``(n, k)`` block with ``k <= 63`` on the side the cache picks for the row count."""
    return _auto(arr)  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "bitpack_rows_auto"]
