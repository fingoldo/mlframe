"""Kernel-tuning entry of the standardised block of ``_row_stat_fe`` (key: the row count): ``_standardised_block`` against the fused device twin ``standardised_block_gpu``,
swept in every placement."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._row_stat_fe_twin_gpu import standardised_block_gpu as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [50_000, 500_000, 2_000_000]
_SWEEP_COLS = 8


def _host(A, mu, sd):
    """The host ``(p, n)`` standardised block."""
    from ._row_stat_fe import _standardised_block

    return _standardised_block(A, mu, sd)


def _dev(A, mu, sd):
    """The device ``(p, n)`` standardised block in the dtype of the host result (None without a device)."""
    out = _dev_fn(A, mu, sd)
    if out is None:
        return None
    return out.astype(np.result_type(np.asarray(A).dtype, np.asarray(mu).dtype, np.asarray(sd).dtype), copy=False)


def _sweep_inputs(dims: dict) -> tuple:
    """A ``(rows, 8)`` block with a few non-finite cells, its column means and spreads (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    A = rng.standard_normal((n, _SWEEP_COLS)).astype(np.float32)
    A[::997, 0] = np.nan
    A[::1999, 1] = np.inf
    fin = np.where(np.isfinite(A), A, np.nan)
    return A, np.nanmean(fin, axis=0), np.nanstd(fin, axis=0)


_SPEC, _auto = column_entry(__name__, "row_stat_standardised_block_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-5, atol=1e-6, salt=2)


def standardised_block_auto(A: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """``_standardised_block(A, mu, sd)`` on the side the cache picks for the row count."""
    if np.ndim(A) != 2 or not np.size(A):
        return _host(A, mu, sd)  # type: ignore[no-any-return]
    return _auto(A, mu, sd)  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "standardised_block_auto"]
