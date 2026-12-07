"""Kernel-tuning entry of the per-group mean and sample standard deviation (``ddof=1``) of ``generate_grouped_agg_features``: pandas groupby against the device twin, swept in every placement.
The numeric columns travel as an ``(n, C)`` matrix with the integer group codes (``-1`` for a missing key), so the key is the row count."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._grouped_agg_moments_twin_gpu import group_moments_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_COLS = 8
_SWEEP_GROUPS = 64


def _host(X: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """``(2, G, C)`` mean and ``ddof=1`` std per group code ``0 .. G-1`` and column (NaN for a group without values), by the pandas groupby the call site used."""
    X, codes = np.asarray(X), np.asarray(codes)
    G = int(codes.max()) + 1 if codes.size and codes.max() >= 0 else 0
    gb = pd.DataFrame(X, copy=False).groupby(codes, sort=True)
    mean = gb.mean().reindex(range(G)).to_numpy(dtype=np.float64)  # Intentional float64: statistic output
    std = gb.std(ddof=1).reindex(range(G)).to_numpy(dtype=np.float64)  # Intentional float64: statistic output
    return np.stack([mean, std])


def _dev(X, codes):
    """The device moments stacked as ``(2, G, C)``; None without a device."""
    r = _dev_fn(codes, X)
    return None if r is None else np.stack(r)


def _sweep_inputs(dims: dict) -> tuple:
    """``_SWEEP_COLS`` normal columns with about 1% NaN and ``_SWEEP_GROUPS`` group codes (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    X = rng.standard_normal((n, _SWEEP_COLS))
    X[rng.random((n, _SWEEP_COLS)) < 0.01] = np.nan
    return X, rng.integers(0, _SWEEP_GROUPS, n).astype(np.int64)


_SPEC, _auto = column_entry(__name__, "grouped_agg_moments_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=2)


def grouped_moments_auto(X: np.ndarray, codes: np.ndarray) -> tuple:
    """``(mean, std)`` each ``(G, C)`` of the ``(n, C)`` columns by group code, on the side the cache picks for the row count."""
    out = np.asarray(_auto(X, codes), dtype=np.float64)  # Intentional float64: statistic output
    return out[0], out[1]


__all__ = ["_SPEC", "_SWEEP_ROWS", "grouped_moments_auto"]
