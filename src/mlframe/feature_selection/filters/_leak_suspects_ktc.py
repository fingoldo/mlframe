"""Kernel-tuning entry of ``_leak_suspects.leak_score`` (how close one column alone is to determining the target): host numpy against the device twin, swept in every placement.
Both sides return a one-element array; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._leak_suspects import leak_score as _host_fn
from ._leak_suspects_twin_gpu import leak_score_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]


def _host(column, y) -> np.ndarray:
    """The host leak score as a one-element array."""
    return np.asarray([_host_fn(np.asarray(column), np.asarray(y))])


def _dev(column, y):
    """The device leak score as a one-element array (None without a usable device)."""
    r = _dev_fn(column, y)
    return None if r is None else np.asarray([r])


def _sweep_inputs(dims: dict) -> tuple:
    """A column that is a noisy score of a binary target, with ties and a few missing values, and the target (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    y = rng.integers(0, 2, n).astype(np.int64)
    col = np.round(y + 0.8 * rng.standard_normal(n), 2)
    col[:: max(n // 50, 1)] = np.nan
    return col, y


_SPEC, _auto = column_entry(__name__, "leak_score_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def leak_score_auto(column: np.ndarray, y: np.ndarray) -> float:
    """The leak score of ``column`` against ``y`` on the side the cache picks for the row count."""
    return float(_auto(column, y)[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "leak_score_auto"]
