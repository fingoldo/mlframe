"""Kernel-tuning entry of the batched Spearman correlation of ``_monotonic_stability`` (every column of an ``(n, p)`` matrix against one target): the scipy rank pass against the device twin,
swept in every placement. The key is the row count."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._monotonic_stability_twin_gpu import spearman_corr_batch_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 500_000]
_SWEEP_COLS = 16


def _host(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The host batched Spearman of ``_monotonic_stability``."""
    from ._monotonic_stability import _spearman_corr_batch

    return _spearman_corr_batch(x, y)


def _dev(x, y):
    """The device batched Spearman (None when the device cannot take it)."""
    return _dev_fn(x, y)


def _sweep_inputs(dims: dict) -> tuple:
    """``_SWEEP_COLS`` columns correlated with a target, with some tied values (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    y = rng.standard_normal(n)
    x = 0.3 * y[:, None] + rng.standard_normal((n, _SWEEP_COLS))
    x[:, 0] = np.round(x[:, 0], 1)
    return x, y


_SPEC, _auto = column_entry(__name__, "spearman_corr_batch_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-9, salt=2)


def spearman_corr_batch_auto(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``(p,)`` signed Spearman correlations of the ``(n, p)`` columns on the side the cache picks for ``n``."""
    return np.asarray(_auto(x, y), dtype=np.float64)  # Intentional float64: statistic output


__all__ = ["_SPEC", "_SWEEP_ROWS", "spearman_corr_batch_auto"]
