"""Kernel-tuning entry of the column proxy of the orthogonal meta scorer (``_dcor_proxy_columns``: per all-finite column ``max(|Spearman|, |Pearson(|x - mean|, y)|)``): the scipy rank pass
against the device twin, swept in every placement. The key is the row count."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._orthogonal_meta_scorer_fe_twin_gpu import dcor_proxy_columns_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [5_000, 20_000, 100_000]
_SWEEP_COLS = 16


def _host(A: np.ndarray, y_sub: np.ndarray) -> np.ndarray:
    """The host column proxy of the meta scorer."""
    from ._orthogonal_meta_scorer_fe import _dcor_proxy_columns

    return _dcor_proxy_columns(A, y_sub)


def _dev(A, y_sub):
    """The device column proxy (None when the device cannot take it)."""
    return _dev_fn(A, y_sub)


def _sweep_inputs(dims: dict) -> tuple:
    """``_SWEEP_COLS`` all-finite columns (monotone, symmetric and noise) and a target (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    y = rng.standard_normal(n)
    A = rng.standard_normal((n, _SWEEP_COLS))
    A[:, 0] += y
    A[:, 1] = np.abs(y) + 0.5 * rng.standard_normal(n)
    return A, y


_SPEC, _auto = column_entry(__name__, "dcor_proxy_columns_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-9, salt=2)


def dcor_proxy_columns_auto(A: np.ndarray, y_sub: np.ndarray) -> np.ndarray:
    """The finite per-column proxies of the all-finite ``(m, k)`` matrix on the side the cache picks for ``m``."""
    return np.asarray(_auto(A, y_sub), dtype=np.float64)  # Intentional float64: statistic output


__all__ = ["_SPEC", "_SWEEP_ROWS", "dcor_proxy_columns_auto"]
