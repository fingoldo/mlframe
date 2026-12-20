"""Kernel-tuning entry of the linear replay of ``_orthogonal_cluster_basis_fe.compute_cluster_aggregate`` (stored mean / std / sign standardisation of the member block dotted with
the stored combiner weights): njit host against the device twin, swept in every placement. Both sides return the ``(n,)`` aggregate; the key is the row count.
"""

from __future__ import annotations


from typing import Any
import numpy as np

from ._ktc_entry import column_entry
from ._numba_utils_fe_kernels import _linear_replay_njit
from ._orthogonal_cluster_basis_fe_twin_gpu import cluster_linear_aggregate_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 10_000_000]
_SWEEP_M = 6


def _host(block, mean, std, signs, weights) -> np.ndarray:
    """The host replay aggregate of the raw member block."""
    f8 = np.float64  # Intentional float64: value construction of the cluster aggregate (the engineered column), always float64 so fit and replay match
    std_h = np.asarray(std, dtype=f8).ravel()
    return _linear_replay_njit(  # type: ignore[no-any-return]
        np.ascontiguousarray(np.asarray(block), dtype=f8), np.asarray(mean, dtype=f8).ravel(), np.where(std_h > 0.0, std_h, 1.0),
        np.asarray(signs, dtype=f8).ravel(), np.asarray(weights, dtype=f8).ravel(),
    )


def _dev(block, mean, std, signs, weights):
    """The device replay aggregate (None without a usable device)."""
    cols = [block[:, j] for j in range(int(block.shape[1]))]
    return _dev_fn(cols, mean, std, signs, weights)


def _sweep_inputs(dims: dict) -> tuple:
    """A raw member block with a few non-finite values and stored statistics (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    block = rng.standard_normal((n, _SWEEP_M)) * 2.0 + 1.0
    block[::53, 0] = np.nan
    block[::97, 1] = np.inf
    return block, np.full(_SWEEP_M, 1.0), np.full(_SWEEP_M, 2.0), np.where(np.arange(_SWEEP_M) % 2 == 0, 1.0, -1.0), np.full(_SWEEP_M, 1.0 / _SWEEP_M)


_SPEC, _auto = column_entry(__name__, "cluster_linear_aggregate_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def cluster_linear_aggregate_auto(block: np.ndarray, mean: Any, std: Any, signs: Any, weights: Any) -> np.ndarray:
    """The linear replay aggregate of the raw ``(n, m)`` member block on the side the cache picks for the row count."""
    return _auto(block, mean, std, signs, weights)  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "cluster_linear_aggregate_auto"]
