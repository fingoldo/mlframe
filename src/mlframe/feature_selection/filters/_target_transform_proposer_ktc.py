"""Kernel-tuning entry of the target-transform proposer: the ``(T, p)`` plug-in MI between the equal-width codes of every column and each transform's codes, the parallel njit pass
``_proposer_scores_njit`` against the device twin ``proposer_scores_dev``, swept in every placement. The key is the row count; the sweep frame has 64 columns and 3 transforms.
"""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._target_transform_proposer_twin_gpu import proposer_scores_dev as _dev_fn

_SWEEP_ROWS = [200, 2_000, 40_000, 200_000]
_SWEEP_COLS = 64
_N_BINS = 10


def _host(X, zc, kz, n_bins):
    """The njit pass on contiguous inputs."""
    from ._target_transform_search import _proposer_scores_njit

    return _proposer_scores_njit(np.ascontiguousarray(X, dtype=np.float64), np.ascontiguousarray(zc, dtype=np.int64), np.ascontiguousarray(kz, dtype=np.int64), int(n_bins))  # Intentional float64: columns are coded against float64 edges


def _dev(X, zc, kz, n_bins):
    """The device pass (None without a usable device)."""
    return _dev_fn(X, zc, kz, int(n_bins))


def _sweep_inputs(dims: dict) -> tuple:
    """A normal ``(n, 64)`` frame and the codes of three monotone transforms of one positive target (fixed seed)."""
    from ._target_transform_search import _equal_width_codes

    n = int(dims["n_samples"])
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, _SWEEP_COLS))
    y = np.exp(X[:, 0] + 0.3 * rng.standard_normal(n))
    codes = [_equal_width_codes(f(y), _N_BINS) for f in (lambda v: v, np.cbrt, np.log)]
    return X, np.ascontiguousarray(np.stack(codes)), np.array([int(c.max()) + 1 for c in codes], dtype=np.int64), _N_BINS


_SPEC, _auto = column_entry(__name__, "target_transform_proposer_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=2)


def proposer_scores_auto(X: np.ndarray, zc: np.ndarray, kz: np.ndarray, n_bins: int) -> np.ndarray:
    """The ``(T, p)`` MI table on the side the cache picks for the row count of ``X``."""
    return np.asarray(_auto(X, zc, kz, int(n_bins)))
