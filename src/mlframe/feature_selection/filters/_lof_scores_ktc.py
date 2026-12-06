"""Kernel-tuning entry of ``lof_scores`` (the Local Outlier Factor of every row against the other rows): the parallel host pass ``lof_scores_host`` against the device twin
``lof_scores_dev``, swept in every placement. The key is the row count; the sweep matrix has 4 columns and k = 20."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._lof_fe_twin_gpu import lof_scores_dev as _dev_fn

_SWEEP_ROWS = [200, 1_000, 4_000, 12_000]
_SWEEP_COLS = 4
_K = 20


def _host(X, k):
    """The host scores."""
    from ._lof_fe import lof_scores_host

    return lof_scores_host(np.asarray(X), k=int(k))


def _dev(X, k):
    """The device scores (None without a usable device or for k above the kernel limit)."""
    return _dev_fn(np.asarray(X), k=int(k))


def _sweep_inputs(dims: dict) -> tuple:  # audit-exempt: duplicate_function_body -- per-module hook of the twin and tuning-cache pattern over that module's own source, function and cache; the shared work lives in the helper it calls
    """A normal ``(n, 4)`` matrix in the criterion dtype (fixed seed) and ``k``."""
    from ._fe_usability_signal import _crit_np_dtype

    rng = np.random.default_rng(0)
    return rng.standard_normal((int(dims["n_samples"]), _SWEEP_COLS)).astype(_crit_np_dtype()), _K


_SPEC, _auto = column_entry(__name__, "lof_scores_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-4, atol=1e-6)


def lof_scores_auto(X: np.ndarray, k: int) -> np.ndarray:
    """The LOF scores on the side the cache picks for the row count; the host form where the device declines (non-finite input, tiny n, large k)."""
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[0] < 3 or int(k) < 1:
        from ._lof_fe import lof_scores_host

        return lof_scores_host(X, k=int(k))
    return np.asarray(_auto(X, int(k)))
