"""Kernel-tuning entry of the frozen-statistics Mahalanobis scores of ``_mahalanobis_density_fe._score_from_frozen``: host einsum against the fused device twin, swept in every placement.
The key is the row count; the fit, the replay and the recipe adapter call it through ``mahalanobis_scores_auto``."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._mahalanobis_density_fe_twin_gpu import mahalanobis_scores_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_COLS = 6


def _host(X_cols, mu, sigma_inv):
    """The host Mahalanobis distances of the rows at the policy dtype."""
    from ._mahalanobis_density_fe import _score_from_frozen

    return _score_from_frozen(np.asarray(X_cols), np.asarray(mu), np.asarray(sigma_inv))


def _dev(X_cols, mu, sigma_inv):
    """The device Mahalanobis distances of the rows (None without a device)."""
    return _dev_fn(X_cols, mu, sigma_inv)


def _sweep_inputs(dims: dict) -> tuple:
    """Correlated Gaussian rows with the frozen mean and the inverse of their covariance (fixed seed)."""
    from ._mahalanobis_density_fe import _crit_np_dtype

    rng = np.random.default_rng(0)
    X = rng.standard_normal((int(dims["n_samples"]), _SWEEP_COLS)) @ rng.standard_normal((_SWEEP_COLS, _SWEEP_COLS))
    mu = X.mean(axis=0)
    return X.astype(_crit_np_dtype()), mu, np.linalg.inv(np.cov(X, rowvar=False))


_SPEC, _auto = column_entry(__name__, "mahalanobis_scores_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-5, atol=1e-6, salt=2)


def mahalanobis_scores_auto(X_cols: np.ndarray, mu: np.ndarray, sigma_inv: np.ndarray) -> np.ndarray:
    """``(n,)`` Mahalanobis distances of the rows from the frozen ``mu`` / ``sigma_inv`` on the side the cache picks for ``n``, at the policy dtype."""
    if np.ndim(X_cols) != 2 or not np.size(X_cols):
        return _host(X_cols, mu, sigma_inv)  # type: ignore[no-any-return]
    return np.asarray(_auto(X_cols, mu, sigma_inv))


__all__ = ["_SPEC", "_SWEEP_ROWS", "mahalanobis_scores_auto"]
