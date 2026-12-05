"""Kernel-tuning entry of the RBF Gram matrix of a ``(n, d)`` block (key: the row count): ``_renyi_alpha._rbf_gram`` against the fused device twin ``rbf_gram_gpu``,
swept in every placement. ``renyi_alpha_mi`` and ``renyi_alpha_cmi`` build their Gram matrices through it."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._renyi_alpha_twin_gpu import rbf_gram_gpu as _dev_fn

_SWEEP_ROWS = [256, 1024, 2048]
_SWEEP_COLS = 3


def _host(x, sigma=None):
    """The host Gram matrix of the block."""
    from ._renyi_alpha import _rbf_gram

    return _rbf_gram(x, sigma)


def _dev(x, sigma=None):
    """The device Gram matrix of the block (None without a device or memory)."""
    return _dev_fn(x, sigma)


def _sweep_inputs(dims: dict) -> tuple:
    """A ``(rows, 3)`` Gaussian block (fixed seed)."""
    rng = np.random.default_rng(0)
    return (rng.standard_normal((int(dims["n_samples"]), _SWEEP_COLS)),)


_SPEC, _auto = column_entry(__name__, "rbf_gram_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-8, atol=1e-10, salt=2)


def rbf_gram_auto(x: np.ndarray, sigma: "float | None" = None) -> np.ndarray:
    """``_rbf_gram(x, sigma)`` on the side the cache picks for the row count."""
    if np.ndim(x) == 0 or not np.size(x):
        return _host(x, sigma)  # type: ignore[no-any-return]
    return np.asarray(_auto(x, sigma), dtype=np.float64)  # Intentional float64: the Gram matrix feeds an entropy with a 1e-9 contract


__all__ = ["_SPEC", "_SWEEP_ROWS", "rbf_gram_auto"]
