"""Kernel-tuning entry of ``_cat_kway_materialize._scatter_factorize_lookup`` (post-prune class ids scattered into the pre-prune joint-code lookup): njit host against the device twin,
swept in every placement. Both sides return the flat int64 lookup; the key is the row count of the code matrix."""

from __future__ import annotations

import numpy as np

from ._cat_kway_materialize import _scatter_factorize_lookup as _host_fn
from ._cat_kway_materialize_twin_gpu import scatter_factorize_lookup_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 4_000_000]
_SWEEP_NB = 12


def _host(factors_data, idx_a, idx_b, nbins_a, nbins_b, classes_pair_post) -> np.ndarray:
    """The host lookup."""
    return np.asarray(_host_fn(np.asarray(factors_data), int(idx_a), int(idx_b), int(nbins_a), int(nbins_b), np.asarray(classes_pair_post)))


def _dev(factors_data, idx_a, idx_b, nbins_a, nbins_b, classes_pair_post):
    """The device lookup (None without a CUDA device)."""
    r = _dev_fn(factors_data, int(idx_a), int(idx_b), int(nbins_a), int(nbins_b), classes_pair_post)
    return None if r is None else np.asarray(r)


def _sweep_inputs(dims: dict) -> tuple:
    """An ``(n, 4)`` int16 code matrix and the class id of each row, a function of its joint code (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    f = rng.integers(0, _SWEEP_NB, (n, 4)).astype(np.int16)
    cls = ((f[:, 1].astype(np.int64) + f[:, 2].astype(np.int64) * _SWEEP_NB) * 7) % 97
    return f, 1, 2, _SWEEP_NB, _SWEEP_NB, cls


_SPEC, _auto = column_entry(__name__, "scatter_factorize_lookup_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=1)


def scatter_factorize_lookup_auto(factors_data: np.ndarray, idx_a: int, idx_b: int, nbins_a: int, nbins_b: int, classes_pair_post: np.ndarray) -> np.ndarray:
    """The pre-prune joint-code lookup on the side the cache picks for the row count; the host function's argument order."""
    return _auto(factors_data, int(idx_a), int(idx_b), int(nbins_a), int(nbins_b), classes_pair_post)  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "scatter_factorize_lookup_auto"]
