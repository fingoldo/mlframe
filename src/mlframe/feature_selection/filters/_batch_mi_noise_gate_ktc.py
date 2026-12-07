"""Kernel-tuning entry of ``_batch_mi_noise_gate_kernels._gate_from_mi`` (zero the columns whose permuted MI reaches the original too often): host numba against the device twin,
swept in every placement. Both sides return the gated MI vector; the key is the column count."""

from __future__ import annotations


from typing import Any
import numpy as np

from ._batch_mi_noise_gate_kernels import _gate_from_mi
from ._numba_utils_fe_kernels import _gate_from_mi_njit
from ._batch_mi_noise_gate_kernels_twin_gpu import gate_from_mi_dev as _dev_fn
from ._ktc_entry import column_entry
from .info_theory.shared import reject_count

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [1_000, 10_000, 100_000]
_SWEEP_PERMS = 50
_SWEEP_MAX_FAILED = 3


def _host(original_mi, perm_mat, npermutations, max_failed) -> np.ndarray:
    """The host gated MI vector."""
    om = np.ascontiguousarray(original_mi, dtype=np.float64)  # Intentional float64: the MI statistic is compared at double precision
    pm = np.ascontiguousarray(perm_mat, dtype=np.float64)  # Intentional float64: the MI statistic is compared at double precision
    return _gate_from_mi_njit(om, pm, int(npermutations), int(max_failed))  # type: ignore[no-any-return]


def _dev(original_mi, perm_mat, npermutations, max_failed):
    """The device gated MI vector (None without a usable device)."""
    return _dev_fn(original_mi, perm_mat, int(npermutations), int(max_failed))


def _sweep_inputs(dims: dict) -> tuple:
    """Original MI per column (some zero) and a permuted MI matrix drawn from a similar range, with ties (fixed seed)."""
    rng = np.random.default_rng(0)
    k = int(dims["n_samples"])
    om = np.round(rng.random(k) * 0.1, 3)
    om[::7] = 0.0
    pm = np.round(rng.random((_SWEEP_PERMS, k)) * 0.1, 3)
    return om, pm, _SWEEP_PERMS, _SWEEP_MAX_FAILED


_SPEC, _auto = column_entry(__name__, "gate_from_mi_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=1)


def gate_from_mi_auto(original_mi: Any, perm_mis: Any, npermutations: int, min_nonzero_confidence: float) -> np.ndarray:
    """``_gate_from_mi`` with the reduction on the side the cache picks for the column count."""
    if npermutations <= 0:
        return _gate_from_mi(original_mi, perm_mis, npermutations, min_nonzero_confidence)
    max_failed = max(int(reject_count(npermutations, min_nonzero_confidence)), 1)
    om = np.ascontiguousarray(original_mi, dtype=np.float64)  # Intentional float64: the MI statistic is compared at double precision
    pm = np.ascontiguousarray(np.asarray(perm_mis, dtype=np.float64))  # Intentional float64: the MI statistic is compared at double precision
    return np.asarray(_auto(om, pm, int(npermutations), max_failed), dtype=np.float64)  # Intentional float64: the MI statistic is compared at double precision


__all__ = ["_SPEC", "_SWEEP_ROWS", "gate_from_mi_auto"]
