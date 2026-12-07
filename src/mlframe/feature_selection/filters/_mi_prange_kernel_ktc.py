"""Kernel-tuning entry of the permutation test ``parallel_mi_prange`` (``(nfailed, npermutations)`` of the shuffled-label MI against the observed one): the host serial / parallel
njit dispatch against the device twin, swept in every placement. The key is the row count."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ._ktc_entry import column_entry
from ._mi_prange_kernel_twin_gpu import parallel_mi_prange_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_NPERM = 16
_SWEEP_BINS = 10


def _host(classes_x, freqs_x, classes_y, freqs_y, npermutations=_SWEEP_NPERM, original_mi=0.0, base_seed=42, dtype=None, use_su=False, use_mm=False, use_cs=False):
    """``[nfailed, nchecked]`` from the host serial / parallel dispatch of the cache."""
    from ._mi_prange_kernel import _mi_prange_host_dispatch

    nfailed, nchecked = _mi_prange_host_dispatch(
        classes_x, freqs_x, classes_y, freqs_y, int(npermutations), float(original_mi), np.uint64(int(base_seed)), np.int32 if dtype is None else dtype, bool(use_su), bool(use_mm), bool(use_cs)
    )
    return np.asarray([nfailed, nchecked], dtype=np.int64)


def _dev(classes_x, freqs_x, classes_y, freqs_y, npermutations=_SWEEP_NPERM, original_mi=0.0, base_seed=42, dtype=None, use_su=False, use_mm=False, use_cs=False):
    """``[nfailed, nchecked]`` from the device twin (None when the device cannot take the call)."""
    r = _dev_fn(classes_x, freqs_x, classes_y, freqs_y, int(npermutations), float(original_mi), int(base_seed), bool(use_su), bool(use_mm), bool(use_cs))
    return None if r is None else np.asarray(r[:2], dtype=np.int64)


def _sweep_inputs(dims: dict) -> tuple:
    """A 10-bin feature, a binary target, their frequencies, the permutation count and an observed MI near the null mean (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    cx = rng.integers(0, _SWEEP_BINS, n).astype(np.int32)
    cy = rng.integers(0, 2, n).astype(np.int32)
    fx = np.bincount(cx, minlength=_SWEEP_BINS).astype(np.float64) / n  # Intentional float64: the device twin takes the marginals in double
    fy = np.bincount(cy, minlength=2).astype(np.float64) / n  # Intentional float64: the device twin takes the marginals in double
    return cx, fx, cy, fy, _SWEEP_NPERM, 0.5 * (_SWEEP_BINS - 1) / n, 42


_SPEC, _auto = column_entry(__name__, "mi_prange_permutation_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def mi_prange_auto(
    classes_x: np.ndarray, freqs_x: np.ndarray, classes_y: np.ndarray, freqs_y: Optional[np.ndarray], npermutations: int, original_mi: float, base_seed: np.uint64,
    dtype: type = np.int32, use_su: bool = False, use_mm: bool = False, use_cs: bool = False,
) -> tuple:
    """``(nfailed, nchecked)`` of the permutation test on the side the cache picks for the row count."""
    got = _auto(classes_x, freqs_x, classes_y, freqs_y, int(npermutations), float(original_mi), int(base_seed), dtype, bool(use_su), bool(use_mm), bool(use_cs))
    return int(got[0]), int(got[1])


__all__ = ["_SPEC", "_SWEEP_ROWS", "mi_prange_auto"]
