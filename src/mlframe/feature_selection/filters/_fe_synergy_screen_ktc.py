"""Kernel-tuning entry of ``_fe_synergy_screen._combo_mm_mi_njit`` (Miller-Madow-corrected joint MI of code columns with the target): njit host against the device twin, swept in
every placement. Both sides return a one-element array; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._fe_synergy_screen import _combo_mm_mi_njit as _host_fn
from ._fe_synergy_screen_twin_gpu import combo_mm_mi_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_CARDS = (6, 5)
_SWEEP_KT = 4


def _host(combo_codes, cards, target, kt, n_cells) -> np.ndarray:
    """The host MM-corrected joint MI as a one-element array."""
    codes = np.ascontiguousarray(np.asarray(combo_codes), dtype=np.int64)
    return np.asarray([_host_fn(codes, np.asarray(cards, dtype=np.int64), np.ascontiguousarray(np.asarray(target), dtype=np.int64), int(kt), int(n_cells))])


def _dev(combo_codes, cards, target, kt, n_cells):
    """The device MM-corrected joint MI as a one-element array (None without CUDA)."""
    v = _dev_fn(combo_codes, cards, target, int(kt), int(n_cells))
    return None if v is None else np.asarray([v])


def _sweep_inputs(dims: dict) -> tuple:
    """Two dependent code columns and a target that depends on their sum (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    codes = np.column_stack([rng.integers(0, k, n) for k in _SWEEP_CARDS]).astype(np.int64)
    target = ((codes.sum(axis=1) + rng.integers(0, 3, n)) % _SWEEP_KT).astype(np.int64)
    return codes, np.asarray(_SWEEP_CARDS, dtype=np.int64), target, _SWEEP_KT, int(np.prod(_SWEEP_CARDS))


_SPEC, _auto = column_entry(__name__, "combo_mm_mi_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def combo_mm_mi_auto(combo_codes: np.ndarray, cards: np.ndarray, target: np.ndarray, kt: int, n_cells: int) -> float:
    """The MM-corrected joint MI of the code columns with the target on the side the cache picks for the row count."""
    return float(_auto(combo_codes, cards, target, kt, n_cells)[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "combo_mm_mi_auto"]
