"""Kernel-tuning entry of ``_ordinal_pattern_fe.ordinal_pattern_ids`` (Bandt-Pompe permutation id of every row of an ``(n, K)`` block): njit host against the device twin, swept in
every placement. Both sides return the ``(n,)`` id vector in the criterion dtype; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._fe_usability_signal import _crit_np_dtype
from ._ktc_entry import column_entry
from ._ordinal_pattern_fe import ordinal_pattern_ids as _host_fn
from ._ordinal_pattern_fe_twin_gpu import ordinal_pattern_ids_gpu as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 10_000_000]
_SWEEP_K = 4


def _host(x_cols, tie_policy) -> np.ndarray:
    """The host ids."""
    return np.asarray(_host_fn(np.asarray(x_cols), tie_policy=str(tie_policy)))


def _dev(x_cols, tie_policy):
    """The device ids (None without a CUDA device or when ``K`` is above 16)."""
    return _dev_fn(x_cols, tie_policy=str(tie_policy))


def _sweep_inputs(dims: dict) -> tuple:
    """A tie-free continuous ``(n, K)`` block (fixed seed)."""
    rng = np.random.default_rng(0)
    return rng.standard_normal((int(dims["n_samples"]), _SWEEP_K)).astype(_crit_np_dtype()), "nan"


_SPEC, _auto = column_entry(__name__, "ordinal_pattern_ids_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=2)


def ordinal_pattern_ids_auto(x_cols: np.ndarray, tie_policy: str = "nan") -> np.ndarray:
    """The row-wise permutation ids of an ``(n, K)`` block on the side the cache picks for the row count."""
    return _auto(x_cols, tie_policy)  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "ordinal_pattern_ids_auto"]
