"""Kernel-tuning entry of ``_count_within_eps`` (the KSG marginal band counts): host sort and binary search against the device twin, swept in every placement.
The key is the row count."""

from __future__ import annotations

import numpy as np

from ._ksg import _count_within_eps_host as _host_fn
from ._ksg_count_within_eps_twin_gpu import count_within_eps_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [50_000, 500_000, 4_000_000]


def _sweep_inputs(dims: dict) -> tuple:
    """A standard-normal column and its per-point band half-widths (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    return rng.standard_normal(n), 0.05 + 0.05 * rng.random(n)


_SPEC, _auto = column_entry(__name__, "ksg_count_within_eps_backend", _host_fn, _dev_fn, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=2)


def count_within_eps_auto(arr_1d: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """``_count_within_eps`` on the side the cache picks for the row count."""
    a = np.asarray(arr_1d)
    if a.ndim != 1 or not a.size:
        return _host_fn(arr_1d, eps)
    return np.asarray(_auto(a, eps), dtype=np.int64)


__all__ = ["_SPEC", "_SWEEP_ROWS", "count_within_eps_auto"]
