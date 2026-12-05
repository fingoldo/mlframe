"""Kernel-tuning entry of ``_fe_interaction_prerank._abs_col_corr`` (``|Pearson corr|`` of every column of a matrix against a vector): host numpy against the device twin, swept in
every placement. The key is the row count; the single-precision flag 1 selects the float working type of the twin."""

from __future__ import annotations

import numpy as np

from ._fe_interaction_prerank import _abs_col_corr as _host_fn
from ._fe_interaction_prerank_twin_gpu import abs_col_corr_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 500_000]
_SWEEP_COLS = 32


def _host(M, v, single) -> np.ndarray:
    """The host ``|corr|`` of every column of ``M`` against ``v``."""
    return np.asarray(_host_fn(np.asarray(M), np.asarray(v)))


def _dev(M, v, single):
    """The device ``|corr|`` of every column (None without a usable device)."""
    return _dev_fn(M, v, "float" if int(single) == 1 else "double")


def _sweep_inputs(dims: dict) -> tuple:
    """``(n, 32)`` columns against a correlated vector, one constant column, and the single-precision flag 0 (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    M = rng.standard_normal((n, _SWEEP_COLS))
    v = M[:, 0] + rng.standard_normal(n)
    M[:, -1] = 1.0
    return M, v, 0


_SPEC, _auto = column_entry(__name__, "abs_col_corr_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-7, atol=1e-9, salt=1)


def abs_col_corr_auto(M: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``|corr|`` of every column of ``M`` against ``v`` on the side the cache picks for the row count."""
    return _auto(M, v, int(M.dtype.itemsize == 4 and v.dtype.itemsize == 4))  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "abs_col_corr_auto"]
