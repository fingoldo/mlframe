"""Kernel-tuning entry of ``_cmi_strata_tables_njit._stratum_margins`` (per-stratum x-level and y-level counts): njit host against the device twin, swept in every placement. Both sides
return the ``(n_s, n_x + n_y)`` int64 array ``[row_m | col_m]``, split by the dispatcher; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._cmi_strata_tables_njit import _stratum_margins as _host_fn
from ._cmi_strata_tables_njit_twin_gpu import stratum_margins_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 4_000_000]
_SWEEP_NS = 64
_SWEEP_NX = 8
_SWEEP_NY = 4


def _host(x_codes, y_codes, s_codes, n_s, n_x, n_y) -> np.ndarray:
    """The host margins joined along the level axis."""
    row_m, col_m = _host_fn(np.asarray(x_codes), np.asarray(y_codes), np.asarray(s_codes), int(n_s), int(n_x), int(n_y))
    return np.hstack([row_m, col_m])


def _dev(x_codes, y_codes, s_codes, n_s, n_x, n_y):
    """The device margins joined along the level axis (None without a CUDA device)."""
    r = _dev_fn(x_codes, y_codes, s_codes, int(n_s), int(n_x), int(n_y))
    return None if r is None else np.hstack([np.asarray(r[0]), np.asarray(r[1])])


def _sweep_inputs(dims: dict) -> tuple:
    """Dense x, y and stratum codes and their level counts (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    x = rng.integers(0, _SWEEP_NX, n).astype(np.int32)
    y = rng.integers(0, _SWEEP_NY, n).astype(np.int32)
    s = rng.integers(0, _SWEEP_NS, n).astype(np.int32)
    return x, y, s, _SWEEP_NS, _SWEEP_NX, _SWEEP_NY


_SPEC, _auto = column_entry(__name__, "stratum_margins_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0, salt=1)


def stratum_margins_auto(x_codes: np.ndarray, y_codes: np.ndarray, s_codes: np.ndarray, n_s: int, n_x: int, n_y: int) -> "tuple[np.ndarray, np.ndarray]":
    """``(row_m, col_m)`` on the side the cache picks for the row count; the host function's argument order."""
    both = _auto(x_codes, y_codes, s_codes, int(n_s), int(n_x), int(n_y))
    return both[:, : int(n_x)], both[:, int(n_x) :]


__all__ = ["_SPEC", "_SWEEP_ROWS", "stratum_margins_auto"]
