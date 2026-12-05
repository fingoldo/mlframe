"""Kernel-tuning entry of ``_periodic_fe.apply_modular`` (key: the row count): the njit residue / phase column against the fused device twin ``apply_modular_gpu``, swept in
every placement. The recipe replay and the parity append go through it."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._periodic_fe_twin_gpu import apply_modular_gpu as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 4_000_000]
_SWEEP_PERIOD = 24.0
_SWEEP_OP = "sin"


def _host(x, period=_SWEEP_PERIOD, op=_SWEEP_OP):
    """The host modular column of ``x``."""
    from ._periodic_fe import apply_modular

    return apply_modular(x, float(period), str(op))


def _dev(x, period=_SWEEP_PERIOD, op=_SWEEP_OP):
    """The device modular column of ``x`` (None without a device)."""
    return _dev_fn(x, float(period), str(op))


def _sweep_inputs(dims: dict) -> tuple:
    """Timestamp-sized values with a few non-finite cells, a period and an op (fixed seed)."""
    rng = np.random.default_rng(0)
    x = 1.6e9 + 1e6 * rng.standard_normal(int(dims["n_samples"]))
    x[::1009] = np.nan
    return x, _SWEEP_PERIOD, _SWEEP_OP


_SPEC, _auto = column_entry(__name__, "apply_modular_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-5, atol=1e-6, salt=2)


def apply_modular_auto(x: np.ndarray, period: float, op: str) -> np.ndarray:
    """``apply_modular(x, period, op)`` on the side the cache picks for the row count."""
    if np.ndim(x) != 1 or not np.size(x):
        return _host(x, period, op)  # type: ignore[no-any-return]
    return _auto(x, float(period), str(op))  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "apply_modular_auto"]
