"""Kernel-tuning entry of the Chao-Shen mutual information of a joint count table (``_chao_shen._joint_chao_shen_mi_njit``): host njit against the fused device twin, swept in every
placement. The key is the row count of the table; ``_chao_shen`` calls it through ``chao_shen_mi_auto``."""

from __future__ import annotations

import numpy as np

from ._chao_shen_twin_gpu import chao_shen_mi_dev as _dev_fn
from ._ktc_entry import column_entry

_SWEEP_ROWS = [64, 512, 4096]
_SWEEP_COLS = 16


def _host(joint):
    """The host Chao-Shen MI (nats) of the table as a 1-element array."""
    from ._chao_shen import _joint_chao_shen_mi_njit

    return np.asarray([_joint_chao_shen_mi_njit(np.ascontiguousarray(joint, dtype=np.int64))])


def _dev(joint):
    """The device Chao-Shen MI (nats) as a 1-element array, None without a device."""
    out = _dev_fn(joint)
    return None if out is None else np.asarray([out])


def _sweep_inputs(dims: dict) -> tuple:
    """A ``(rows, 16)`` table of sparse Poisson counts (fixed seed)."""
    rng = np.random.default_rng(0)
    return (rng.poisson(1.5, size=(int(dims["n_samples"]), _SWEEP_COLS)).astype(np.int64),)


_SPEC, _auto = column_entry(__name__, "chao_shen_mi_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12)


def chao_shen_mi_auto(joint: np.ndarray) -> float:
    """Chao-Shen MI (nats) of a ``(K_x, K_y)`` joint count table on the side the cache picks for ``K_x``."""
    if np.ndim(joint) != 2 or not np.size(joint):
        return 0.0
    return float(_auto(joint)[0])


__all__ = ["_SPEC", "_SWEEP_ROWS", "chao_shen_mi_auto"]
