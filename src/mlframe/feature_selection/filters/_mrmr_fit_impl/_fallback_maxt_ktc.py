"""Kernel-tuning entry of ``_fallback_maxt._plain_null_maxima`` (per-permutation maximum plug-in MI over candidate code rows): host njit against the device twin, swept in
every placement. The target codes lead the operands, so the key is the row count; a call whose permutation matrix would exceed ``_PERM_BYTES_MAX`` stays on the host.
"""

from __future__ import annotations

import numpy as np

from .._ktc_entry import column_entry
from ._fallback_maxt import _plain_null_maxima as _host_fn
from ._fallback_maxt_twin_gpu import plain_null_maxima_dev as _dev_fn
import logging

logger = logging.getLogger(__name__)

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 400_000]
_SWEEP_CANDIDATES = 8
_SWEEP_PERMUTATIONS = 16
_SWEEP_BINS = 6
#: Bytes of the int32 permutation matrix the device path may stage (one row per permutation).
_PERM_BYTES_MAX = 1 << 30


def _host(y, cand, n_x, n_y, base_seed, n_perm) -> np.ndarray:
    """The host per-permutation maxima."""
    return _host_fn(  # type: ignore[no-any-return]
        np.ascontiguousarray(cand, dtype=np.int64),
        np.ascontiguousarray(n_x, dtype=np.int64).reshape(-1),
        np.ascontiguousarray(y, dtype=np.int64),
        int(n_y),
        int(base_seed),
        int(n_perm),
    )


def _dev(y, cand, n_x, n_y, base_seed, n_perm):
    """The device per-permutation maxima (None without a usable device or when the joint table exceeds a block's shared memory)."""
    try:
        return _dev_fn(cand, n_x, y, int(n_y), int(base_seed), int(n_perm))
    except (ValueError, ImportError) as exc:
        logger.debug("_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def _sweep_inputs(dims: dict) -> tuple:
    """Candidate code rows that depend on the target to different degrees, the bin counts and the permutation seed (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    y = rng.integers(0, 3, n).astype(np.int64)
    noise = rng.integers(0, _SWEEP_BINS, (_SWEEP_CANDIDATES, n))
    shift = np.linspace(0.0, 2.0, _SWEEP_CANDIDATES)[:, None]
    cand = np.where(rng.random((_SWEEP_CANDIDATES, n)) < shift / 2.0, y[None, :] * 2, noise).astype(np.int64)
    return y, cand, np.full(_SWEEP_CANDIDATES, _SWEEP_BINS, dtype=np.int64), 3, 12345, _SWEEP_PERMUTATIONS


_SPEC, _auto = column_entry(__name__, "plain_null_maxima_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def plain_null_maxima_auto(cand: np.ndarray, n_x: np.ndarray, y: np.ndarray, n_y: int, base_seed: int, n_perm: int) -> np.ndarray:
    """Per-permutation maxima of the plug-in MI over the rows of ``cand`` on the side the cache picks for the row count."""
    if int(n_perm) * int(y.shape[0]) * 4 > _PERM_BYTES_MAX:
        return _host(y, cand, n_x, n_y, base_seed, n_perm)
    return np.asarray(_auto(y, cand, n_x, n_y, base_seed, n_perm))


__all__ = ["_SPEC", "_SWEEP_ROWS", "plain_null_maxima_auto"]
