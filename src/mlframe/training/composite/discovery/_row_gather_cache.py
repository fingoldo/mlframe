"""One shared row gather per ``(matrix, row mask)`` for the y-scale screen's fallback population.

When a transform's fitted domain excludes some finite-y rows, ``_build_yscale_population`` scores every finite-y row and gathers
``x[finite_y]`` for it. That gather was a fresh array on every call -- per spec, per seed, per pass -- and the shared-fold LightGBM
cache keys its datasets on the matrix *object* (``_lgb_shared_fold``), so two specs on the same base with the same finite-y rows
(``y-linres`` and ``y-linresCbrt`` on one grouped-causal base, say) could never share a fold dataset: each re-binned the same rows.
Returning the same gathered object for the same ``(matrix, mask)`` lets them hit. The gather is read-only, since callers share it.
"""

from __future__ import annotations

import hashlib
from typing import cast

import numpy as np

from ._matrix_keyed_cache import MatrixKeyedCache

_MAX_ENTRIES = 8
"""Gathers kept across all bases; an entry also dies with its source matrix (the per-base matrices are LRU-bounded upstream)."""

_CACHE = MatrixKeyedCache(_MAX_ENTRIES)


def gathered_rows(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``x[mask]`` as a read-only array, the same object for every call with this ``x`` object and these mask contents."""
    mask_bool = np.ascontiguousarray(mask, dtype=bool)
    key = (id(x), x.shape, hashlib.blake2b(mask_bool.view(np.uint8).data, digest_size=16).digest())
    hit = _CACHE.get(key, x)
    if hit is not None:
        return cast(np.ndarray, hit)
    out: np.ndarray = np.asarray(x[mask_bool])
    out.flags.writeable = False
    _CACHE.put(key, x, out)
    return out


def prune_dead() -> None:
    """Drop the gathers whose source matrix has been freed."""
    _CACHE.prune_dead()


__all__ = ["gathered_rows", "prune_dead"]
