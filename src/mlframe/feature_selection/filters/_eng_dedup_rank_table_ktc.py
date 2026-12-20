"""Kernel-tuning entry of the dedup scan's |Spearman| table (``_eng_dedup_rank_table_gpu``): the host ranks and BLAS product against the device ranks and product, swept in
every placement. The sweep input is the batch as an ``(n, k)`` matrix (the row count is its first axis, the key); ``rank_abs_corr_table_auto`` takes the list of columns.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

from ._eng_dedup_rank_table_gpu import rank_abs_corr_table_dev, rank_abs_corr_table_host
from ._ktc_entry import column_entry

logger = logging.getLogger(__name__)

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [20_000, 100_000, 400_000]
_K = 48


def _sweep_inputs(dims: dict) -> tuple:
    """48 float32 columns with ties and near-duplicates (pairs of a base column and a monotone reshape of it), as an (n, 48) matrix (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    base = np.round(rng.standard_normal((n, _K // 2)), 2).astype(np.float32)
    return (np.ascontiguousarray(np.concatenate([base, np.tanh(base) + 1e-3 * rng.standard_normal(base.shape).astype(np.float32)], axis=1)),)


def _host(m):
    """The host table of the columns of ``m``."""
    m = np.asarray(m)
    return rank_abs_corr_table_host([np.ascontiguousarray(m[:, j]) for j in range(m.shape[1])])


def _dev(m):
    """The device table of the columns of ``m`` (None without a device)."""
    m = np.asarray(m)
    return rank_abs_corr_table_dev([np.ascontiguousarray(m[:, j]) for j in range(m.shape[1])])


# the product runs in the criterion dtype on both sides, so the two sides agree to the rounding of a float32 dot product of unit rows
_SPEC, _auto = column_entry(__name__, "eng_dedup_rank_table_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=1e-4)


def rank_abs_corr_table_auto(cols: Sequence[np.ndarray]) -> np.ndarray:
    """``(k, k)`` |Spearman rho| table of the fully finite columns on the side the cache picks for their row count; the host table when the device declines."""
    n = int(cols[0].shape[0])
    if _SPEC is not None:
        try:
            if str(_SPEC.choose(n_samples=n)) == "device":
                dev = rank_abs_corr_table_dev(list(cols))
                if dev is not None:
                    return dev
        except Exception as exc:  # a device fault: the host table answers
            logger.warning("device |Spearman| table failed (%s: %s); the host table answers", type(exc).__name__, exc)
    return rank_abs_corr_table_host(list(cols))


__all__ = ["_SPEC", "_SWEEP_ROWS", "rank_abs_corr_table_auto"]
