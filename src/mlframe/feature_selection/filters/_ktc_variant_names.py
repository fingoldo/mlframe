"""Parsing of the chunk-geometry variant names of the kernel-tuning sweeps: ``r<rows>`` (a row-chunk height) and ``r<rows>_g<group>`` (a height and a column group).

The sweeps of ``_abs_corr_tiled_ktc``, ``_mrmr_degenerate_scan_ktc`` and ``_column_moments_fused_ktc`` name their device variants this way and their host twin ``host``.
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def variant_fields(choice: str, n_fields: int) -> Optional[tuple]:
    """The ``n_fields`` integers of a variant name, None for the host twin, a name with another number of fields or an unknown name."""
    if not choice.startswith("r"):
        return None
    parts = choice[1:].split("_g")
    if len(parts) != int(n_fields):
        return None
    try:
        return tuple(int(p) for p in parts)
    except ValueError as exc:
        logger.debug("unknown chunk-geometry variant %r (%s); the default geometry stands", choice, type(exc).__name__)
        return None


def variant_rows(choice: str) -> Optional[int]:
    """The chunk height of an ``r<rows>`` variant name, None otherwise."""
    got = variant_fields(choice, 1)
    return None if got is None else got[0]


def variant_rows_group(choice: str) -> Optional[tuple]:
    """``(rows, group)`` of an ``r<rows>_g<group>`` variant name, None otherwise."""
    return variant_fields(choice, 2)
