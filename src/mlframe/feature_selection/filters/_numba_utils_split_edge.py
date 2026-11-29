"""The split value between two adjacent distinct sorted values, shared by the MDLP binning kernels of ``supervised_binning`` and ``_mdlp_validated_split``."""

from __future__ import annotations

from numba import njit


@njit(nogil=True, cache=True)
def _edge_between(lo: float, hi: float) -> float:
    """The split value between two adjacent distinct sorted values, ``lo < hi``: their midpoint, or ``lo`` when the midpoint rounds up to ``hi`` (adjacent floats). The rows are cut by ``x <= edge``, so an edge
    equal to ``hi`` would put the rows at ``hi`` on the left and could empty a side."""
    mid = 0.5 * (lo + hi)
    return lo if mid >= hi else mid
