"""The dense ``|Pearson|`` matrix the cluster-basis, diff-basis and meta-scorer families share (``cached_dense_finite_corr_matrix``), and the reads they make of it.

The fit-scoped memo keeps the matrix as :class:`CompactAbsCorr`: single-precision values plus the exact double-precision pairs at or above the caller's threshold
(``exact_above``), so the reads that decide something (the pairs at the threshold, their values, the largest off-diagonal value) give the double values of the
build. At 10000 columns the double matrix the memo held for the whole fit was 800 MB; the single one is 400 MB. The reads run over blocks of rows: the
upper-triangle index arrays and the double copy they replace were 1.25 GB of temporaries at 10000 columns, once per family."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

_PAIR_BLOCK_ROWS = 512
"""Rows of the matrix read together by the blocked reads: 40 MB of double at 10000 columns."""


def _dense_pairs(m: np.ndarray, threshold: float, below: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(i, j, c)`` of the upper-triangle entries of the square ``m`` with ``threshold <= c < below`` (finite), in row-major order, ``c`` widened to double."""
    p = int(m.shape[0])
    rows_i: list[np.ndarray] = []
    rows_j: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    cols = np.arange(p)[None, :]
    for i0 in range(0, p, _PAIR_BLOCK_ROWS):
        i1 = min(p, i0 + _PAIR_BLOCK_ROWS)
        blk = np.asarray(m[i0:i1], dtype=np.float64)  # Intentional float64: the threshold comparison of the former loop (float(abs_corr[i, j]))
        with np.errstate(invalid="ignore"):
            keep = (cols > np.arange(i0, i1)[:, None]) & np.isfinite(blk) & (blk >= threshold) & (blk < below)
        ii, jj = np.nonzero(keep)
        rows_i.append(ii + i0)
        rows_j.append(jj)
        vals.append(blk[ii, jj])
    if not vals:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)  # Intentional float64: pair values in double
    return np.concatenate(rows_i).astype(np.int64), np.concatenate(rows_j).astype(np.int64), np.concatenate(vals)


def _dense_offdiag_max(m: np.ndarray) -> Optional[float]:
    """The largest finite off-diagonal entry of the square ``m`` (``None`` when there is none), read in blocks of rows."""
    p = int(m.shape[0])
    best: Optional[float] = None
    for i0 in range(0, p, _PAIR_BLOCK_ROWS):
        i1 = min(p, i0 + _PAIR_BLOCK_ROWS)
        blk = np.array(m[i0:i1], dtype=np.float64)  # Intentional float64: the value is reported in double; a copy, the diagonal is masked in place
        blk[np.arange(i1 - i0), np.arange(i0, i1)] = np.nan
        fin = blk[np.isfinite(blk)]
        if fin.size:
            v = float(np.abs(fin).max())
            best = v if best is None else max(best, v)
    return best


class CompactAbsCorr:
    """A square ``|corr|`` matrix held as single-precision ``values`` plus the exact double pairs ``(exact_i, exact_j, exact_c)`` (upper triangle, row-major) of every
    entry at or above ``exact_above`` (none when ``exact_above`` is ``None``) and the double off-diagonal maximum ``top``. Indexing reads ``values``."""

    __slots__ = ("exact_above", "exact_c", "exact_i", "exact_j", "top", "values")

    def __init__(self, full: np.ndarray, exact_above: Optional[float]) -> None:
        full = np.asarray(full)
        self.exact_above = None if exact_above is None else float(exact_above)
        if self.exact_above is None or full.size == 0:
            self.exact_i = self.exact_j = np.zeros(0, dtype=np.int64)
            self.exact_c = np.zeros(0, dtype=np.float64)  # Intentional float64: exact pair values
        else:
            self.exact_i, self.exact_j, self.exact_c = _dense_pairs(full, self.exact_above, np.inf)
        fin = self.exact_c[np.isfinite(self.exact_c)]
        # the exact pairs hold every value at or above exact_above, so their largest is the matrix's; a matrix kept without a threshold (meta-scorer's, which reads
        # the maximum) has it read once here; a thresholded one without a pair above it (0.8 s at 10000 columns, read by no caller) gives its single-value maximum
        self.top: Optional[float] = float(fin.max()) if fin.size else (_dense_offdiag_max(full) if self.exact_above is None else None)
        self.values = full.astype(np.float32, copy=False)

    @property
    def shape(self) -> tuple[int, ...]:
        """The matrix shape."""
        return tuple(self.values.shape)

    @property
    def size(self) -> int:
        """The number of entries."""
        return int(self.values.size)

    @property
    def nbytes(self) -> int:
        """Bytes held (the single-precision values and the exact pairs)."""
        return int(self.values.nbytes + self.exact_i.nbytes + self.exact_j.nbytes + self.exact_c.nbytes)

    def __getitem__(self, key: Any) -> Any:
        return self.values[key]

    def pairs(self, threshold: float, below: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(i, j, c)`` with ``threshold <= c < below``: from the exact pairs when ``threshold`` is at or above ``exact_above``, else from the single values."""
        if self.exact_above is not None and float(threshold) >= self.exact_above:
            c = self.exact_c
            keep = np.isfinite(c) & (c >= threshold) & (c < below)
            return self.exact_i[keep], self.exact_j[keep], c[keep]
        return _dense_pairs(self.values, float(threshold), float(below))

    def offdiag_max(self) -> Optional[float]:
        """The largest finite off-diagonal value of the double matrix (``None`` when there is none); below ``exact_above`` of a thresholded matrix, its single-precision value."""
        if self.top is None and self.exact_above is not None:
            return _dense_offdiag_max(self.values)
        return self.top

    def submatrix(self, idx: Sequence[int]) -> np.ndarray:
        """The double ``|corr|`` among the rows and columns ``idx`` (in that order), the exact pairs written over the single values."""
        ix = np.asarray(idx, dtype=np.int64)
        sub = np.asarray(self.values[np.ix_(ix, ix)], dtype=np.float64)  # Intentional float64: the cluster ranking reads the values in double
        if self.exact_c.size and ix.size:
            pos = np.full(int(self.values.shape[0]), -1, dtype=np.int64)
            pos[ix] = np.arange(ix.size)
            a, b = pos[self.exact_i], pos[self.exact_j]
            both = (a >= 0) & (b >= 0)
            sub[a[both], b[both]] = self.exact_c[both]
            sub[b[both], a[both]] = self.exact_c[both]
        return sub


def abs_corr_pairs(abs_corr: Any, threshold: float, below: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(i, j, c)`` of the upper-triangle entries with ``threshold <= c < below`` in row-major order (the order of the former double loop), ``c`` in double."""
    if isinstance(abs_corr, CompactAbsCorr):
        return abs_corr.pairs(threshold, below)
    return _dense_pairs(np.asarray(abs_corr), float(threshold), float(below))


def abs_corr_offdiag_max(abs_corr: Any) -> Optional[float]:
    """The largest finite off-diagonal ``|value|`` (``None`` when there is none)."""
    if isinstance(abs_corr, CompactAbsCorr):
        return abs_corr.offdiag_max()
    return _dense_offdiag_max(np.asarray(abs_corr))


def abs_corr_submatrix(abs_corr: Any, idx: Sequence[int]) -> np.ndarray:
    """The double ``|corr|`` among the rows and columns ``idx``."""
    if isinstance(abs_corr, CompactAbsCorr):
        return abs_corr.submatrix(idx)
    ix = np.asarray(idx, dtype=np.int64)
    return np.asarray(np.asarray(abs_corr)[np.ix_(ix, ix)], dtype=np.float64)  # Intentional float64: the cluster ranking reads the values in double


__all__ = ["CompactAbsCorr", "abs_corr_offdiag_max", "abs_corr_pairs", "abs_corr_submatrix"]
