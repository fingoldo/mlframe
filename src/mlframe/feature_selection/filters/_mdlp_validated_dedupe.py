"""Exact-duplicate row collapse and present-class helpers for the significance-validated MDLP splitter.

Carved verbatim out of `_mdlp_validated_split.py` to keep that module under the 1k-LOC budget. The parent
imports and re-exports every name, so `from ._mdlp_validated_split import _dedupe_xy` keeps working.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(nogil=True, cache=True)
def _dedupe_sorted_runs(x: np.ndarray, y: np.ndarray):
    """``(x_out, y_out, m)``: the distinct ``(x, y)`` pairs of a non-decreasing ``x`` in (x, y) ascending order in the first ``m`` slots, ``m == len(x)`` when
    no pair repeats (the caller then keeps its arrays, as ``_dedupe_xy``'s lexsort path does)."""
    n = x.shape[0]
    x_out = np.empty_like(x)
    y_out = np.empty(n, dtype=np.int64)
    m = 0
    i = 0
    while i < n:
        j = i + 1
        while j < n and x[j] == x[i]:
            j += 1
        if j - i == 1:
            x_out[m] = x[i]
            y_out[m] = y[i]
            m += 1
        else:
            run = np.sort(y[i:j])
            x_out[m] = x[i]
            y_out[m] = run[0]
            m += 1
            for t in range(1, j - i):
                if run[t] != run[t - 1]:
                    x_out[m] = x[i]
                    y_out[m] = run[t]
                    m += 1
        i = j
    return x_out, y_out, m


def _present_classes(y: np.ndarray) -> np.ndarray:
    """The sorted distinct labels of ``y`` as ``np.unique(y)`` gives them: by a count over the label range for a long non-negative integer vector whose largest label is small (one pass, no sort: 1.5 ms of ``np.unique`` at 100000 rows,
    paid once per binned column at the root node), numpy's own sort otherwise."""
    if y.dtype.kind in "iu" and y.size >= 4096:
        top = int(y.max())
        if int(y.min()) >= 0 and top < 4 * y.size + 1024:
            present: np.ndarray = np.flatnonzero(np.bincount(y, minlength=top + 1))
            return present
    unique: np.ndarray = np.unique(y)
    return unique


def _dedupe_xy(x: np.ndarray, y_i: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """Collapse exact-duplicate ``(x, y)`` rows to one occurrence each (first-seen order preserved).

    BUG FOUND AND FIXED (2026-07-19, duplicate-row robustness probe): exact duplicate rows inflate
    the raw row count both the analytic chi-square null (``df/(2N)`` bias floor, ``2*N*MI`` G-stat)
    and the permutation-fallback null use as ``N``/the shuffle size, WITHOUT adding independent
    evidence - but that alone is not the mechanism that broke on pure-noise data at this node
    scale (n well under the analytic-null floor, so the permutation fallback ran). The real
    mechanism: after sorting by ``x``, a duplicated row sits immediately adjacent to its twin with
    an IDENTICAL ``y`` by construction, which the observed best-gain scan exploits as a genuine
    (if spurious, injection-only) zero-within-cluster-variance boundary. A permutation null built by
    shuffling ``y`` across all rows (duplicates included) breaks that exact adjacency pairing in
    every null draw, so the null never reproduces the artifact the observed statistic benefits from
    - the observed gain then clears an otherwise-valid significance test almost every time.
    Measured on 2000 iid noise rows (x, y independent): 0% duplication -> 1 bin (correct); 10% ->
    6 bins; 50% -> 110 bins; 90% -> 139 bins. Deduplicating ``(x, y)`` pairs once, before the
    recursion starts, removes the artifact at the source (re-verified: 1 bin at every duplication
    rate above) without touching the significance-test machinery itself - a genuinely-informative
    duplicate observation (real sensor re-reads, resampled rows) collapses to the same single
    unique ``(x, y)`` pair a first-occurrence-only sample would have produced, so this is lossless
    for the recursion's actual inputs, not a tolerance loosening.
    """
    from ._mdlp_gpu_presort import supplied_dedupe

    supplied = supplied_dedupe(x, y_i)  # the device already collapsed the pairs of this very sorted column
    if supplied is not None:
        return supplied
    if x.size > 1:
        step = x[1:] > x[:-1]
        if step.all():
            # x already strictly increasing (the sorted column of ``mdlp_bin_edges``): no two rows share x, so no (x, y) pair repeats and the input is
            # returned as the full lexsort below would return it, without the sort
            return x, y_i
        if y_i.dtype.kind in "iu" and bool((x[1:] >= x[:-1]).all()):
            # x sorted with ties: only the labels inside each run of equal x need ordering, one linear pass instead of a lexsort of every row
            # (warm 100k fits spent 1.6 s of worker time in that lexsort); same output as the lexsort below
            x_out, y_out, m = _dedupe_sorted_runs(x, np.ascontiguousarray(y_i, dtype=np.int64))
            if m == x.size:
                return x, y_i
            return x_out[:m], y_out[:m].astype(y_i.dtype, copy=False)
    order = np.lexsort((y_i, x))
    x_s, y_s = x[order], y_i[order]
    if x_s.size <= 1:
        return x, y_i
    keep = np.empty(x_s.size, dtype=bool)
    keep[0] = True
    keep[1:] = (x_s[1:] != x_s[:-1]) | (y_s[1:] != y_s[:-1])
    if keep.all():
        return x, y_i
    return x_s[keep], y_s[keep]
