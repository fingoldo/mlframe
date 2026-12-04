"""Family-wise (maxT) significance floor for the empty-support fallback rescue.

The rescue scans several raw candidates and accepts the ones that sit above their permutation null. Testing each candidate at alpha on its
own lets the chance of at least one noise column passing grow with the number of candidates scanned. This module instead builds the null
distribution of the MAXIMUM plug-in MI over the whole scanned set under label permutations, and accepts a candidate only when its observed
MI exceeds the (1 - alpha) quantile of that maximum. The family-wise error rate is then alpha regardless of how many candidates are scanned.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numba import njit, prange

from .._mdlp_honest_bycol_njit import seeded_permutation
from .._parity_fe import _mi_codes_njit

FALLBACK_MAXT_PERMUTATIONS = 999
FAMILY_ALPHA = 0.01
#: Permutations of the second test of the kept column, and the level it must reach for the fit to count as informative (the first test, at FAMILY_ALPHA on 999 permutations, only opens it).
FALLBACK_CONFIRM_PERMUTATIONS = 9999
CONFIRMED_ALPHA = 0.0005


def fallback_maxt_floor(
    data: np.ndarray,
    nbins: np.ndarray,
    target_col: int,
    cols_idx: Sequence[int],
    alpha: float,
    n_perm: int = FALLBACK_MAXT_PERMUTATIONS,
    seed: int = 0,
    honest_codes_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Observed plug-in MI of each candidate column and the family-wise threshold over the set.

    ``data`` holds integer codes (one column per feature plus the target), ``nbins`` the number of codes per column, and ``cols_idx`` the
    column indices of the candidates. Returns ``(observed, null_max)``: ``observed[j]`` is the MI of ``cols_idx[j]`` with the target, and
    ``null_max`` holds the maximum MI over all candidates for each of the ``n_perm`` label permutations; the decision is the exact test in
    ``_family_maxt_gate.exact_pvalue_pass``. ``alpha`` is kept for signature compatibility and is applied by the caller.
    """
    y = np.ascontiguousarray(data[:, target_col], dtype=np.int64)
    n_y = int(nbins[target_col])
    cand = [np.ascontiguousarray(data[:, c], dtype=np.int64) for c in cols_idx]
    n_x = [int(nbins[c]) for c in cols_idx]
    # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    observed = np.array([_mi_codes_njit(cand[j], n_x[j], y, n_y) for j in range(len(cand))], dtype=np.float64)
    spec = getattr(honest_codes_fn, "spec", None) if honest_codes_fn is not None else None
    if spec is not None:
        # Plain 'mdlp': the numba honest chain re-bins every column on each permuted target (prange over permutations), the same null the
        # categorise-per-permutation loop below builds, with the same permutation sequence for a given seed.
        from .._honest_mdlp_null import honest_plain_null_maxima

        null_max = honest_plain_null_maxima(spec, data, nbins, target_col, list(cols_idx), int(n_perm), seed)
        return observed, null_max
    rng = np.random.default_rng(seed)
    null_max = np.empty(int(n_perm), dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    if honest_codes_fn is not None:
        # Supervised binning: re-bin every column on each permuted RAW target (the production categorisation), so the null keeps the
        # selection bias of the cut points that the observed codes carry.
        base_seed = int(rng.integers(0, 2**31 - 1))  # the stream of the batched null (``permuted_labels_seeded``)
        for b in range(int(n_perm)):
            row_perm = seeded_permutation(y.shape[0], base_seed + b)
            codes_p, nb_p = honest_codes_fn(row_perm)
            yp = np.ascontiguousarray(y[row_perm])
            n_yp = int(yp.max()) + 1
            null_max[b] = max([0.0] + [_mi_codes_njit(np.ascontiguousarray(np.asarray(codes_p[:, c]).astype(np.int64)), int(nb_p[c]), yp, n_yp) for c in cols_idx if c < codes_p.shape[1]])
        return observed, null_max
    if not cand:
        null_max[:] = 0.0
        return observed, null_max
    base_seed = int(rng.integers(0, 2**31 - 1))
    from ._fallback_maxt_ktc import plain_null_maxima_auto

    null_max = plain_null_maxima_auto(np.stack(cand), np.asarray(n_x, dtype=np.int64), y, n_y, base_seed, int(n_perm))
    return observed, null_max


@njit(parallel=True, cache=True, nogil=True)
def _plain_null_maxima(cand: np.ndarray, n_x: np.ndarray, y: np.ndarray, n_y: int, base_seed: int, n_perm: int) -> np.ndarray:
    """Maximum plug-in MI over the rows of ``cand`` (k, n) for each of ``n_perm`` label permutations, permutation ``b`` being ``seeded_permutation(n, base_seed + b)``
    (one prange over permutations: 999 permutations of 5 columns at 10000 rows took 2.6 s as Python-level ``rng.permutation`` calls)."""
    n = y.shape[0]
    out = np.zeros(n_perm, dtype=np.float64)  # Intentional float64: statistic vector, exact permutation ties
    for b in prange(n_perm):
        perm = seeded_permutation(n, base_seed + b)
        yp = np.empty(n, dtype=np.int64)
        for i in range(n):
            yp[i] = y[perm[i]]
        best = 0.0
        for j in range(cand.shape[0]):
            v = _mi_codes_njit(cand[j], n_x[j], yp, n_y)
            if v > best:
                best = v
        out[b] = best
    return out


__all__ = ["CONFIRMED_ALPHA", "FALLBACK_CONFIRM_PERMUTATIONS", "FALLBACK_MAXT_PERMUTATIONS", "fallback_maxt_floor"]
