"""Pairwise / n-way MODULAR relationship detection FE (wired into MRMR, default ON behind ``fe_pairwise_modular_enable``).

Extends the single-column ``_periodic_fe`` (``x mod period`` on a fixed calendar ladder) to the
genuinely-uncovered case: a target that is a function of an INTEGER MODULUS of a COMBINATION of
columns - ``y = (a + b) mod m``, ``y = (a * b) mod m``, n-way parity ``y = (sum_i x_i) mod 2`` -
or a single column with a HIDDEN integer period not in the calendar ladder. Smooth bases (poly /
Fourier) need unboundedly many harmonics to fit a sawtooth residue, so they never clear the MI
floor; the exact residue ``c mod m`` recovers the signal in one column.

Design: CHEAP-FIRST / ESCALATE.

* CHEAP stage (``cheap_modular_scan``): for a small set of integer COMBINERS of the candidate
  columns (``a``, ``a+b``, ``a-b``, ``a*b``) and a COARSE modulus grid, compute binned MI of
  ``combiner mod k`` vs ``y``. A real modulus spikes MI at the true ``m`` (and its multiples);
  smooth / noise combiners stay flat. Cost is O(n * #combiners * #moduli), all integer arithmetic
  plus the existing binned-MI kernel.

* GATE (``_responded``): the best ``combiner mod k`` MI must beat BOTH a smooth-basis baseline MI
  (the raw combiner's own MI, which is what a poly/Fourier leg can at best recover) by a measured
  margin AND a permutation-null upper band (so noise never escalates).

* ESCALATE stage (``escalate_modulus``): only when the cheap stage responded, refine the modulus on
  a FINE integer grid around the coarse winner and emit the materialised ``combiner mod m`` column
  for the selector to pick. Pure arithmetic on X, no y at replay time -> leak-free.

Only integer-typed (or exactly-integer-valued float) columns are eligible - modular structure is an
integer-lattice property; quantising a continuous column would manufacture spurious periodicity.

Cost: ~99% of the scan is the shipped binned-MI kernel (``_mi`` -> ``_mi_classif_batch`` -> ``plugin_mi_classif_batch_dispatch``).
Two caller-side optimisations cut it 2.3-3.4x (bench ``_benchmarks/bench_pairwise_modular_cost`` before/after, both bit-identical
to the prior responded-set - verified across TP + control frames):

* BATCHED GRID (``_residue_grid_mi``): the per-modulus residue MIs (the dominant ~57% of calls) stack into ONE multi-column
  ``_mi_classif_batch`` call per effective-nbins group instead of one call per modulus. ``_mi_classif_batch`` already takes a
  ``(n, p)`` batch (per-column binning is independent), so this is pure caller batching - the kernel API is untouched and the
  per-column MI is byte-for-byte the same; only the per-call dispatch overhead is amortised.
* EARLY-REJECT NULL: the 12-permutation null (~40% of calls) is computed ONLY for combiners that already clear the baseline
  margin (``_MIN_MARGIN``). ``_responded`` needs BOTH margin AND null, so a margin-failing combiner can never respond -> its
  null is skipped (stored as +inf). Bit-identical to the prior responded-set by short-circuit, not an approximation; on a
  non-modular frame this drops the null for all 114 combiners.

A shared per-(n, class-counts, k) null (one null reused across combiners) was REJECTED: the null band depends on the residue
bin-count vector, which differs ~5e-4 in mean / ~3e-3 per-perm between combiners at the same k - selection-altering, so it
could flip a borderline ``residue_mi > null_hi`` decision. Kept the per-combiner null for the (few) combiners that reach it.

Generalisation audit (does this batching lever apply to OTHER FE families?): NULL RESULT. Every other MI-scoring FE family on the
default path already scores its engineered columns with ONE ``_mi_classif_batch(full_matrix, y)`` call - the orthogonal families
(univariate / triplet / quadruplet / cluster / diff / routing / cmim / jmim / total-correlation / adaptive-arity / adaptive-degree /
three-gate / pair-cross), the mi-greedy families, ``_extra_fe_families``, and the bootstrap / periodic scorers (which route through
``score_features_by_bootstrap_mi``, one batch call per replicate). The modular scan was the sole unbatched per-column MI loop on the
default path because it materialised ``c mod k`` per-modulus inside Python. The one remaining genuine per-column MI loop -
``_orth_auto_scorer_fe.select_best_scorer_per_column`` (per column x per bootstrap x per scorer) - is gated behind
``fe_hybrid_orth_auto_scorer_enable`` (default OFF) and interleaves plug-in MI with four per-column-native scorers (KSG / copula /
dCor / HSIC), so batching just the plug-in leg would fork the uniform scorer dispatch for an opt-in path with no default-path win.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from itertools import combinations
from math import comb
from typing import TYPE_CHECKING, Any, Optional, Sequence, cast

import numpy as np
from numba import njit, prange

from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

from ._integer_columns import eligible_integer_columns
from ._integer_columns import is_integer_col as _is_integer_col  # noqa: F401  (re-exported: shared.py and the lattice prototype import it from here)
from ._integer_columns import is_integer_like_col as _is_integer_like_col  # noqa: F401
from ._integer_columns import to_int64 as _to_int64
from ._y_encoding import encode_y_for_classif_mi

from mlframe.utils.log_throttle import log_throttle
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl
    from .engineered_recipes import EngineeredRecipe

logger = logging.getLogger(__name__)


def _is_cupy_ndarray(x) -> bool:
    """True iff ``x`` is a resident cupy ndarray - WITHOUT hard-importing cupy (no import when it is a host array).

    Used by ``_mi`` (and the conditional-gate / row-argmax scorers that thread a resident candidate handle) to
    take the resident-input branch instead of ``np.asarray`` (which raises on a cupy array). Returns False for
    any host array / when cupy is absent -> the exact host path runs."""
    if type(x).__module__.split(".", 1)[0] != "cupy":
        return False
    try:
        import cupy as cp
        return isinstance(x, cp.ndarray)
    except Exception as e:
        # fallback: without an importable cupy the array is treated as a host array, the only correct choice then.
        logger.debug("_is_cupy_ndarray: cupy import/isinstance check failed, treating as a host array: %s", e)
        return False

__all__ = [
    "ModularHit",
    "COARSE_MODULI",
    "cheap_modular_scan",
    "escalate_modulus",
    "detect_pairwise_modular",
    "PAIRWISE_MODULAR_PREFIX",
    "engineered_name_pairwise_modular",
    "apply_pairwise_modular",
    "build_pairwise_modular_recipe",
    "hybrid_pairwise_modular_fe_with_recipes",
]

PAIRWISE_MODULAR_PREFIX = "pmod"

# Coarse modulus ladder for the cheap stage: small primes (so a hidden PRIME period spikes - a
# prime m has no proper divisor in a composite-only grid, so it must be listed) + common composite /
# byte cycles. A composite true modulus that is a MULTIPLE of a grid entry still spikes (its divisors
# carry the signal); the escalate stage pins the exact m on a fine grid afterwards.
COARSE_MODULI: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 16, 17, 19, 23, 24, 32)

# Combiner op codes: how a pair (a, b) is folded into one integer column before taking the residue.
# "self" uses column a alone (single-column hidden period); the rest are the pair combiners.
_PAIR_OPS = ("sum", "diff", "prod")
# Rows the pair ranking scores on (see ``_select_pairs_by_residue_score``): enough to see a modular residue, bounded so the all-pairs pass stays cheap.
_PAIR_RANK_ROWS = 1000
# Triples ranked exhaustively up to this count (see ``_select_triples_by_residue_score``); above it a deterministic random sample of this size is ranked.
_TRIPLE_RANK_MAX = 250_000
# Default number of ranked triples that go to the exact scan (12 left most of the 1140 triples at the pipeline's 20-column ceiling unscanned).
_DEFAULT_MAX_TRIPLES = 100

# Gate floor shared by ``_responded`` and the cheap-scan early-reject: a combiner whose residue MI does not beat its own
# raw-combiner baseline by this margin can NEVER respond (``_responded`` requires margin AND null), so the expensive
# permutation null is skipped for it - bit-identical to ``responded`` by short-circuit, not an approximation.
_MIN_MARGIN = 0.02

# Absolute floor the residue MI must clear ABOVE the permutation-null upper band (not just `> null_hi`). The plug-in MI of a high-cardinality
# residue (large coarse modulus m -> ~m residue bins) is cardinality-inflated when y has few classes (a ~10-bin regression/quantized y); the
# z=3 null band then sits just below the inflated residue MI, so a smooth/noise combiner can squeak over by ~0.007 nats of pure chance. A true
# modular hit clears the null by >1 nat, so this absolute gap floor kills the over-fragmentation false positive while leaving real hits untouched.
_MIN_NULL_MARGIN = 0.05

def _mi(col: np.ndarray, y: np.ndarray, nbins: int = 12) -> float:
    """Binned MI of one column vs y, via the shipped classif-MI batch kernel.

    Routes the gate/operator-edge MI through the RANK resident binner under ``MLFRAME_FE_GPU_STRICT_RESIDENT``
    (default OFF -> byte-for-byte the prior path) so the STRICT gate MI byte-matches the CPU njit rank MI on
    tied operator outputs (the edge resident path would lower MI on the ~50%-tied gate_mask).

    RESIDENT-INPUT branch: a device-born caller may hand an ALREADY-RESIDENT cupy candidate column (e.g. the
    conditional-gate / row-argmax scorer, which uploads the scored candidate ONCE and reuses the resident handle
    across its marginal MI + the 12-perm null). Pass it straight to ``_mi_classif_batch`` - which accepts a
    resident cupy input (isinstance branch, no upload) - so the candidate float never re-crosses H2D at the
    :318 MI upload site. ``np.asarray`` on a cupy array would raise, so the resident branch MUST bypass it. Host
    columns take the exact prior ``np.asarray`` upload path -> byte-identical default."""
    from ._orthogonal_univariate_fe import _mi_classif_batch

    try:
        from ._gpu_strict_fe import fe_gpu_strict_resident_enabled
        _rb = fe_gpu_strict_resident_enabled()
    except Exception as e:
        log_throttle(logger, "gpu_strict.resident_probe", logging.WARNING, "the resident-GPU eligibility probe failed (%s), using the non-resident path", e)
        _rb = False
    if _is_cupy_ndarray(col):
        arr = col  # resident (n,) or (n,1) cupy -> _mi_classif_batch reshapes 1-D to a column itself
    else:
        arr = np.asarray(col, dtype=_crit_np_dtype()).reshape(-1, 1)
    return float(_mi_classif_batch(arr, encode_y_for_classif_mi(y), nbins=nbins, rank_binning=_rb)[0])

def _mi_many(cols: Sequence[Any], y: np.ndarray, nbins: int = 12, block: int = 32) -> "list[float]":
    """``[_mi(col, y, nbins) for col in cols]`` in blocks of ``block`` columns, one batched MI call (and one read) each: the batch kernel bins every column on its own, so the values are the single-column ones."""
    from ._orthogonal_univariate_fe import _mi_classif_batch

    if not cols:
        return []
    try:
        from ._gpu_strict_fe import fe_gpu_strict_resident_enabled

        rb = fe_gpu_strict_resident_enabled()
    except Exception as e:
        log_throttle(logger, "gpu_strict.resident_probe", logging.WARNING, "the resident-GPU eligibility probe failed (%s), using the non-resident path", e)
        rb = False
    yi = encode_y_for_classif_mi(y)
    out: "list[float]" = []
    for b0 in range(0, len(cols), block):
        chunk = list(cols[b0 : b0 + block])
        if all(_is_cupy_ndarray(c) for c in chunk):
            import cupy as cp

            mat = cp.stack([cp.asarray(c).ravel() for c in chunk], axis=1)
        else:
            mat = np.column_stack([np.asarray(c, dtype=_crit_np_dtype()).reshape(-1) for c in chunk])
        out.extend(float(v) for v in _mi_classif_batch(mat, yi, nbins=nbins, rank_binning=rb))
    return out


#: Host bytes of one block of columns scored together by :func:`_mi_columns`.
_MI_COLUMNS_BLOCK_BYTES = 256 * 1024 * 1024


def _mi_columns(X: Any, cols: Sequence[str], yi: np.ndarray, nbins: int = 12) -> dict:
    """``{column: _mi(X[column], yi)}`` for host columns, scored in blocks by one batched MI call each.

    The batch kernel bins every column on its own, so a column's value is the one its single-column call returns (equal bit for bit on the host and the STRICT-resident routes at
    4000, 30000 and 100000 rows); one call per column was 0.44 s for 100 columns at 30000 rows, the batch 0.10 s."""
    from ._fe_frame_device_store import register_matrix
    from ._fe_frame_ops import fe_stack_columns
    from ._orthogonal_univariate_fe import _mi_classif_batch

    cols = list(cols)
    if not cols:
        return {}
    try:
        from ._gpu_strict_fe import fe_gpu_strict_resident_enabled

        _rb = fe_gpu_strict_resident_enabled()
    except Exception as e:
        log_throttle(logger, "gpu_strict.resident_probe", logging.WARNING, "the resident-GPU eligibility probe failed (%s), using the non-resident path", e)
        _rb = False
    dt = _crit_np_dtype()
    y_enc = encode_y_for_classif_mi(yi)
    width = max(1, _MI_COLUMNS_BLOCK_BYTES // max(1, len(y_enc) * int(np.dtype(dt).itemsize)))
    out: dict = {}
    for start in range(0, len(cols), width):
        block = cols[start : start + width]
        mat = fe_stack_columns([np.asarray(X[c]) for c in block], dt)  # filled in row tiles
        register_matrix(mat, X, block)  # the frame store serves the block's device copy when it holds these columns
        for c, v in zip(block, _mi_classif_batch(mat, y_enc, nbins=nbins, rank_binning=_rb)):
            out[c] = float(v)
    return out


def _residue_grid_mi(c: np.ndarray, y: np.ndarray, mods: Sequence[int], nbins: int) -> np.ndarray:
    """MI of ``c mod k`` vs y for every k in ``mods``, in one batched kernel call per effective-nbins group.

    ``_residue_mi`` bins each residue at ``max(nbins, k)``; columns sharing the same effective nbins can be stacked into
    a single multi-column ``_mi_classif_batch`` call (bit-identical to per-column - same per-column binning math, only
    the per-call dispatch overhead is amortised). Moduli are grouped by ``max(nbins, k)`` so each group is one call."""
    from ._orthogonal_univariate_fe import _mi_classif_batch

    yi = encode_y_for_classif_mi(y)
    # SF2 :311 collapse: the per-group residue matrices are the DOMINANT modular :311 H2D (one
    # (n, |group|) cp.asarray per eff-nbins group at _orth_mi_backends:139). Build ``c mod k`` DEVICE-BORN from a
    # single resident combiner column (exact integer cupy ``%``) and score each group through the SAME
    # percentile-EDGE resident estimator the host grid uses (rank_binning stays False on the grid). None on cupy
    # failure / non-strict -> the EXACT host grid below (byte-identical default path untouched).
    from ._pairwise_modular_resident import residue_grid_mis_resident

    res = residue_grid_mis_resident(c, yi, mods, nbins=nbins)
    if res is not None:
        return res
    out = np.empty(len(mods), dtype=np.float64)  # Intentional float64: grid MI buffer; float32 truncates the residue MI the naive reference keeps exact
    groups: dict[int, list[int]] = {}
    for idx, k in enumerate(mods):
        groups.setdefault(max(nbins, int(k)), []).append(idx)
    for eff_nbins, idxs in groups.items():
        # Build the residue matrix as (|group|, n) with CONTIGUOUS row writes (each ``np.mod`` lands in a
        # contiguous row, no strided column copy), then pass the ``.T`` F-view to the batched MI kernel -
        # bit-identical to the (n, |group|) column-build (same float64 residues, same per-column binning) but
        # avoids the strided writes + the result->column double-copy (1.19x on the host residue-grid path).
        matT = np.empty((len(idxs), c.shape[0]), dtype=np.float64)  # Intentional float64: exact residues for the batched grid (bit-identity with naive)
        for j, idx in enumerate(idxs):
            matT[j] = np.mod(c, mods[idx])
        mis = _mi_classif_batch(matT.T, yi, nbins=eff_nbins)
        for j, idx in enumerate(idxs):
            out[idx] = float(mis[j])
    return out

@njit(cache=True, parallel=True, nogil=True)
def _residue_rank_scores(cols: np.ndarray, ia: np.ndarray, ib: np.ndarray, mods: np.ndarray, ycls: np.ndarray, n_cls: int) -> np.ndarray:
    """Plug-in MI of ``(a op b) mod k`` vs the class of y, best over the three pair operators and the moduli, for every pair ``(ia[q], ib[q])``.

    A discrete MI from the joint count of the residue and the class: the ranking only orders the candidates for the exact scan, so the plug-in
    value is enough. ``cols`` is the (p, n) int64 matrix of the subsampled integer columns, ``ycls`` the 0-based class codes.
    """
    n = ycls.shape[0]
    max_k = 1
    for k in mods:
        if k > max_k:
            max_k = k
    cy = np.zeros(n_cls)
    for t in range(n):
        cy[ycls[t]] += 1.0
    hy = 0.0
    for c in range(n_cls):
        if cy[c] > 0:
            pc = cy[c] / n
            hy -= pc * np.log(pc)
    scores = np.zeros(ia.shape[0])
    for q in prange(ia.shape[0]):  # pairs are independent: each iteration owns its count buffers
        a = ia[q]
        b = ib[q]
        joint = np.zeros(max_k * n_cls)
        marg = np.zeros(max_k)
        scores[q] = _residue_best_mi(cols, a, b, mods, ycls, n, n_cls, hy, joint, marg)
    return scores


@njit(cache=True, nogil=True)
def _residue_best_mi(cols, a, b, mods, ycls, n, n_cls, hy, joint, marg):
    """Best plug-in MI of ``(a op b) mod k`` vs the class over the three pair operators and every modulus in ``mods``.

    ``joint`` and ``marg`` are caller-owned scratch buffers, sized for the largest modulus, reset per (operator, modulus).
    """
    best = 0.0
    amax = 0.0
    bmax = 0.0
    for t in range(n):
        amax = max(amax, abs(float(cols[a, t])))
        bmax = max(bmax, abs(float(cols[b, t])))
    # a pair whose combined magnitude could leave int64 (Unix milliseconds times a count) is ranked by the residues of the operands: (a op b) mod k from (a mod k) op (b mod k), exact where the wrapped
    # product is not
    exact = amax * bmax >= 4.0e18 or amax + bmax >= 4.0e18
    for op in range(3):
        for mi in range(mods.shape[0]):
            k = mods[mi]
            joint[: k * n_cls] = 0.0
            marg[:k] = 0.0
            for t in range(n):
                if exact:
                    ra = cols[a, t] % k
                    rb = cols[b, t] % k
                else:
                    ra = cols[a, t]
                    rb = cols[b, t]
                if op == 0:
                    v = ra + rb
                elif op == 1:
                    v = ra - rb
                else:
                    v = ra * rb
                r = v % k
                if r < 0:
                    r += k
                joint[r * n_cls + ycls[t]] += 1.0
                marg[r] += 1.0
            hr = 0.0
            for r in range(k):
                if marg[r] > 0:
                    pr = marg[r] / n
                    hr -= pr * np.log(pr)
            hry = 0.0
            for j in range(k * n_cls):
                if joint[j] > 0:
                    pj = joint[j] / n
                    hry -= pj * np.log(pj)
            mi_val = hr + hy - hry
            if mi_val > best:
                best = mi_val
    return best


def _select_pairs_by_residue_score(cols: Sequence[str], arrs: dict, yi: np.ndarray, mods: Sequence[int], seed: int, budget: int) -> list[tuple[str, str]]:
    """The ``budget`` column pairs with the highest residue score, every pair scored.

    The pair budget used to keep the first pairs of the NAME-sorted columns, which all start with the first column, so a planted parity pair
    ``(x0 + x5) mod 3`` at p=200 was never scored (audit row 72b). Every pair is scored on at most ``_PAIR_RANK_ROWS`` rows (a deterministic
    subsample) by ``_residue_rank_scores``; the exact scan then runs on the top ``budget`` pairs only.
    """
    if budget <= 0 or len(cols) < 2:
        return []
    mat, ysub = _rank_subsample(cols, arrs, yi, seed)
    pairs = list(combinations(range(len(cols)), 2))
    ia = np.fromiter((a for a, _ in pairs), dtype=np.int64, count=len(pairs))
    ib = np.fromiter((b for _, b in pairs), dtype=np.int64, count=len(pairs))
    scores = _rank_scores(mat, ia, ib, None, mods, ysub)
    order = np.argsort(-scores, kind="stable")[:budget]  # equal scores keep the column order
    return [(cols[pairs[q][0]], cols[pairs[q][1]]) for q in order]


def _rank_scores(mat: np.ndarray, ia: np.ndarray, ib: np.ndarray, ic: Optional[np.ndarray], mods: Sequence[int], ysub: np.ndarray) -> np.ndarray:
    """Best plug-in residue MI per pair (``ic is None``, three operators) or triple (``sum3``), on the device when the kernel-tuning cache says so, else the njit kernels."""
    from ._pairwise_modular_rank_gpu import rank_backend_choice, residue_rank_scores_gpu

    mods_arr = np.asarray(mods, dtype=np.int64)
    n_cls = int(ysub.max()) + 1
    if rank_backend_choice(int(ia.shape[0]) * (3 if ic is None else 1), operands=(ia,)) == "gpu":
        out = residue_rank_scores_gpu(mat, ia, ib, ic, mods_arr, ysub, n_cls)
        if out is not None:
            return out
    if ic is None:
        return cast(np.ndarray, _residue_rank_scores(mat, ia, ib, mods_arr, ysub, n_cls))
    return cast(np.ndarray, _residue_rank_scores3(mat, ia, ib, ic, mods_arr, ysub, n_cls))


def _rank_subsample(cols: Sequence[str], arrs: dict, yi: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The (p, n_sub) int64 matrix of the integer columns and the 0-based class codes on at most ``_PAIR_RANK_ROWS`` deterministic rows."""
    n = int(yi.shape[0])
    if n > _PAIR_RANK_ROWS:
        idx = np.sort(np.random.default_rng(seed).choice(n, _PAIR_RANK_ROWS, replace=False))
    else:
        idx = np.arange(n)
    mat = np.stack([_to_int64(np.asarray(arrs[c])[idx]) for c in cols])
    ysub = np.asarray(yi)[idx].astype(np.int64)
    ysub -= ysub.min()
    return mat, ysub


@njit(cache=True, parallel=True, nogil=True)
def _residue_rank_scores3(cols: np.ndarray, ia: np.ndarray, ib: np.ndarray, ic: np.ndarray, mods: np.ndarray, ycls: np.ndarray, n_cls: int) -> np.ndarray:
    """Plug-in MI of ``(a + b + c) mod k`` vs the class of y, best over the moduli, for every triple ``(ia[q], ib[q], ic[q])``.

    The 3-way parity combiner no pair can reach (``_residue_rank_scores`` has the pair operators); same plug-in estimate and layout.
    """
    n = ycls.shape[0]
    max_k = 1
    for k in mods:
        if k > max_k:
            max_k = k
    cy = np.zeros(n_cls)
    for t in range(n):
        cy[ycls[t]] += 1.0
    hy = 0.0
    for c in range(n_cls):
        if cy[c] > 0:
            pc = cy[c] / n
            hy -= pc * np.log(pc)
    scores = np.zeros(ia.shape[0])
    for q in prange(ia.shape[0]):
        a = ia[q]
        b = ib[q]
        d = ic[q]
        joint = np.zeros(max_k * n_cls)
        marg = np.zeros(max_k)
        best = 0.0
        for mi in range(mods.shape[0]):
            k = mods[mi]
            joint[: k * n_cls] = 0.0
            marg[:k] = 0.0
            for t in range(n):
                r = (cols[a, t] + cols[b, t] + cols[d, t]) % k
                if r < 0:
                    r += k
                joint[r * n_cls + ycls[t]] += 1.0
                marg[r] += 1.0
            hr = 0.0
            for r in range(k):
                if marg[r] > 0:
                    pr = marg[r] / n
                    hr -= pr * np.log(pr)
            hry = 0.0
            for j in range(k * n_cls):
                if joint[j] > 0:
                    pj = joint[j] / n
                    hry -= pj * np.log(pj)
            mi_val = hr + hy - hry
            if mi_val > best:
                best = mi_val
        scores[q] = best
    return scores


def _select_triples_by_residue_score(
    cols: Sequence[str], arrs: dict, yi: np.ndarray, mods: Sequence[int], seed: int, budget: int
) -> list[tuple[str, str, str]]:
    """The ``budget`` column triples with the highest ``sum3`` residue score.

    Every triple is scored when ``C(p, 3) <= _TRIPLE_RANK_MAX`` (the MRMR pipeline enables triples only for p <= ``max_triple_cols``, 1140 triples at 20
    columns); a wider direct call ranks a deterministic random sample of ``_TRIPLE_RANK_MAX`` triples and says so, instead of cutting the name-ordered prefix.
    """
    p = len(cols)
    if budget <= 0 or p < 3:
        return []
    mat, ysub = _rank_subsample(cols, arrs, yi, seed)
    if comb(p, 3) <= _TRIPLE_RANK_MAX:
        triples = np.array(list(combinations(range(p), 3)), dtype=np.int64)
    else:
        log_throttle(
            logger,
            "modular_triple_rank_sampled",
            logging.WARNING,
            "modular scan: C(%d, 3) triples exceed the ranking cap %d; ranking a deterministic random sample of triples",
            p,
            _TRIPLE_RANK_MAX,
        )
        draw = np.sort(np.random.default_rng(seed).integers(0, p, size=(_TRIPLE_RANK_MAX * 2, 3)), axis=1)
        draw = draw[(draw[:, 0] < draw[:, 1]) & (draw[:, 1] < draw[:, 2])]
        triples = np.unique(draw, axis=0)[:_TRIPLE_RANK_MAX]
    scores = _rank_scores(mat, triples[:, 0], triples[:, 1], triples[:, 2], mods, ysub)
    order = np.argsort(-scores, kind="stable")[:budget]  # equal scores keep the enumeration order
    return [(cols[int(triples[q, 0])], cols[int(triples[q, 1])], cols[int(triples[q, 2])]) for q in order]


_INT64_SAFE_BOUND = 4.0e18  # below 2**62: sums and products of operands whose magnitudes stay under it cannot leave int64


def _combine_overflows(arrs: Sequence[np.ndarray], op: str) -> bool:
    """Whether combining ``arrs`` with ``op`` in int64 could wrap: the bound on the combined magnitude (a sum of the operand maxima, a product of two) reaches ``_INT64_SAFE_BOUND``."""
    if op == "self":
        return False
    peaks = [float(np.max(np.abs(_to_int64(a).astype(np.float64)))) if np.size(a) else 0.0 for a in arrs]  # Intentional float64: exact int64 magnitude, float32 cannot hold the largest integer keys
    if op == "prod":
        return peaks[0] * peaks[1] >= _INT64_SAFE_BOUND
    return sum(peaks) >= _INT64_SAFE_BOUND


def _combine_residue_exact(arrs: Sequence[np.ndarray], op: str, modulus: int) -> np.ndarray:
    """``(combiner of arrs) mod modulus`` from the residues of the operands (exact for any int64 operands, where the combiner itself may wrap); ``modulus`` is a small positive integer."""
    r = [np.mod(_to_int64(a), modulus) for a in arrs]
    if op == "self":
        return cast(np.ndarray, r[0])
    if op == "sum":
        return cast(np.ndarray, np.mod(r[0] + r[1], modulus))
    if op == "diff":
        return cast(np.ndarray, np.mod(r[0] - r[1], modulus))
    if op == "prod":
        return cast(np.ndarray, np.mod(r[0] * r[1], modulus))
    if op == "sum3":
        return cast(np.ndarray, np.mod(r[0] + r[1] + r[2], modulus))
    raise ValueError(f"unknown combiner op {op!r}")


def _combine(arrs: Sequence[np.ndarray], op: str) -> np.ndarray:
    """Fold one to three integer columns into a single combiner column."""
    ai = _to_int64(arrs[0])
    if op == "self":
        return ai
    bi = _to_int64(arrs[1])
    if op == "sum":
        return cast(np.ndarray, ai + bi)
    if op == "diff":
        return cast(np.ndarray, ai - bi)
    if op == "prod":
        return cast(np.ndarray, ai * bi)
    if op == "sum3":
        return cast(np.ndarray, ai + bi + _to_int64(arrs[2]))
    raise ValueError(f"unknown combiner op {op!r}")

def _residue_mi(c: np.ndarray, y: np.ndarray, k: int, nbins: int) -> float:
    """MI of ``c mod k`` vs y. For k <= nbins the residue is used as its own bin index (no rebin)."""
    eff = max(nbins, k)
    # SF2 :311 collapse: the escalate-stage residue single-column upload is built DEVICE-BORN from
    # the resident combiner column (exact integer ``c % k``) + scored through the SAME rank resident estimator
    # host ``_mi`` uses. None on cupy failure / non-strict -> the EXACT host ``_mi`` below (byte-identical).
    try:
        from ._gpu_strict_fe import fe_gpu_strict_resident_enabled
        _rb = fe_gpu_strict_resident_enabled()
    except Exception as e:
        log_throttle(logger, "gpu_strict.resident_probe", logging.WARNING, "the resident-GPU eligibility probe failed (%s), using the non-resident path", e)
        _rb = False
    from ._pairwise_modular_resident import combiner_mi_resident

    mi = combiner_mi_resident(c, y, nbins=eff, rank_binning=_rb, modulus=int(k))
    if mi is not None:
        return mi
    r = np.mod(c, k).astype(_crit_np_dtype())
    return _mi(r, y, nbins=eff)

@dataclass(frozen=True)
class ModularHit:
    """One cheap-scan candidate: a combiner over given columns, its best coarse modulus + MI."""

    op: str
    cols: tuple[str, ...]
    modulus: int
    residue_mi: float
    baseline_mi: float  # raw-combiner MI = the best a smooth basis could recover
    null_hi: float  # permutation-null upper band on residue MI
    # Optional: the exact combiner column cheap_modular_scan already built for this hit, so
    # escalate_modulus can reuse it instead of rebuilding via _combine. compare=False /
    # excluded from repr so a bare ndarray payload never breaks equality/hash on the scored fields.
    c_arr: "np.ndarray | None" = field(default=None, repr=False, compare=False)

    @property
    def margin_over_baseline(self) -> float:
        """How much the modular-residue MI exceeds the best raw-combiner (smooth-basis) baseline MI; positive means the modular form adds real information."""
        return self.residue_mi - self.baseline_mi

    @property
    def responded(self) -> bool:
        """Whether this hit clears both the baseline-margin and permutation-null gates (see ``_responded``)."""
        return _responded(self.residue_mi, self.baseline_mi, self.null_hi)

def _responded(residue_mi: float, baseline_mi: float, null_hi: float, min_margin: float = _MIN_MARGIN, null_margin: float = _MIN_NULL_MARGIN) -> bool:
    """Gate: the residue MI must clear BOTH the smooth-basis baseline (by ``min_margin``) AND the permutation-null upper band by an absolute
    ``null_margin`` (not just ``> null_hi`` - a high-cardinality residue's cardinality-inflated plug-in MI can sit ~0.007 nats above a z=3
    null on noise; a true hit clears it by >1 nat). ``min_margin`` is the measured separation floor between a true modular hit and the best
    non-modular combiner (see ``_benchmarks/bench_modular_period_detection``)."""
    return (residue_mi - baseline_mi) >= min_margin and residue_mi > (null_hi + null_margin)

def _perm_null_hi(c: np.ndarray, y: np.ndarray, k: int, nbins: int, n_perm: int = 12, seed: int = 0, z: float = 3.0) -> float:
    """Upper band (mean + z*std) of ``c mod k`` MI under y permutation - the noise reference the
    residue MI must clear. Cheap: n_perm small, the residue is computed once and only y is shuffled."""
    r = np.mod(c, k).astype(_crit_np_dtype())
    rng = np.random.default_rng(seed)
    yi = encode_y_for_classif_mi(y)
    eff_nbins = max(nbins, k)
    # SF2 :311 collapse: the per-perm residue MIs are the dominant single-column residue uploads at
    # _orth_mi_backends:311 (one (n,1) cp.asarray per perm). MI(r; y[perm]) == MI(r[inv_perm]; y) (joint-reindex
    # invariance), so the 12 per-perm MIs are the per-column MIs of a single (n, n_perm) matrix - scored in ONE
    # resident plug-in call against the resident y. SAME seeded permutations (bit-identical perms drawn HERE in
    # the exact loop order) + SAME (rank, under STRICT) resident estimator the host _mi uses -> byte-identical
    # per-perm MIs -> byte-identical null band. None on cupy failure / non-strict -> the EXACT host loop below.
    perms = [rng.permutation(yi.size) for _ in range(n_perm)]
    try:
        from ._gpu_strict_fe import fe_gpu_strict_resident_enabled
        _rb = fe_gpu_strict_resident_enabled()
    except Exception as e:
        log_throttle(logger, "gpu_strict.resident_probe", logging.WARNING, "the resident-GPU eligibility probe failed (%s), using the non-resident path", e)
        _rb = False
    from ._pairwise_modular_resident import perm_null_residue_mis_resident

    vals = perm_null_residue_mis_resident(r, yi, perms, eff_nbins=eff_nbins, rank_binning=_rb)
    if vals is None:
        # bench-attempt-rejected: batching these 12 MIs into one host call (stacking r[inv_perm_i], as the resident path does) is NOT
        # bit-identical here. The residues are heavily tied, and rank binning splits ties by row order: the loop keeps r in its original
        # order and permutes y, so r bins identically every time, while each re-ordered column bins its ties differently. Measured on
        # 5000-row residues (k=3/7, two seeds) the null band moved by up to 31%. See test_pairwise_modular_perm_null_host_batched.py.
        vals = np.empty(n_perm, dtype=_crit_np_dtype())
        for i in range(n_perm):
            vals[i] = _mi(r, yi[perms[i]], nbins=eff_nbins)
    vals = np.asarray(vals, dtype=_crit_np_dtype())
    return float(vals.mean() + z * vals.std())

def _resident_scan_enabled() -> bool:
    """Whether the modular scan scores its combiners on the resident-GPU path (strict-resident mode); ``False`` when the probe fails."""
    try:
        from ._gpu_strict_fe import fe_gpu_strict_resident_enabled

        return bool(fe_gpu_strict_resident_enabled())
    except Exception as e:
        log_throttle(logger, "gpu_strict.resident_probe", logging.WARNING, "the resident-GPU eligibility probe failed (%s), using the non-resident path", e)
        return False


def _collect_combiner_jobs(cols: Sequence[str], arrs: dict, yi: np.ndarray, mods: list, seed: int, max_pairs: int, max_triples: int) -> list:
    """The combiners of the modular sweep in the scan order, as ``(operator, operand names, combiner column)``: every column (``self``), the selected pairs (every pair operator) and the selected triples
    (``sum3``). They do not depend on the scan results, so they are collected first and scored together (a few launches for the whole sweep instead of 1 + (groups) per combiner: 45 combiners x 8 plug-in calls
    at 100000 rows). The optional-enrichment wall-clock budget stops the collection (self, pair and triple stages in order) once MRMR.fit's deadline passes; no-op without a budget."""
    from ._fe_deadline import fe_deadline_passed

    deadline_hit = fe_deadline_passed()
    jobs: list = []
    for c in cols:
        if deadline_hit:
            break
        jobs.append(("self", (c,), _combine([arrs[c]], "self")))
        deadline_hit = fe_deadline_passed()
    for a, b in _select_pairs_by_residue_score(cols, arrs, yi, mods, seed, max_pairs):
        if deadline_hit:
            break
        jobs.extend((op, (a, b), _combine([arrs[a], arrs[b]], op)) for op in _PAIR_OPS if not _combine_overflows([arrs[a], arrs[b]], op))  # a combiner that would wrap int64 is not scanned
        deadline_hit = fe_deadline_passed()
    for a, b, c in _select_triples_by_residue_score(cols, arrs, yi, mods, seed, max_triples):
        if deadline_hit:
            break
        if not _combine_overflows([arrs[a], arrs[b], arrs[c]], "sum3"):
            jobs.append(("sum3", (a, b, c), _combine([arrs[a], arrs[b], arrs[c]], "sum3")))
        deadline_hit = fe_deadline_passed()
    return jobs


def cheap_modular_scan(
    X: pd.DataFrame | pl.DataFrame,
    y: np.ndarray,
    cols: Optional[Sequence[str]] = None,
    *,
    moduli: Sequence[int] = COARSE_MODULI,
    max_pairs: int = 24,
    max_triples: int = _DEFAULT_MAX_TRIPLES,
    nbins: int = 12,
    seed: int = 0,
    _cols_prefiltered: bool = False,
) -> list[ModularHit]:
    """Cheap first-pass scan for modular structure over integer columns of X.

    For each integer column (``self`` op), each integer pair (``sum`` / ``diff`` / ``prod``) and a
    budgeted set of integer TRIPLES (``sum3`` - the n-way parity combiner ``(a+b+c) mod m``, which no
    pair can reach), take the residue at every coarse modulus, score MI vs y, and keep the best-modulus
    hit per combiner. The triple sweep is what makes 3-way parity ``y = (x0+x1+x2) mod 2`` detectable;
    pairwise parity of a 3-way target is independent of y, so the pair combiners stay at the null floor.
    Returns hits sorted by ``margin_over_baseline`` descending. A hit's ``.responded`` flag applies the
    measured gate. The permutation null is computed ONLY for the per-combiner best modulus (keeps the
    null cost off the inner grid loop)."""
    import pandas as pd  # noqa: F401  (X may be pandas or polars; we pull ndarrays)

    if cols is None:
        cols = eligible_integer_columns(X)
    elif not _cols_prefiltered:
        cols = eligible_integer_columns(X, cols)
    # else: caller (e.g. hybrid_pairwise_modular_fe_with_recipes) already ran this exact filter to
    # build ``cols`` - re-scanning it here was pure duplicate work.
    # Canonicalize eligible-column order so the budgeted pair/triple enumeration scans the same combinations regardless of caller column order (reversed-column invariance).
    cols = sorted(cols, key=lambda c: str(c))
    yi = encode_y_for_classif_mi(y)
    arrs = {c: np.asarray(X[c]) for c in cols}
    mods = [int(k) for k in moduli if int(k) >= 2]

    hits: list[ModularHit] = []

    _scan_rb = _resident_scan_enabled()
    from ._pairwise_modular_resident import combiner_mi_resident

    def _scan_one(op: str, cset: tuple[str, ...], c_arr: np.ndarray, base: "float | None" = None, grid: "np.ndarray | None" = None):
        """Score one candidate combiner column ``c_arr`` (from operator ``op`` over ``cset``): compute its raw-combiner baseline MI, then probe modular residues against it, recording any that clear the response gate."""
        # SF2 :311 collapse: the per-combiner baseline single-column upload (one (n,1) cp.asarray per
        # combiner at _orth_mi_backends:311) is built DEVICE-BORN from the resident combiner column + scored
        # through the SAME rank resident estimator host ``_mi`` uses. None -> the EXACT host ``_mi`` below.
        if base is None:
            base = combiner_mi_resident(c_arr, yi, nbins=nbins, rank_binning=_scan_rb, modulus=0)
        if base is None:
            base = _mi(c_arr.astype(_crit_np_dtype()), yi, nbins=nbins)
        if grid is None:
            grid = _residue_grid_mi(c_arr, yi, mods, nbins)
        best_i = int(np.argmax(grid))
        best_k, best_mi = mods[best_i], float(grid[best_i])
        # Early-reject: the permutation null only matters for combiners that already clear the baseline margin
        # (``_responded`` needs BOTH). A combiner below margin can never respond -> skip its 12-perm null. The null_hi
        # we store is +inf for those, which keeps ``responded`` False and is bit-identical to the full computation.
        if (best_mi - base) >= _MIN_MARGIN:
            null_hi = _perm_null_hi(c_arr, yi, best_k, nbins, seed=seed)
        else:
            null_hi = float("inf")
        hits.append(ModularHit(op, cset, best_k, best_mi, base, null_hi, c_arr))

    from ._fe_deadline import fe_deadline_passed

    from ._pairwise_modular_resident import combiner_bases_and_grids_resident

    jobs = _collect_combiner_jobs(cols, arrs, yi, mods, seed, max_pairs, max_triples)

    batched = combiner_bases_and_grids_resident([j[2] for j in jobs], yi, mods, nbins=nbins, rank_binning=_scan_rb) if len(jobs) >= 2 else None
    for i, (op, cset, c_arr) in enumerate(jobs):
        if i and fe_deadline_passed():
            break
        if batched is not None:
            bases, grids = batched
            _scan_one(op, cset, c_arr, None if bases is None else float(bases[i]), grids[i])
        else:
            _scan_one(op, cset, c_arr)

    # Canonical secondary key on (op, operand names) so near-ties don't break by enumeration (column) order.
    hits.sort(key=lambda h: (-h.margin_over_baseline, str(h.op), tuple(str(c) for c in h.cols)))
    return hits

# Standard deviations of the chi-square increment of the extra residue cells a larger modulus must gain (net of its bias) to replace a smaller one; one deviation let a multiple win by chance in about half the seeds.
_MODULUS_REFINE_Z = 3.0


def escalate_modulus(
    X: pd.DataFrame | pl.DataFrame,
    y: np.ndarray,
    hit: ModularHit,
    *,
    nbins: int = 12,
    span: int = 6,
) -> tuple[int, float, np.ndarray]:
    """Refine the modulus for a responded hit on a FINE integer grid around the coarse winner.

    Searches ``[max(2, k0 - span), k0 + span]`` plus the small-multiple ladder ``{2*k0, 3*k0}`` (a
    coarse divisor often spikes at a multiple of the true modulus) and the divisors of ``k0``; the winner is picked on the MI net of the table's bias, the smallest modulus within noise. Returns ``(best_m, best_mi,
    residue_column)``; the residue column is the materialised ``combiner mod best_m`` for the selector."""
    k0 = hit.modulus
    # Reuse the combiner column cheap_modular_scan already built for this hit when available (the
    # common path - detect_pairwise_modular / hybrid_pairwise_modular_fe_with_recipes always escalate
    # a hit cheap_modular_scan just produced); rebuild only for a standalone/bare ModularHit lacking it.
    c_arr = hit.c_arr
    if c_arr is None:
        arrs = [np.asarray(X[c]) for c in hit.cols]
        c_arr = _combine(arrs, hit.op)
    yi = encode_y_for_classif_mi(y)

    n_rows, n_classes = len(yi), int(np.unique(yi).size)
    best_m, best_mi = select_modulus(modulus_grid(k0, span), lambda m: _residue_mi(c_arr, yi, m, nbins), k0, n_rows, n_classes)
    residue = np.mod(c_arr, best_m).astype(_crit_np_dtype())
    return best_m, best_mi, residue


def modulus_grid(k0: int, span: int = 6) -> list[int]:
    """Ascending moduli :func:`escalate_modulus` searches around the coarse winner ``k0``: the window ``[k0 - span, k0 + span]``, the small multiples ``{2*k0, 3*k0}`` and the divisors of ``k0``."""
    grid = set(range(max(2, k0 - span), k0 + span + 1))
    grid.update({2 * k0, 3 * k0})
    grid.update(d for d in range(2, k0) if k0 % d == 0)  # the coarse winner can itself be a multiple of the true modulus (24 for 12): its divisors are candidates too
    return sorted(grid)


def select_modulus(grid: Sequence[int], mi_of: Any, k0: int, n_rows: int, n_classes: int) -> tuple[int, float]:
    """Pick the modulus from ``grid`` (ascending) whose residue MI, ``mi_of(m)``, is best net of the Miller-Madow bias; returns ``(best_m, best_mi)``.

    A multiple of the true modulus splits the same classes into more residues: its population MI is the same, its plug-in MI is higher by the Miller-Madow bias of the larger table,
    (m - 1)(Ky - 1) / (2 n), which is about 1e-3 nats at 2000 rows. Taking the largest plug-in MI therefore returned a multiple (14 or 21 for 7, 72 for 12) in most seeds. The moduli are compared on the MI
    net of that bias, ascending, and a larger one replaces the best only when it gains more than ``_MODULUS_REFINE_Z`` standard deviations of the chi-square increment its extra cells add.
    """
    best_m, best_mi, best_net = k0, -1.0, -np.inf
    for m in grid:
        mi = mi_of(m)
        net = mi - (m - 1) * (n_classes - 1) / (2.0 * n_rows)
        extra_cells = max(0, m - best_m) * max(1, n_classes - 1)
        if best_net == -np.inf or net > best_net + _MODULUS_REFINE_Z * np.sqrt(2.0 * extra_cells) / (2.0 * n_rows):
            best_mi, best_m, best_net = mi, m, net
    return best_m, best_mi

def detect_pairwise_modular(
    X: pd.DataFrame | pl.DataFrame,
    y: np.ndarray,
    cols: Optional[Sequence[str]] = None,
    *,
    moduli: Sequence[int] = COARSE_MODULI,
    top_k: int = 4,
    nbins: int = 12,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """End-to-end cheap-first + escalate. Returns the list of responded+refined hits (each a dict with
    the final modulus, MI, and the materialised residue column), capped at ``top_k``. Empty when
    nothing responds - a non-modular frame escalates nothing."""
    hits = cheap_modular_scan(X, y, cols, moduli=moduli, nbins=nbins, seed=seed)
    out = []
    for h in hits:
        if not h.responded:
            continue
        best_m, best_mi, residue = escalate_modulus(X, y, h, nbins=nbins)
        out.append(
            {
                "op": h.op, "cols": h.cols, "coarse_modulus": h.modulus,
                "modulus": best_m, "residue_mi": best_mi, "baseline_mi": h.baseline_mi,
                "margin": best_mi - h.baseline_mi, "residue": residue,
            }
        )
        if len(out) >= top_k:
            break
    return out

# Recipe plumbing: emit frozen EngineeredRecipe objects so the MRMR selector materialises, scores, selects, and replays
# the residue column at predict time identically. Replay is pure integer arithmetic on X (combine columns, take mod) -
# no y reference, so it is leak-free + deterministic + train/test exact, mirroring the single-column ``_periodic_fe`` path.

_RECIPE_VALID_OPS = ("self", "sum", "diff", "prod", "sum3")

def engineered_name_pairwise_modular(op: str, cols: Sequence[str], modulus: int) -> str:
    """Canonical engineered column name for one pairwise/n-way modular residue, e.g. ``pmod_sum__a__b__m7``.

    The op + source columns + modulus fully determine the residue, so the name round-trips through ``_parse`` back to a
    recipe. Source columns are joined with ``__`` (the codebase's source-link convention) and the modulus suffixed ``m{k}``."""
    if op not in _RECIPE_VALID_OPS:
        raise ValueError(f"pairwise-modular op must be one of {_RECIPE_VALID_OPS}; got {op!r}")
    joined = "__".join(str(c) for c in cols)
    return f"{PAIRWISE_MODULAR_PREFIX}_{op}__{joined}__m{int(modulus)}"

def apply_pairwise_modular(X: pd.DataFrame | pl.DataFrame, op: str, cols: Sequence[str], modulus: int) -> np.ndarray:
    """Replay one pairwise/n-way modular residue: combine the source columns via ``op`` then take ``mod modulus``.

    Pure integer arithmetic on the source columns - no y reference, no fitted state, so transform() is leak-free and
    train/test exact. Output float in ``[0, modulus)``; the residue is the materialised selector feature."""
    if op not in _RECIPE_VALID_OPS:
        raise ValueError(f"pairwise-modular op must be one of {_RECIPE_VALID_OPS}; got {op!r}")
    m = int(modulus)
    if m < 2:
        raise ValueError(f"pairwise-modular modulus must be >= 2; got {m!r}")
    arrs = [np.asarray(X[c]) for c in cols]
    # The fit-time eligibility scan guarantees finite integer-valued operands, but a drifted/test frame may
    # carry NaN/inf in a source column that was integer-valued on train. Casting those to int64 in _combine
    # silently yields INT64_MIN and np.mod turns it into a wrong, non-NaN residue in [0, m) - garbage that
    # downstream cannot tell from a genuine residue. NaN-out those rows: the residue is undefined where an
    # operand is not a finite integer. On clean data the mask is all-False (byte-identical to before).
    bad = np.zeros(arrs[0].shape[0], dtype=bool)
    for arr in arrs:
        bad |= ~np.isfinite(np.asarray(arr, dtype=_crit_np_dtype()))
    with np.errstate(invalid="ignore"):  # non-finite rows cast to INT64_MIN then get masked to NaN below
        if _combine_overflows(arrs, op):
            out = _combine_residue_exact(arrs, op, m).astype(_crit_np_dtype())  # the combiner itself would wrap int64: the residue of the operands is exact
        else:
            c_arr = _combine(arrs, op)
            out = np.mod(c_arr, m).astype(_crit_np_dtype())
    if bad.any():
        out[bad] = np.nan
    return np.asarray(out)

def build_pairwise_modular_recipe(*, name: str, op: str, cols: Sequence[str], modulus: int) -> EngineeredRecipe:
    """Frozen recipe for one pairwise/n-way modular residue. Replay is pure integer arithmetic on the source columns."""
    from .engineered_recipes import EngineeredRecipe

    if op not in _RECIPE_VALID_OPS:
        raise ValueError(f"pairwise-modular op must be one of {_RECIPE_VALID_OPS}; got {op!r}")
    m = int(modulus)
    if m < 2:
        raise ValueError(f"pairwise-modular modulus must be >= 2; got {m!r}")
    return EngineeredRecipe(
        name=name,
        kind="pairwise_modular",
        src_names=tuple(str(c) for c in cols),
        extra={"op": str(op), "modulus": m},
    )

@fe_timed("pairwise_modular")
def hybrid_pairwise_modular_fe_with_recipes(
    X: pd.DataFrame | pl.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    moduli: Sequence[int] = COARSE_MODULI,
    top_k: int = 4,
    nbins: int = 12,
    seed: int = 0,
    max_int_cols: int = 200,
    max_triple_cols: int = 20,
) -> tuple[list[str], list[EngineeredRecipe]]:
    """Detect responded pairwise/n-way modular structure and emit it as frozen, replayable ``EngineeredRecipe`` objects.

    Column-count BUDGET GUARD (the wide-frame cost is O(p) self-scan + budgeted pairs/triples; see
    ``_benchmarks/bench_pairwise_modular_cost``): when the number of integer-eligible columns exceeds ``max_int_cols`` the
    whole sweep is SKIPPED (logged, never silent); when it is within ``max_int_cols`` but exceeds the tighter
    ``max_triple_cols`` the expensive C(p,3) triple sweep is dropped (pairs-only, logged).

    Returns ``(appended_names, recipes)`` - the materialised columns are NOT concatenated here (the MRMR caller appends
    them under its own RAM-safe path); each recipe replays the exact residue column from X alone, leak-free."""
    if cols is None:
        int_cols = eligible_integer_columns(X)
    else:
        int_cols = eligible_integer_columns(X, cols)

    p = len(int_cols)
    if p > int(max_int_cols):
        logger.info(
            "pairwise_modular FE: %d integer-eligible columns exceeds max_int_cols=%d; skipping the "
            "pairwise/n-way modular sweep for budget.", p, int(max_int_cols),
        )
        return [], []

    max_triples = _DEFAULT_MAX_TRIPLES
    if p > int(max_triple_cols):
        logger.info(
            "pairwise_modular FE: %d integer-eligible columns exceeds max_triple_cols=%d; limiting to "
            "PAIRS-ONLY (dropping the C(p,3) triple sweep) for budget.", p, int(max_triple_cols),
        )
        max_triples = 0

    hits = cheap_modular_scan(
        X, y, int_cols, moduli=moduli, nbins=nbins, seed=seed, max_triples=max_triples,
        _cols_prefiltered=True,  # int_cols above already ran the identical _is_integer_col filter
    )
    appended: list[str] = []
    recipes = []
    seen: set[str] = set()
    for h in hits:
        if not h.responded:
            continue
        best_m, _best_mi, _residue = escalate_modulus(X, y, h, nbins=nbins)
        name = engineered_name_pairwise_modular(h.op, h.cols, best_m)
        if name in seen:
            continue
        seen.add(name)
        appended.append(name)
        recipes.append(build_pairwise_modular_recipe(name=name, op=h.op, cols=h.cols, modulus=best_m))
        if len(appended) >= int(top_k):
            break
    return appended, recipes
