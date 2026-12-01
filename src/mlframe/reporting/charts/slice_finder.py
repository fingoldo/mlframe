"""Multi-dimensional weak-slice finder.

Goes beyond the 1-2-feature weak-segment heatmap (``error_analysis.weak_segment_heatmap``):
it enumerates feature-value SLICES of 1-3 binned features and ranks them by how badly the
model underperforms there, weighted by how much data the slice covers. The headline output is
a ranked table of the worst slices plus a horizontal bar panel (worst slice on top, each bar
annotated with its support), so a reviewer sees "the model is worst on age in [60,75] AND
region=NW, covering 4% of rows, mean error 3.1x global" at a glance.

Ranking score per slice::

    score = (slice_mean_error - global_mean_error) * sqrt(support_fraction)

The ``sqrt`` support weight (vs raw support) keeps a small-but-catastrophic slice competitive
with a large-but-mildly-worse one -- a slice that is 5x worse over 1% of rows is as actionable
as one 1.5x worse over 9%. Slices below ``min_support_fraction`` are dropped as noise.

EFFICIENCY: features are quantile-binned ONCE into an (n, n_features) int64 code matrix (8 bytes per cell). Every
candidate slice's mean error + support comes from a single ``np.bincount`` over the combined
linear bin code with ``weights=per_row_error`` -- aggregate-first, no nested python loop over
rows. The combinatorial search is capped: all singletons + all 2-feature pairs by default,
3-way slices only among the top ``three_way_top_features`` most-error-discriminating features,
and the whole pair/triple enumeration is bounded by ``max_combos`` (what gets capped is logged).
The spec carries only the worst-K aggregated rows, never length-n arrays.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple


import numpy as np

from mlframe.core.proportion_stats import norm_ppf
from mlframe.reporting.charts.error_analysis import (
    DenseFeatureMatrix, _per_row_error, _resolve_feature_matrix, _top_split_features,
)
from mlframe.reporting.spec import FIGSIZE_STANDARD, BarPanelSpec, FigureSpec

logger = logging.getLogger(__name__)

try:
    import numba

    @numba.njit(cache=True, fastmath=False)
    def _fused_sum_count(flat: np.ndarray, err: np.ndarray, ncells: int):
        """Single-pass per-cell (sum of ``err``, count) reduction over pre-flattened combo cell ids ``flat``,
        replacing two separate ``np.bincount`` walks with one row-order loop."""
        sums = np.zeros(ncells, dtype=np.float64)
        counts = np.zeros(ncells, dtype=np.float64)
        for i in range(flat.shape[0]):
            c = flat[i]
            sums[c] += err[i]
            counts[c] += 1.0
        return sums, counts

    @numba.njit(cache=True, fastmath=False)
    def _fused_sum_count_2col(c0: np.ndarray, c1: np.ndarray, stride0: int, err: np.ndarray, ncells: int):
        """Arity-2 fused flatten + per-cell (sum, count) reduction; see the note below on why this avoids materialising ``flat``."""
        # Arity-2 fast path (the dominant slice-finder regime: thousands of feature pairs). Fuses the mixed-radix
        # flatten ``c0*stride0 + c1`` into the same row pass as the per-cell (sum_error, count) reduction, so the
        # length-n ``flat`` int64 array is never materialised. The two code columns are passed pre-gathered and
        # contiguous (1D, cache-friendly) by the caller, so this avoids the strided 2D ``codes[i, feat]`` access that
        # regressed a fully-fused variant. Accumulation is row order -> float64 sums bit-identical to the bincount path.
        sums = np.zeros(ncells, dtype=np.float64)
        counts = np.zeros(ncells, dtype=np.float64)
        for i in range(c0.shape[0]):
            c = c0[i] * stride0 + c1[i]
            sums[c] += err[i]
            counts[c] += 1.0
        return sums, counts

    @numba.njit(parallel=True, cache=True, fastmath=False)
    def _batched_pair_sum_count(codes_t: np.ndarray, err: np.ndarray, f0_arr: np.ndarray, f1_arr: np.ndarray, stride0_arr: np.ndarray, max_cells: int):
        """Parallel (``prange``) per-cell (sum, count) reduction for ALL feature pairs at once; see the note below for why this beats the serial per-pair loop."""
        # One parallel pass over ALL feature pairs (the dominant slice-finder regime: thousands of pairs, each an
        # independent O(n) reduction that the serial loop ran one-at-a-time on a single core -> "CPU not loaded").
        # ``codes_t`` is the transposed (p, n) C-contiguous code matrix so ``codes_t[f]`` is a contiguous row -> the
        # inner i-loop is cache-friendly. Each pair writes only its own output row, so prange is race-free. The cell
        # flatten ``c0*stride0 + c1`` and row-order accumulation are identical to ``_fused_sum_count_2col``, so the
        # per-pair sums/counts are bit-identical to the serial path.
        npairs = f0_arr.shape[0]
        n = err.shape[0]
        sums = np.zeros((npairs, max_cells), dtype=np.float64)
        counts = np.zeros((npairs, max_cells), dtype=np.float64)
        for pidx in numba.prange(npairs):
            row0 = codes_t[f0_arr[pidx]]
            row1 = codes_t[f1_arr[pidx]]
            s0 = stride0_arr[pidx]
            for i in range(n):
                c = row0[i] * s0 + row1[i]
                sums[pidx, c] += err[i]
                counts[pidx, c] += 1.0
        return sums, counts

    _HAS_NUMBA_SLICE = True
except ImportError:  # numba unavailable: fall back to the two-bincount numpy path.
    _HAS_NUMBA_SLICE = False

    def _fused_sum_count(flat, err, ncells):
        """Numpy fallback for :func:`_fused_sum_count` when numba is unavailable: two ``bincount`` passes instead of one fused loop."""
        counts = np.bincount(flat, minlength=ncells).astype(np.float64)
        sums = np.bincount(flat, weights=err, minlength=ncells)
        return sums, counts

    def _fused_sum_count_2col(c0, c1, stride0, err, ncells):
        """Numpy fallback for :func:`_fused_sum_count_2col`: materialises ``flat`` then delegates to the two-bincount path."""
        flat = c0 * stride0 + c1
        counts = np.bincount(flat, minlength=ncells).astype(np.float64)
        sums = np.bincount(flat, weights=err, minlength=ncells)
        return sums, counts

# Quantile bins per feature: 4 keeps each 1-feature slice coarse (quartiles) so a slice stays a readable, actionable
# region rather than a noisy single-value cell; the 2-3-way product of these stays small enough to bincount cheaply.
DEFAULT_NBINS: int = 4
# A slice covering less than this fraction of rows is statistical noise, not an actionable weak region.
DEFAULT_MIN_SUPPORT_FRACTION: float = 0.01
# How many worst slices to surface in the table + bar panel.
DEFAULT_TOP_K: int = 7
# Pair / triple enumeration is bounded by this; beyond it lower-arity feature pairs are kept and the rest are dropped
# (logged). At the default 4 bins a 2-way slice grid is 16 cells, so 5000 combos covers ~300 feature pairs.
DEFAULT_MAX_COMBOS: int = 5_000
# 3-way slices only among this many top error-discriminating features (3-way over all features explodes combinatorially).
DEFAULT_THREE_WAY_TOP_FEATURES: int = 6
# Cap on the transient transposed code-matrix copy used to batch the pair search across cores. Above it, fall back to
# the serial per-pair path rather than risk doubling RAM on a huge diagnostic sample (the code matrix is int64 n x p).
_SLICE_TRANSPOSE_MAX_BYTES: int = 4 * 1024**3


@dataclass(frozen=True)
class SliceFinderResult:
    """Ranked worst-slice table + the bar panel + the global reference + what the search capped.

    ``table`` columns: ``features`` (tuple of feature names), ``bounds`` (human-readable per-feature range/value),
    ``mean_error``, ``support`` (row count), ``support_fraction``, ``error_ratio`` (slice / global), ``score``.
    ``worst_slice`` is the top row's (features, bounds, mean_error, support). ``capped`` lists any search reductions
    (e.g. "3-way restricted to top 6 features", "pair enumeration truncated at 5000 combos").
    """

    figure: FigureSpec
    table: Any  # pandas.DataFrame
    global_error: float
    worst_slice: Tuple[Tuple[str, ...], str, float, int]
    capped: Tuple[str, ...] = field(default_factory=tuple)


def _bin_matrix(mat: np.ndarray, nbins: int, row_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[np.ndarray], List[bool]]:
    """Quantile-bin every column once into an (n, n_features) int64 code matrix + the per-feature edge arrays.

    Each column's edges are equal-frequency quantiles (deduped); a constant / degenerate column collapses to a single
    bin (code 0). Codes are computed with one vectorised ``np.searchsorted`` per column -- no per-row python work.
    Codes are int64 (not int16) so the per-combo mixed-radix flatten reuses them without a length-n re-cast per slice.
    Stored column-major (Fortran order) so each ``codes[:, j]`` column slice is already contiguous: the arity-2 hot path
    gathers two columns per candidate pair via ``ascontiguousarray`` over thousands of pairs, and a C-order layout would
    copy ``n`` int64 per gather (2 copies x N_pairs). F-order makes those gathers a zero-copy view (~7x on the per-combo
    aggregate at n=100k); bit-identical (same values, layout-only change).
    """
    n = int(mat.shape[0] if row_mask is None else np.count_nonzero(row_mask))
    p = int(mat.shape[1])
    codes = np.zeros((n, p), dtype=np.int64, order="F")
    all_edges: List[np.ndarray] = []
    has_missing: List[bool] = []
    for j in range(p):
        # One column at a time, so the row mask costs an (n,) copy per column instead of a second (n, p) matrix.
        col = mat[:, j] if row_mask is None else mat[row_mask, j]
        nan_mask = ~np.isfinite(col)
        any_missing = bool(nan_mask.any())
        has_missing.append(any_missing)
        finite = col[~nan_mask]
        if finite.size == 0:
            all_edges.append(np.array([0.0, 1.0]))
            if any_missing:
                # An all-missing column gets the missingness code, not bin 0 with a numeric range (audit 21-F5).
                codes[nan_mask, j] = 1
            continue
        edges = np.unique(np.quantile(finite, np.linspace(0.0, 1.0, nbins + 1)))
        all_edges.append(edges)
        if edges.size < 2:
            if any_missing:
                codes[nan_mask, j] = 1  # the const bin is code 0, so missing takes the next one
            continue
        c = np.searchsorted(edges[1:-1], np.where(nan_mask, edges[0], col), side="right")
        np.clip(c, 0, edges.size - 2, out=c)
        # Missing rows used to be folded into bin 0, so a slice labelled with a real numeric range could consist
        # mostly of rows that never occupied it. "the model is worst where this feature is missing" is a finding in
        # its own right, so missingness gets its own code (one past the last real bin) and its own label.
        if any_missing:
            c[nan_mask] = edges.size - 1
        codes[:, j] = c
    return codes, all_edges, has_missing


def _norm_ppf_one_sided(p: float) -> float:
    """Standard-normal quantile at ``p``, clamped away from 0 and 1 so the tails stay finite."""
    return norm_ppf(float(min(max(p, 1e-15), 1.0 - 1e-15)))


def _bin_label(edges: np.ndarray, b: int) -> str:
    """Human-readable bound for bin ``b`` of a feature with the given quantile edges."""
    b = int(b)
    if b >= max(edges.size - 1, 1):
        return "is missing"
    if edges.size < 2:
        return "const"
    b = int(np.clip(b, 0, edges.size - 2))
    return f"[{edges[b]:.3g}..{edges[b + 1]:.3g}]"


def _aggregate_combo(
    codes: np.ndarray,
    err: np.ndarray,
    feat_idx: Tuple[int, ...],
    nbins_per: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-slice (sum_error, count, flat_cell_id) for one feature combination via a single bincount pair.

    The combined linear cell id is ``sum_k code[:,f_k] * stride_k`` (mixed-radix over the per-feature bin counts).
    ``np.bincount`` with ``weights=err`` gives per-cell error sums; a plain ``bincount`` gives per-cell counts.
    One O(n) pass per combination -- no python loop over rows.
    """
    m = len(feat_idx)
    strides = np.ones(m, dtype=np.int64)
    for k in range(m - 1, 0, -1):
        strides[k - 1] = strides[k] * nbins_per[k]
    ncells = 1
    for k in range(m):
        ncells *= int(nbins_per[k])
    if m == 2:
        # Arity-2 fast path (thousands of feature pairs dominate the search): the flatten is folded into the njit
        # reduction, so no length-n ``flat`` array is allocated. The two code columns are gathered once into
        # contiguous 1D arrays (cache-friendly) and passed straight in.
        c0 = np.ascontiguousarray(codes[:, feat_idx[0]])
        c1 = np.ascontiguousarray(codes[:, feat_idx[1]])
        sums, counts = _fused_sum_count_2col(c0, c1, int(strides[0]), err, ncells)
        return sums, counts, strides
    # Mixed-radix flatten, accumulated in place. codes is int64 (see _bin_matrix) so no per-combo re-cast; the last
    # feature has stride 1 (radix LSB) so it is added directly without a multiply.
    flat = codes[:, feat_idx[0]] * strides[0]
    for k in range(1, m):
        col = codes[:, feat_idx[k]]
        if strides[k] == 1:
            flat += col
        else:
            flat += col * strides[k]
    # Single fused row-order pass accumulates per-cell error sum + count together, replacing the two
    # separate O(n) ``np.bincount`` walks (+ the int->float counts copy). Accumulation order is row
    # order in both paths, so the float64 sums are bit-identical (verified across adversarial trials).
    sums, counts = _fused_sum_count(flat, err, ncells)
    return sums, counts, strides


def find_weak_slices(
    X: Any,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    task: str = "regression",
    feature_names: Optional[Sequence[str]] = None,
    nbins: int = DEFAULT_NBINS,
    max_arity: int = 2,
    top_k: int = DEFAULT_TOP_K,
    min_support_fraction: float = DEFAULT_MIN_SUPPORT_FRACTION,
    max_combos: int = DEFAULT_MAX_COMBOS,
    three_way_top_features: int = DEFAULT_THREE_WAY_TOP_FEATURES,
    title: str = "Worst feature-value slices (error degradation x support)",
    seed: int = 0,
    feature_matrix: Optional[DenseFeatureMatrix] = None,
) -> SliceFinderResult:
    """Search 1-``max_arity``-feature binned slices for the worst (degradation x support) regions.

    Features are quantile-binned once; every candidate slice's mean error + support is one ``np.bincount`` over the
    combined bin code. Singletons and 2-feature pairs are enumerated fully (bounded by ``max_combos``); 3-way slices
    are restricted to the ``three_way_top_features`` most error-discriminating features (tree-ranked, reusing the
    weak-segment ranker). Everything the search capped is recorded in ``capped`` and logged.
    """
    import pandas as pd

    err = _per_row_error(y_true, y_pred, task=task)
    mat, names = feature_matrix.get() if feature_matrix is not None else _resolve_feature_matrix(X, feature_names)
    finite = np.isfinite(err)
    row_mask = None
    if not np.all(finite):
        err = err[finite]
        row_mask = finite  # applied per column inside _bin_matrix; a whole-matrix copy here doubles peak memory
    err = np.ascontiguousarray(err)  # hoisted out of the per-combo loop; the njit reduction kernels need it C-contig.
    n, p = int(err.shape[0]), mat.shape[1]  # n counts the rows actually scored: NaN-error rows are out of the support floor and fractions
    global_error = float(err.mean()) if err.size else float("nan")
    min_support = max(1, int(np.ceil(min_support_fraction * max(n, 1))))

    capped: List[str] = []
    if n == 0 or p == 0:
        return _empty_slice_result("(no data)", title + " (no usable data)", global_error, capped)

    codes, all_edges, has_missing = _bin_matrix(mat, nbins, row_mask=row_mask)
    nbins_per = [max(1, all_edges[j].size - 1) + (1 if has_missing[j] else 0) for j in range(p)]

    # err was filtered to the finite rows; the combo builder filters the feature matrix with the same mask (only on the 3-way path,
    # the one place it reads the matrix) or its rows would misalign with err.
    combos = _build_combos(mat, err, names, p, max_arity, max_combos, three_way_top_features, seed, capped, row_mask)

    # Batch the arity-2 pair aggregations (the dominant ~thousands of combos) into one prange-parallel pass; singles
    # and triples (far fewer) stay on the serial per-combo path. Bit-identical to the serial path by construction.
    _pair_agg: dict = {}
    _score_pair_combos_numba(combos, codes, nbins_per, err, _pair_agg)

    cand = _collect_candidates(combos, codes, err, nbins_per, _pair_agg, min_support, global_error, n)
    rec_score, rec_mean, rec_support = cand.score, cand.mean, cand.support

    if rec_score.size == 0:
        return _empty_slice_result("(no weak slice)", title + f"\n(no slice worse than global={global_error:.3g})", global_error, capped)

    # Display order matches the SCORE the candidate pool was built with (degradation x sqrt(support share)), rather
    # than raw mean error: sorting by mean error alone hands the top bar to the thinnest slice that cleared the
    # support floor, which is the opposite of what a reader should look at first.
    order = np.argsort(rec_score, kind="stable")[::-1][:top_k]
    # Per-slice 95% interval on the mean error, from that slice's own rows. Only the DISPLAYED slices are measured
    # (top_k of them), so this is a handful of masked reductions, not a pass over every candidate.
    n_candidates = max(int(cand.n_screened), int(rec_score.size))
    # Sidak: a per-slice level of 1 - (1 - 0.05)**(1/m) gives a 95% SIMULTANEOUS family, so an interval that
    # excludes the global error means the slice survives the multiple comparison rather than merely being the
    # luckiest of m draws. Slightly tighter than Bonferroni for the same guarantee.
    _alpha_per_slice = 1.0 - 0.95 ** (1.0 / max(n_candidates, 1))  # Sidak: family-wise 5% split across m slices
    z_simultaneous = float(_norm_ppf_one_sided(1.0 - _alpha_per_slice / 2.0))
    ci_lo: List[float] = []
    ci_hi: List[float] = []
    for i in order:
        mask = np.ones(err.shape[0], dtype=bool)
        _bins_i = cand.bins_of(i)
        for k, feat in enumerate(cand.combo_of(i)):
            mask &= codes[:, feat] == _bins_i[k]
        vals_i = err[mask]
        if vals_i.size > 1:
            se = float(np.std(vals_i, ddof=1) / np.sqrt(vals_i.size))
            ci_lo.append(float(rec_mean[i] - z_simultaneous * se))
            ci_hi.append(float(rec_mean[i] + z_simultaneous * se))
        else:
            ci_lo.append(float("nan"))
            ci_hi.append(float("nan"))
    # Build the expensive bounds / features labels ONLY for the displayed top_k rows (see the deferral note in _collect_candidates).
    rec_features = {i: tuple(names[f] for f in cand.combo_of(i)) for i in order}
    rec_bounds = {i: _bounds_label(cand, names, all_edges, i) for i in order}
    table = pd.DataFrame({
        "features": [rec_features[i] for i in order],
        "bounds": [rec_bounds[i] for i in order],
        "mean_error": [float(rec_mean[i]) for i in order],
        "support": [int(rec_support[i]) for i in order],
        "support_fraction": [int(rec_support[i]) / n for i in order],
        "error_ratio": [float(rec_mean[i]) / global_error if global_error > 0 else float("inf") for i in order],
        "error_ratio_lo": [lo / global_error if global_error > 0 else float("nan") for lo in ci_lo],
        "error_ratio_hi": [hi / global_error if global_error > 0 else float("nan") for hi in ci_hi],
        "score": [float(rec_score[i]) for i in order],
    })
    table.index = np.arange(1, len(order) + 1)
    table.index.name = "rank"

    for msg in capped:
        logger.info("slice_finder cap: %s", msg)

    fig = _slice_figure(table, ci_lo, ci_hi, global_error, title, n_candidates, z_simultaneous)
    top_row = table.iloc[0]
    worst_slice = (tuple(top_row["features"]), str(top_row["bounds"]), float(top_row["mean_error"]), int(top_row["support"]))
    return SliceFinderResult(fig, table, global_error, worst_slice, tuple(capped))


def _empty_slice_result(category: str, title: str, global_error: float, capped: List[str]) -> SliceFinderResult:
    """Result for a search with nothing to show (no usable data, or no slice worse than global); logs the caps."""
    import pandas as pd

    empty = pd.DataFrame(
        columns=["features", "bounds", "mean_error", "support", "support_fraction", "error_ratio", "error_ratio_lo", "error_ratio_hi", "score"]
    )
    bar = BarPanelSpec(categories=(category,), values=np.array([0.0]), title=title, orientation="horizontal")
    for msg in capped:
        logger.info("slice_finder cap: %s", msg)
    return SliceFinderResult(FigureSpec(panels=((bar,),), figsize=FIGSIZE_STANDARD), empty, global_error, ((), "", float("nan"), 0), tuple(capped))


def _build_combos(
    mat: np.ndarray,
    err: np.ndarray,
    names: Sequence[str],
    p: int,
    max_arity: int,
    max_combos: int,
    three_way_top_features: int,
    seed: int,
    capped: List[str],
    row_mask: Optional[np.ndarray] = None,
) -> List[Tuple[int, ...]]:
    """Build the candidate feature-combination list (singles, pairs, restricted triples) honouring the caps; appends cap notes to ``capped``.

    ``row_mask`` (rows with a finite error) is applied to ``mat`` lazily, only when the 3-way feature ranking needs it.
    """
    combos: List[Tuple[int, ...]] = [(j,) for j in range(p)]
    _cap_combos_with_pairs(max_arity, combos, itertools.combinations(range(p), 2), p * (p - 1) // 2, max_combos, capped)
    if max_arity >= 3 and p > 3:
        mat_fit = mat if row_mask is None else mat[row_mask]
        top = _top_split_features(mat_fit, err, list(names), max_depth=3, n_features=min(three_way_top_features, p), seed=seed)
        if len(top) < p:
            capped.append(f"3-way restricted to top {len(top)} error-discriminating features")
        triples = list(itertools.combinations(sorted(top), 3))
        room = max_combos - len(combos)
        if len(triples) > room:
            capped.append(f"3-way enumeration truncated to {max(room, 0)} of {len(triples)} triples")
            triples = triples[: max(room, 0)]
        combos.extend(triples)
    return combos


class _Candidates:
    """Per-combo candidate blocks (concatenated stats plus the block offsets needed to recover a row's combo and bins on demand)."""

    def __init__(
        self,
        blocks: List[Tuple[Tuple[int, ...], np.ndarray]],
        offsets: List[int],
        mean_parts: List[np.ndarray],
        support_parts: List[np.ndarray],
        score_parts: List[np.ndarray],
        n_screened: int = 0,
    ) -> None:
        # Concatenate the per-combo stat parts and keep the block table.
        self.n_screened = int(n_screened)  # every cell above the support floor, degraded or not: the family the simultaneous interval corrects over
        self.blocks = blocks
        self.score = np.concatenate(score_parts) if score_parts else np.empty(0, dtype=np.float64)
        self.mean = np.concatenate(mean_parts) if mean_parts else np.empty(0, dtype=np.float64)
        self.support = np.concatenate(support_parts) if support_parts else np.empty(0, dtype=np.int64)
        self.offsets = np.asarray(offsets, dtype=np.int64)

    def _block_of(self, i: int) -> Tuple[Tuple[int, ...], np.ndarray]:
        """The (combo, decoded-bins) block that candidate row ``i`` came from."""
        return self.blocks[int(np.searchsorted(self.offsets, i, side="right")) - 1]

    def combo_of(self, i: int) -> Tuple[int, ...]:
        """Feature indices of candidate row ``i``."""
        return self._block_of(i)[0]

    def bins_of(self, i: int) -> np.ndarray:
        """Per-feature bin indices of candidate row ``i``."""
        blk_start = int(self.offsets[int(np.searchsorted(self.offsets, i, side="right")) - 1])
        return np.asarray(self._block_of(i)[1][i - blk_start])


def _collect_candidates(
    combos: List[Tuple[int, ...]],
    codes: np.ndarray,
    err: np.ndarray,
    nbins_per: Sequence[int],
    pair_agg: dict,
    min_support: int,
    global_error: float,
    n: int,
) -> _Candidates:
    """Aggregate every combo and collect the slices above the support floor that are worse than the global error."""
    # Aggregate every combo; collect slices above the support floor. Only the cheap numeric records (mean / support /
    # score) plus the minimal slice IDENTITY (the combo's feature indices + the decoded per-feature bin row) are kept
    # here -- the expensive human-readable ``bounds`` / ``features`` labels (thousands of ``_bin_label`` calls + f-string
    # formatting + " & ".join) are deferred to AFTER the top_k selection, so labels are built for only the ~top_k
    # displayed rows instead of every candidate cell across all combos (the caller discards all but top_k).
    # Accumulated per COMBO, not per candidate cell. A cell only ever becomes a table row if it lands in the
    # displayed top_k -- a handful of rows out of a candidate pool that runs to hundreds of thousands of cells --
    # so materialising five Python objects per cell built a list nothing reads. The per-combo blocks keep the
    # numpy arrays the kernel already produced, and the combo/bin identity of row ``i`` is recovered on demand
    # from the block offsets (see ``_Candidates.combo_of`` / ``bins_of``), which only the displayed rows ask for.
    rec_blocks: List[Tuple[Tuple[int, ...], np.ndarray]] = []
    rec_offsets: List[int] = []
    mean_parts: List[np.ndarray] = []
    support_parts: List[np.ndarray] = []
    score_parts: List[np.ndarray] = []
    _n_rows = 0
    n_screened = 0
    for combo in combos:
        _cached = pair_agg.get(combo)
        if _cached is not None:
            sums, counts, strides = _cached
        else:
            sums, counts, strides = _aggregate_combo(codes, err, combo, [nbins_per[f] for f in combo])
        valid = counts >= min_support
        n_screened += int(valid.sum())
        if not valid.any():
            continue
        means = np.where(counts > 0, sums / np.where(counts > 0, counts, 1.0), 0.0)
        degradation = means - global_error
        support_frac = counts / n
        scores = degradation * np.sqrt(support_frac)
        cell_ids = np.flatnonzero(valid & (degradation > 0.0))
        if cell_ids.size == 0:
            continue
        # Decode every selected mixed-radix cell id at once: bins[:,k] = (rem // stride_k), rem %= stride_k.
        # Same integer recurrence as the per-cell Python loop (np.unravel_index arithmetic), bit-identical
        # by construction, but vectorized over all selected cells of the combo instead of a python row loop.
        m = len(combo)
        rem = cell_ids.astype(np.int64, copy=True)
        decoded = np.empty((cell_ids.size, m), dtype=np.int64)
        for k in range(m):
            sk = int(strides[k])
            decoded[:, k] = rem // sk
            rem %= sk
        rec_offsets.append(_n_rows)
        rec_blocks.append((combo, decoded))
        mean_parts.append(means[cell_ids])
        support_parts.append(counts[cell_ids])
        score_parts.append(scores[cell_ids])
        _n_rows += int(cell_ids.size)
    return _Candidates(rec_blocks, rec_offsets, mean_parts, support_parts, score_parts, n_screened)


def _bounds_label(cand: _Candidates, names: Sequence[str], all_edges: List[np.ndarray], i: int) -> str:
    """Human-readable ``"feature [lo..hi] & feature2 [lo..hi]"`` bound string for candidate row ``i`` -- built only for the displayed top-k rows."""
    combo_i = cand.combo_of(i)
    bins_i = cand.bins_of(i)
    return " & ".join(f"{names[combo_i[k]]} {_bin_label(all_edges[combo_i[k]], int(bins_i[k]))}" for k in range(len(combo_i)))


def _slice_figure(
    table: Any,
    ci_lo: List[float],
    ci_hi: List[float],
    global_error: float,
    title: str,
    n_candidates: int,
    z_simultaneous: float,
) -> FigureSpec:
    """Horizontal bar figure of the worst slices (worst on top) with simultaneous-interval error bars and a global-error line."""
    # Horizontal bars, worst on top: bar length = mean error, annotated label carries the support fraction + ratio.
    # Read the three columns out once instead of re-resolving each Series and doing a positional lookup per
    # row: the same per-element DataFrame access in a loop this module avoids everywhere else.
    cats = tuple(
        f"{bound}  (n={int(support):_}, {ratio:.2g}x)"
        for bound, support, ratio in zip(table["bounds"].to_numpy(), table["support"].to_numpy(), table["error_ratio"].to_numpy())
    )
    vals = table["mean_error"].to_numpy()
    err_lo = np.clip(vals - np.asarray(ci_lo, dtype=np.float64), 0.0, None)
    err_hi = np.clip(np.asarray(ci_hi, dtype=np.float64) - vals, 0.0, None)
    # A slice whose interval still covers the global error is not distinguishable from the model's overall
    # performance -- the honest reading of most "worst" slices turned up by a wide search.
    n_covers_global = int(np.sum(np.asarray(ci_lo, dtype=np.float64) <= global_error))
    _bias_note = (
        f"; intervals are 95% SIMULTANEOUS over the {n_candidates:,} candidate slices screened (Sidak, z="
        f"{z_simultaneous:.2f}), because the top bar is the maximum of that search"
        + (f"; {n_covers_global} of {len(table)} still cover the global error" if n_covers_global else "")
    )
    # ``table`` is already worst-first; the renderer inverts the y-axis for horizontal bars so the first category
    # lands on TOP, so the worst slice reads at the top to match the "worst-on-top" title (no pre-reverse here).
    bar = BarPanelSpec(
        categories=cats,
        values=vals,
        title=title + f"\n(global mean error = {global_error:.3g}; worst-on-top, label = support n + error ratio{_bias_note})",
        xlabel="Slice mean error",
        ylabel="slice",
        orientation="horizontal",
        # The title tells the reader the label carries "(n=..., ratio)"; a head-preserving cut deletes exactly
        # that on a two-feature slice, whose bounds string alone runs past the cap.
        label_keep_tail=20,
        # The shared 60-char default left barely any room for a two-feature combo's SECOND feature name
        # before the "(n=..., ratio)" tail -- a common prefix shared by several columns (job_req_countries_
        # count / job_req_english / job_req_local_market, all "job_req_...") then landed entirely in the
        # elided middle, so multiple genuinely DIFFERENT slices rendered the identical truncated label
        # (observed live: three distinct rows all reading "hourly_budget_mid [...] & job_req...0..1"). 110
        # gives a typical two-feature combo enough room to keep each feature's distinguishing prefix.
        label_maxlen=110,
        colors=("crimson",),
        value_err=(err_lo, err_hi),
        hline=(global_error, "black", f"global = {global_error:.3g}"),
    )
    return FigureSpec(
        suptitle="",
        panels=((bar,),),
        figsize=(10.0, max(5.0, 0.5 * len(table) + 2.0)),
        caption=(
            "How to read: each bar is a feature-value region where the model's error is worse than its overall "
            "error. These are the MAXIMUM over many candidate slices, so the top bar is upward-biased by the search "
            "itself: treat it as a hypothesis to confirm on held-out rows, not as a measured effect. Read support "
            "alongside the ratio -- a 3x error ratio over 40 rows is a different claim from one over 40,000."
        ),
    )


def _cap_combos_with_pairs(max_arity, combos, pairs, n_pairs, max_combos, capped):
    """Cap the combination list at max_combos when pairs are added; ``pairs`` is consumed lazily so only the kept prefix is built."""
    if max_arity >= 2:
        if len(combos) + n_pairs > max_combos:
            keep = max(0, max_combos - len(combos))
            capped.append(
                f"pair enumeration truncated: the {max_combos} combo budget minus {len(combos)} single-feature "
                f"slices leaves room for {keep} of {n_pairs} pairs"
            )
            pairs = itertools.islice(pairs, keep)
        combos.extend(pairs)


def _score_pair_combos_numba(combos, codes, nbins_per, err, _pair_agg):
    """Score the pair combinations through the numba batched path."""
    if _HAS_NUMBA_SLICE:
        _pairs_only = [c for c in combos if len(c) == 2]
        if _pairs_only and codes.nbytes <= _SLICE_TRANSPOSE_MAX_BYTES:
            _f0 = np.array([c[0] for c in _pairs_only], dtype=np.int64)
            _f1 = np.array([c[1] for c in _pairs_only], dtype=np.int64)
            _s0 = np.array([nbins_per[c[1]] for c in _pairs_only], dtype=np.int64)
            _ncells = np.array([nbins_per[c[0]] * nbins_per[c[1]] for c in _pairs_only], dtype=np.int64)
            _max_cells = int(_ncells.max()) if _ncells.size else 1
            _codes_t = np.ascontiguousarray(codes.T)
            _bsums, _bcounts = _batched_pair_sum_count(_codes_t, err, _f0, _f1, _s0, _max_cells)
            for _k2, _c in enumerate(_pairs_only):
                _nc = int(_ncells[_k2])
                _strides2 = np.array([int(_s0[_k2]), 1], dtype=np.int64)
                _pair_agg[_c] = (_bsums[_k2, :_nc].copy(), _bcounts[_k2, :_nc].copy(), _strides2)


__all__ = [
    "SliceFinderResult",
    "find_weak_slices",
    "DEFAULT_NBINS",
    "DEFAULT_MIN_SUPPORT_FRACTION",
    "DEFAULT_TOP_K",
    "DEFAULT_MAX_COMBOS",
    "DEFAULT_THREE_WAY_TOP_FEATURES",
]
