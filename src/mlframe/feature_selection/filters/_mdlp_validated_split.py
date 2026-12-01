"""Significance-gated variant of Fayyad-Irani MDLP splitting.

PRODUCTION STATUS (2026-07-19, user decision - accuracy over speed per project convention):
``mdlp_bin_edges`` in ``supervised_binning.py`` now calls into this module's
``_mdlp_recurse_validated`` by DEFAULT (``fast_mode=False``). The classic in-sample-MDL +
depth-cap path documented below stays available as the explicit ``fast_mode=True`` opt-out for
callers where wall-time matters more than the measured accuracy win (20-80x cheaper per column).
See ``mdlp_bin_edges``'s own docstring for the user-facing knob and the accuracy numbers.

METHODOLOGY NOTE (verified against the actual implementation, both branches below): both the
analytic and the permutation-null accept-test are computed ENTIRELY IN-SAMPLE - the same node
rows are used to (a) search for the best cut point and (b) judge whether its gain is
"unlikely under the null that the split indicator is independent of y," on that SAME sample.
This is a genuine null-hypothesis significance test (it bounds the node-level false-positive
rate, including the max-over-candidates selection effect, via the Bonferroni correction below)
-- which is a real improvement over the raw MDL heuristic bound (not a significance test at
all). But it is NOT equivalent to true out-of-sample validation (fit the cut on one fold, check
the gain holds on a DIFFERENT held-out fold) - a split can pass an in-sample significance test
and still not generalize if the significance test's own assumptions are violated (e.g. non-
i.i.d. rows) or if the "null" itself is mis-specified for the true data-generating process. See
``mdlp_bin_edges_oos_validated`` below for a genuine cross-validated variant, added specifically
to check whether true OOS validation catches anything the in-sample significance test misses.

Original research-prototype framing follows (still accurate for the design rationale):

Context: ``mdlp_bin_edges`` (``supervised_binning.py``) accepts/rejects each candidate split via the
classic Fayyad-Irani 1993 MDL threshold test (``_mdlp_pass_threshold_njit``), computed ENTIRELY
IN-SAMPLE - the same rows are used to search for the split and to judge whether it clears the MDL
bound. That is a heuristic complexity-penalty approximation, not a genuine held-out/generalization
check. A sibling fix (same date, ``supervised_binning.py`` / ``_adaptive_nbins.py``) found a concrete
symptom: once a continuous target is quantile-discretized into pseudo-classes (``max_y_classes``, to
stop the ``3.0**n_classes`` MDL-threshold overflow that used to silently reject every split), an
UNCAPPED recursion depth accepts many more splits whose apparent gain does not generalize - measured
20x feature-count blowup and 22% WORSE held-out RMSE on the real wellbore target vs the pre-fix
quantile-fallback baseline. The landed fix is a blunt ``max_depth <= ceil(log2(max_y_classes))`` cap -
correct as a guardrail, but it is an arbitrary ratio tied to one dataset's cardinality, and it does not
touch the root cause: the accept-test itself has no mechanism to detect a split whose gain is only
noise.

This module is the production default: ``supervised_binning._mdlp_sorted_splits`` calls
``_mdlp_recurse_validated_bfs`` unless ``fast_mode`` is set. It replaces the in-sample MDL threshold with a statistical-significance gate
on the SAME candidate gain,
reusing existing project infrastructure rather than inventing a new one:

  * Each MDLP candidate split partitions a node's rows into a BINARY left/right indicator ``S``. The
    gain the existing scan already computes, ``H(y) - [n_l/n * H(y|S=left) + n_r/n * H(y|S=right)]``,
    IS the mutual information ``I(S; y)`` on that node's rows (2 categories x ``n_classes_full`` in
    ``y``) - an ordinary discrete MI, computed in nats via ``math.log`` exactly like the rest of
    this module.
  * ``_analytic_mi_null.py`` already establishes (and the codebase already relies on, for the MRMR
    redundancy/relevance permutation gate) that the classic G-test/likelihood-ratio identity
    ``2*N*MI ~ chi2(df=(Bx-1)*(By-1))`` under independence gives an ANALYTIC permutation-null
    p-value, valid once cells are not too sparse (``analytic_null_applicable``). For an MDLP split,
    ``Bx=2`` (binary indicator) and ``By=n_classes_full`` (labels present in the node), so
    ``df = n_classes_full - 1`` and the existing ``analytic_mi_null(gain, n, 2, n_classes_full)``
    helper is DIRECTLY reusable, unmodified, for every split at every recursion node.
  * When the node is too small / cells too sparse for the analytic approximation (``analytic_null_
    applicable`` returns False - always true near ``min_split_size`` at the bottom of the recursion,
    where cheap-node-size means a literal permutation loop is affordable anyway), fall back to an
    actual permutation null: shuffle the node's ``y`` ``n_permutations`` times, recompute the SAME
    best-gain statistic via the existing ``_mdlp_best_split_njit`` kernel each time, and accept the
    observed split only if it beats the ``(1 - alpha)`` quantile of the null distribution. This
    mirrors (in spirit, not machinery - no GPU residency needed at this data scale) the analytic-vs-
    permutation dual-path design already used by ``_analytic_mi_null.py`` / ``_fe_cmi_perm_null_gpu.py``
    for the MRMR relevance/redundancy gates.

Literature context (see module docstring in the research report for full citations): Fayyad & Irani
1993 (MDLP) is an MDL-cost heuristic, NOT a significance test. ChiMerge (Kerber 1992) and its
extension Chi2 (Liu & Setiono 1995) are the well-established alternative family that DOES gate
supervised-discretization merges/splits by a chi-square (equivalently G-test) significance test on
the same kind of binary-partition x class contingency table used here - so "significance-gated
binary-split acceptance" is an established, decades-old idea in the discretization literature. What
is NOT established (novel-to-this-codebase) is grafting that chi-square/permutation gate onto
Fayyad-Irani's specific recursive-binary-split SEARCH procedure (candidate scan restricted to class-
boundary midpoints, MDL-style recursion bookkeeping) rather than ChiMerge's bottom-up interval-merge
procedure. No published "MDLP + permutation test" hybrid was found to cite directly; this module is
that combination, evaluated empirically below rather than asserted from a citation.

Cost note: naive per-candidate-split permutation testing (shuffle once per candidate cut point, not
just the winning split) would be far too expensive - MDLP already restricts candidates to class-
boundary midpoints (Fayyad-Irani's own theorem) and only tests the WINNING gain per node, so this
design pays at most one significance test per recursion node (analytic: O(1); permutation-fallback:
O(n_permutations * node scan cost), and only at small, cheap nodes) - not one per candidate cut.
"""
from __future__ import annotations

import logging
import math

import numpy as np
import numba
from numba import njit

from ._numba_utils_shuffle import shuffle_labels_into

from mlframe._numba_parallel_guard import parallel_kernel_entry

logger = logging.getLogger(__name__)

from ._analytic_mi_null import analytic_mi_null, analytic_null_applicable
from ._numba_utils import _entropy_from_counts_njit

# The best-split search of every significance-validated path (the observed split and each of the permutation draws) is the incremental kernel: O(1) per candidate instead of O(K_y), 6.5x faster at
# n = 10 000, K_y = 16 with the same candidates and tie rule (gains agree to 1e-13; the best index differs only where two candidates tie exactly). The old kernel stays in supervised_binning.
from .supervised_binning import _mdlp_best_split_inc_njit as _mdlp_best_split_njit
from ._numba_utils_split_edge import _edge_between
from .supervised_binning import integer_class_codes as _integer_class_codes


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


from ._numba_utils import (  # helpers hosted in _numba_utils_cross_module for the cross-module njit invariant
    _count_candidates_njit,
)


@njit(nogil=True, cache=True, parallel=True)
def _permutation_null_gain_njit(x_sorted: np.ndarray, y_compact: np.ndarray, n_classes: int, min_split_size: int, n_permutations: int, seed: int) -> np.ndarray:
    """Shuffle ``y_compact`` ``n_permutations`` times and recompute the best-split gain each time via the
    SAME production kernel (``_mdlp_best_split_njit``) the observed split used. ``x_sorted`` stays fixed
    (only the label assignment is permuted, matching the standard permutation-null construction: the
    marginal distributions of x and y are preserved, only their pairing is randomized). Returns the
    ``(n_permutations,)`` array of null gains (best_gain, possibly -1.0 when no split at all clears
    ``min_split_size``/candidate constraints - treated as a zero-strength null draw by the caller).

    ``numba.prange`` over the permutation dimension: this was previously ONE continuous sequential
    ``np.random.seed(seed)`` stream across all ``n_permutations`` draws -- called from ``_split_significant``
    at EVERY tree node reaching the permutation fallback (3176+ nodes / 62.8s tottime in a multiclass
    cProfile at n=2M, the module's own docstring flags this "20-80x permutation-fallback cost" as the
    confirmed driver and names a batched-parallel rewrite as the unimplemented next step -- see
    ``_permutation_prefilter_reject``'s docstring). Each iteration now seeds independently (``seed + p``)
    so permutations run truly concurrently; this changes WHICH exact permutations are drawn for a given
    seed (no longer bit-identical to the old continuous-stream draws) but each draw is still a uniformly
    random permutation of ``y_compact``, so the null distribution -- and every accept/reject decision it
    feeds -- is SELECTION-EQUIVALENT, not bit-identical (the accepted bar for this significance-test
    family; see ``bench_mdlp_prefilter_hybrid.py``'s existing 0-mismatch validation style). Determinism
    for a fixed ``seed`` is preserved (``seed + p`` is a pure function of the inputs). Measured 3.7x at a
    representative node shape (n=200, n_permutations=30) despite the small per-call iteration count --
    see ``bench_mdlp_permutation_null_parallel.py``.
    """
    null_gains = np.empty(n_permutations, dtype=np.float64)  # Intentional float64: null-gain accumulator for the MDLP permutation test
    for p in numba.prange(n_permutations):
        y_perm = np.empty_like(y_compact)
        shuffle_labels_into(y_compact, y_perm, seed + p)  # the draw every MDLP split test shares
        _, gain, _, _, _ = _mdlp_best_split_njit(x_sorted, y_perm, n_classes, min_split_size)
        null_gains[p] = gain if gain > 0.0 else 0.0
    return null_gains


def _permutation_prefilter_reject(gain: float, n: int, n_classes_full: int) -> bool:
    """Cheap O(1) reject-only shortcut for the permutation-fallback branch, to skip the
    ``n_permutations``-cost shuffle loop (the confirmed cost driver - 20-80x per column, per the
    original prototype report) when the observed gain is so weak it cannot possibly clear the
    permutation null's acceptance quantile.

    Uses ``analytic_mi_null``'s Miller-Madow ``null_mean = df/(2N)`` - valid as an absolute bias
    floor for a SINGLE fixed comparison regardless of whether the dense-cell chi-square p-value
    approximation itself applies (same reasoning already used for the OOS variant's absolute floor
    above). The permutation branch's actual null is the STRICTER max-over-``n_candidates``
    statistic, whose mean and quantiles are never below the single-comparison null's (a max over
    >=1 draws from the same distribution stochastically dominates one draw) - so failing to clear
    even the easier single-comparison floor means the harder max-of-many floor is certainly not
    cleared either. This can only ever turn a permutation-branch REJECT into an early reject
    (never an accept), so it cannot inflate the false-accept rate - verified to produce IDENTICAL
    accept/reject decisions to the unfiltered path across the adversarial + robustness scenario
    suite in ``_benchmarks/bench_mdlp_prefilter_hybrid.py`` (0 mismatches over 36 scenario x seed
    combinations at n in {1500, 20000}).

    MEASURED IMPACT (honest, not the hoped-for fix): this is safe but NOT the answer to the 20-80x
    permutation-fallback cost problem. Warm-JIT, median-of-3, interleaved-order A/B (see the bench
    module) measured only ~1-7% wall-time reduction, not an order of magnitude - because the
    observed gain reaching this branch is already the MAX over every class-boundary candidate at
    the node, and that max-selection effect alone usually pushes it well above the single-
    comparison bias floor even under pure noise, so the reject-shortcut fires rarely in practice.
    A real fix for the cost driver still needs the GPU-resident batched-permutation treatment
    recommended in the original prototype report (batch all node-level shuffles into one device-
    resident kernel call, mirroring ``_fe_cmi_perm_null_gpu.py``'s MRMR redundancy-gate design) -
    unimplemented, left as the actual next step. Kept here anyway (never silently reverted) because
    it is unconditionally safe and a genuine, if small, net win.
    """
    if gain <= 0.0:
        return True
    null_mean, _ = analytic_mi_null(float(gain), int(n), 2, int(n_classes_full))
    return gain <= null_mean


def _split_significant(
    gain: float,
    n: int,
    n_classes_full: int,
    x_sorted: np.ndarray,
    y_compact: np.ndarray,
    min_split_size: int,
    alpha: float,
    n_permutations: int,
    seed: int,
    n_candidates: int,
    force_permutation: bool,
) -> "tuple[bool, float, str]":
    """Return ``(accept, p_value, path)`` - ``path`` is ``'analytic'`` or ``'permutation'`` (diagnostic only).

    ``df = n_classes_full - 1`` because the split partitions rows into 2 groups (``Bx=2``), so
    ``(Bx-1)*(By-1) == n_classes_full - 1``, exactly what ``analytic_mi_null`` expects as
    ``n_bins_x=2, n_bins_y=n_classes_full``.

    SELECTIVE-INFERENCE CORRECTION (found empirically during this prototype's own A/B, not assumed):
    the observed ``gain`` is the MAX over every class-boundary candidate scanned at this node, not a
    single candidate's MI - ``analytic_mi_null``'s chi-square null is only valid for a SINGLE fixed
    comparison. Feeding it the max-of-many statistic without correction massively inflates the false-
    accept rate (measured: on pure-noise synthetic data, uncorrected produced MORE accepted splits than
    plain unsupervised quantile binning, i.e. worse than doing nothing). Bonferroni-correcting the
    analytic branch by ``n_candidates`` (the number of class-boundary cut points actually scanned at
    this node) restores validity cheaply (still O(1), no extra passes) - the permutation branch does
    NOT need this since shuffling+re-searching the SAME max-of-candidates statistic each draw already
    builds the correct null of "best split of random data," by construction.

    ``n`` here is safe to use directly as the analytic branch's effective sample size: callers
    dedupe exact ``(x, y)`` duplicates once at the entry point (``_dedupe_xy``, called from both
    ``mdlp_bin_edges_validated`` and the production ``mdlp_bin_edges`` default path) before the
    recursion starts, so no node in the tree ever sees duplicate-row-inflated ``n`` - see
    ``_dedupe_xy``'s docstring for the duplicate-row robustness bug this closes at the source.
    """
    if not force_permutation and analytic_null_applicable(n, 2, n_classes_full):
        _, p_value_raw = analytic_mi_null(float(gain), int(n), 2, int(n_classes_full))
        p_value = min(1.0, p_value_raw * max(1, int(n_candidates)))
        return (p_value < alpha), p_value, "analytic"
    if _permutation_prefilter_reject(gain, n, n_classes_full):
        return False, 1.0, "permutation_prefiltered"
    null_gains = _permutation_null_gain_njit(x_sorted, y_compact, int(n_classes_full), int(min_split_size), int(n_permutations), int(seed))
    null_gains.sort()
    q_idx = min(math.ceil((1.0 - alpha) * n_permutations) - 1, n_permutations - 1)
    q_idx = max(0, q_idx)
    threshold_gain = float(null_gains[q_idx])
    # Empirical p-value: fraction of null draws >= observed (add-one-smoothed, standard permutation-test estimator).
    p_value = float((np.sum(null_gains >= gain) + 1.0) / (n_permutations + 1.0))
    # Accept only when BOTH the quantile rule and the reported p-value agree, so ``accept`` is always consistent with ``p_value < alpha``.
    return bool(gain > threshold_gain and p_value < alpha), p_value, "permutation"


_PERM_CHUNK = 16  # permutations per round of the early-stopping null: one round of a one-node level still fills the cores


@njit(nogil=True, cache=True, parallel=True)
def _mdlp_permutation_batch_njit(
    x_padded: np.ndarray,
    y_padded: np.ndarray,
    node_sizes: np.ndarray,
    node_gains: np.ndarray,
    n_classes_arr: np.ndarray,
    min_split_size: int,
    n_permutations: int,
    base_seeds: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Batched twin of ``_split_significant``'s permutation branch, across ALL nodes at one BFS level
    that need it (``analytic_null_applicable`` was False for each). ``x_padded``/``y_padded`` are
    ``(n_nodes, max_n)`` -- row ``i``'s real data is ``[:node_sizes[i]]``, the rest is padding (never
    read: every inner loop is bounded by ``node_sizes[i]``). One flat ``numba.prange`` over every
    (node, permutation) pair, so a level with a single node still uses every core.

    Does NOT run ``_permutation_prefilter_reject`` (that check calls ``analytic_mi_null``, which uses
    ``scipy.stats.chi2`` and is not njit-compatible) -- safe to skip: its own docstring proves it "can
    only ever turn a permutation-branch REJECT into an early reject (never an accept)", i.e. it never
    changes an accept/reject DECISION, only skips compute for nodes that would reject anyway. Dropping
    it here costs a FEW extra permutation draws on already-doomed nodes, never a different verdict.

    Returns ``(n_nodes,)`` boolean accept flags. Each node's permutations seed independently
    (``base_seeds[i] + p``), matching :func:`_permutation_null_gain_njit`'s per-permutation seeding
    (selection-equivalent, not bit-identical to the old continuous-stream draws -- see that function's
    docstring for the accepted-tolerance rationale, identical here).
    """
    n_nodes = x_padded.shape[0]
    accept = np.zeros(n_nodes, dtype=np.bool_)
    # The verdict needs only a count: with the nulls sorted, ``gain > null[q_idx]`` holds exactly when at most ``m = n_permutations - 1 - q_idx`` nulls reach the
    # gain. The permutations run in chunks over the undecided nodes: a node is rejected once ``m + 1`` nulls reach its gain and accepted once ``q_idx + 1`` stay
    # below it, which is the verdict of the full set (each draw seeds itself, ``base_seed + p``, so a computed draw is the same draw). A noise node is rejected
    # after a few exceedances instead of all ``n_permutations`` scans. prange over (node, permutation) PAIRS of a chunk, not nodes: the shallow BFS levels hold
    # one or two nodes (the root level exactly one, and it is the LARGEST node).
    q_idx = min(math.ceil((1.0 - alpha) * n_permutations) - 1, n_permutations - 1)
    q_idx = max(0, q_idx)
    m_allowed = n_permutations - 1 - q_idx
    n_reach = np.zeros(n_nodes, dtype=np.int64)
    n_below = np.zeros(n_nodes, dtype=np.int64)
    decided = np.zeros(n_nodes, dtype=np.bool_)
    chunk = _PERM_CHUNK
    p0 = 0
    while p0 < n_permutations:
        p1 = min(n_permutations, p0 + chunk)
        width = p1 - p0
        live = np.flatnonzero(~decided)
        if live.size == 0:
            break
        null_chunk = np.empty((live.size, width), dtype=np.float64)  # Intentional float64: null-gain accumulator for the MDLP permutation test
        for k in numba.prange(live.size * width):
            li = k // width
            p = p0 + (k - li * width)
            node = live[li]
            ni = node_sizes[node]
            x_i = x_padded[node, :ni]
            y_perm = np.empty(ni, dtype=y_padded.dtype)
            shuffle_labels_into(y_padded[node, :ni], y_perm, base_seeds[node] + p)
            _, g, _, _, _ = _mdlp_best_split_njit(x_i, y_perm, n_classes_arr[node], min_split_size)
            null_chunk[li, k - li * width] = g if g > 0.0 else 0.0
        for li in range(live.size):
            node = live[li]
            gain = node_gains[node]
            for t in range(width):
                if null_chunk[li, t] < gain:
                    n_below[node] += 1
                else:
                    n_reach[node] += 1
            if n_reach[node] > m_allowed:
                decided[node] = True  # rejected
            elif n_below[node] >= q_idx + 1:
                decided[node] = True
                accept[node] = True
        p0 = p1
    return accept


def _decide_pending_level(pending_permutation: list, min_split_size: int, n_permutations: int) -> None:
    """Batch every node one BFS level deferred to the permutation branch into a single njit call and accept the nodes it passes."""
    max_n = max(len(p[0]) for p in pending_permutation)
    n_nodes = len(pending_permutation)
    x_padded = np.zeros((n_nodes, max_n), dtype=np.float64)  # Intentional float64: padded per-node operand; kernel contract is float64
    y_padded = np.zeros((n_nodes, max_n), dtype=np.int64)
    node_sizes = np.empty(n_nodes, dtype=np.int64)
    node_gains = np.empty(n_nodes, dtype=np.float64)  # Intentional float64: per-node gain accumulator
    n_classes_arr = np.empty(n_nodes, dtype=np.int64)
    base_seeds = np.empty(n_nodes, dtype=np.int64)
    # Bonferroni alpha can differ per node (depth-decay) but is uniform within one BFS level
    # (every pending node here shares the same `depth`), so a single scalar alpha per batch call
    # is correct; assert the invariant defensively rather than silently averaging wrong alphas.
    _alphas = {p[6] for p in pending_permutation}
    if not (len(_alphas) == 1):
        raise AssertionError("BFS level batch: nodes at the same depth must share the same alpha")
    _batch_alpha = next(iter(_alphas))
    for i, (_x_i, _y_i, _nc_i, gain_i, seed_i, _accept_fn, _a) in enumerate(pending_permutation):
        ni = len(_x_i)
        x_padded[i, :ni] = _x_i
        y_padded[i, :ni] = _y_i
        node_sizes[i] = ni
        node_gains[i] = gain_i
        n_classes_arr[i] = _nc_i
        base_seeds[i] = seed_i
    # One thread at a time inside the prange region; see mlframe._numba_parallel_guard.
    with parallel_kernel_entry():
        accepts = _mdlp_permutation_batch_njit(
            x_padded, y_padded, node_sizes, node_gains, n_classes_arr, min_split_size, n_permutations, base_seeds, _batch_alpha,
        )
    for i, (_x_i, _y_i, _nc_i, _gain_i, _seed_i, _accept_fn, _a) in enumerate(pending_permutation):
        if accepts[i]:
            _accept_fn()


def _mdlp_recurse_validated_bfs(
    x: np.ndarray,
    y: np.ndarray,
    min_split_size: int,
    max_depth: int,
    alpha: float,
    n_permutations: int,
    seed: int,
    bonferroni: bool,
    tree_wide_alpha: "float | None",
) -> list:
    """Level-order (BFS) twin of :func:`_mdlp_recurse_validated`: batches every level's
    permutation-fallback significance tests into ONE ``_mdlp_permutation_batch_njit`` call instead of
    one Python-level ``_split_significant`` dispatch per node.

    ``_mdlp_recurse_validated`` (DFS) was the #1 mlframe hotspot by tottime in a multiclass 2M-row
    cProfile even after ``_permutation_null_gain_njit`` was itself parallelised
    (per-node permutations across cores) -- 28.6s tottime / 3614 calls, because the recursion still
    dispatches one Python-level significance test PER NODE (3169 calls to ``_split_significant``
    alone), each paying its own GIL-bound njit-call overhead even though the underlying kernel is
    nogil. Nodes at the SAME recursion depth are mutually independent once their parent's split is
    known (the tree only branches downward), so batching across a whole LEVEL removes that per-node
    Python round-trip for the permutation branch -- the branch that actually dominates the cost.

    Returns the SAME ``splits`` list :func:`_mdlp_recurse_validated` would produce, as a SET (order is
    irrelevant: ``mdlp_bin_edges_validated`` sorts the final edges either way), not necessarily in the
    same insertion order -- callers must not depend on ``splits``' order (none do; verified against
    every call site)."""
    splits: list = []
    # frontier: list of (x_node, y_node, depth, counts_parent_or_None, node_seed_base)
    frontier = [(x, y, 0, None, seed)]
    while frontier:
        next_frontier: list = []
        # Pass 1: best-split search + analytic-path resolution for every node at this level (cheap,
        # O(1) or O(n) njit calls -- NOT the cost driver, stays a Python loop over nodes).
        pending_permutation: list = []  # (x_i, y_i, n_classes, gain, seed_i, left_x, left_y, right_x, right_y, best_split, depth)
        for x_node, y_node, depth, counts_parent, node_seed in frontier:
            n = len(x_node)
            if n < 2 * min_split_size or depth >= max_depth:
                continue
            if counts_parent is None:
                present = _present_classes(y_node)
            else:
                present = np.flatnonzero(counts_parent)
            n_classes_full = present.size
            if n_classes_full <= 1:
                continue
            if present[0] != 0 or present[-1] != n_classes_full - 1:
                y_compact = np.searchsorted(present, y_node).astype(np.int64)
            else:
                y_compact = y_node
            best_idx, best_gain, _h_full, _n_l, _n_r = _mdlp_best_split_njit(x_node, y_compact, int(n_classes_full), min_split_size)
            if best_idx < 0 or best_gain <= 0.0:
                continue
            best_split = _edge_between(x_node[best_idx], x_node[best_idx + 1])
            if tree_wide_alpha is not None:
                _alpha = tree_wide_alpha
            else:
                _alpha = alpha / (2.0**depth) if bonferroni else alpha
            n_candidates = _count_candidates_njit(x_node, y_compact, min_split_size)
            _node_seed = node_seed + depth * 7919 + int(best_idx)

            # Captured as default-arg values (NOT closure-by-reference) since ``_accept_node`` may be
            # invoked much later (Pass 2, after this ``for`` loop has moved on to -- or finished --
            # later iterations); Python closures over a loop variable are late-binding, so without
            # this every deferred node would silently build its children from the LAST iteration's
            # values instead of its own.
            def _accept_node(
                x_node=x_node,
                y_compact=y_compact,
                best_split=best_split,
                depth=depth,
                best_idx=best_idx,
                n_classes_full=n_classes_full,
                next_frontier=next_frontier,
            ):
                """Build the two child nodes and record the accepted split (shared by both the analytic and batched-permutation accept paths)."""
                left_mask_idx = best_idx + 1
                y_left = y_compact[:left_mask_idx]
                y_right = y_compact[left_mask_idx:]
                counts_left_dense = np.bincount(y_left, minlength=int(n_classes_full)).astype(np.int64)
                counts_right_dense = np.bincount(y_right, minlength=int(n_classes_full)).astype(np.int64)
                splits.append(float(best_split))
                next_frontier.append((x_node[:left_mask_idx], y_compact[:left_mask_idx], depth + 1, counts_left_dense, seed))
                next_frontier.append((x_node[left_mask_idx:], y_compact[left_mask_idx:], depth + 1, counts_right_dense, seed))

            if analytic_null_applicable(n, 2, n_classes_full):
                _, p_value_raw = analytic_mi_null(float(best_gain), int(n), 2, int(n_classes_full))
                p_value = min(1.0, p_value_raw * max(1, int(n_candidates)))
                if p_value < _alpha:
                    _accept_node()
                continue
            # Deferred to the batched permutation pass below.
            pending_permutation.append((x_node, y_compact, n_classes_full, best_gain, _node_seed, _accept_node, _alpha))

        # Pass 2: ONE batched njit call for every node this level deferred to the permutation branch.
        if pending_permutation:
            _decide_pending_level(pending_permutation, min_split_size, n_permutations)

        frontier = next_frontier
    return splits


def _mdlp_recurse_validated(
    x: np.ndarray,
    y: np.ndarray,
    splits: list,
    depth: int,
    min_split_size: int,
    max_depth: int,
    alpha: float,
    n_permutations: int,
    seed: int,
    bonferroni: bool,
    counts_parent: "np.ndarray | None" = None,
    tree_wide_alpha: "float | None" = None,
) -> None:
    """Same recursion shape as ``_mdlp_recurse_njit`` (candidate search unchanged), but the accept test
    is swapped for the significance gate in ``_split_significant`` instead of ``_mdlp_pass_threshold_njit``.

    ``tree_wide_alpha``, when not ``None``, overrides ``bonferroni``'s depth-decay with a single fixed
    alpha shared by every node in the tree (see ``mdlp_bin_edges_validated``'s ``tree_wide_bonferroni``
    for how it's derived) - mutually exclusive with the depth-decay mode, never both applied at once.
    """
    n = len(x)
    if n < 2 * min_split_size or depth >= max_depth:
        return
    if counts_parent is None:
        present = _present_classes(y)
    else:
        present = np.flatnonzero(counts_parent)
    n_classes_full = present.size
    if n_classes_full <= 1:
        return
    if present[0] != 0 or present[-1] != n_classes_full - 1:
        y_compact = np.searchsorted(present, y).astype(np.int64)
    else:
        y_compact = y
    best_idx, best_gain, _h_full, _n_l, _n_r = _mdlp_best_split_njit(x, y_compact, int(n_classes_full), int(min_split_size))
    if best_idx < 0 or best_gain <= 0.0:
        return
    best_split = _edge_between(x[best_idx], x[best_idx + 1])
    # Depth-adjusted alpha (Bonferroni over the exponentially-growing candidate-node count per level) is
    # OPTIONAL (default off, benched both ways below) - classic ChiMerge/Chi2 use a single fixed
    # significance level per decision, not a multiplicity correction across the whole recursion tree.
    # This is SEPARATE from (and stacks with) the mandatory per-node candidate-count Bonferroni inside
    # ``_split_significant`` - that one corrects for the max-over-cut-points selection effect within a
    # single node and is not optional (see that function's docstring for the empirical justification).
    if tree_wide_alpha is not None:
        _alpha = tree_wide_alpha
    else:
        _alpha = alpha / (2.0**depth) if bonferroni else alpha
    n_candidates = _count_candidates_njit(x, y_compact, min_split_size)
    accept, _p_value, _path = _split_significant(
        best_gain, n, n_classes_full, x, y_compact, min_split_size, _alpha, n_permutations,
        seed + depth * 7919 + int(best_idx), n_candidates, force_permutation=False,
    )
    if not accept:
        return
    left_mask_idx = best_idx + 1
    y_left = y_compact[:left_mask_idx]
    y_right = y_compact[left_mask_idx:]
    counts_left_dense = np.bincount(y_left, minlength=int(n_classes_full)).astype(np.int64)
    counts_right_dense = np.bincount(y_right, minlength=int(n_classes_full)).astype(np.int64)
    splits.append(float(best_split))
    _mdlp_recurse_validated(
        x[:left_mask_idx], y_compact[:left_mask_idx], splits, depth + 1, min_split_size, max_depth,
        alpha, n_permutations, seed, bonferroni, counts_left_dense, tree_wide_alpha,
    )
    _mdlp_recurse_validated(
        x[left_mask_idx:], y_compact[left_mask_idx:], splits, depth + 1, min_split_size, max_depth,
        alpha, n_permutations, seed, bonferroni, counts_right_dense, tree_wide_alpha,
    )


def mdlp_bin_edges_validated(
    x: np.ndarray,
    y: np.ndarray,
    *,
    min_split_size: int = 5,
    max_depth: int = 8,
    max_y_classes: int = 64,
    y_pseudo_classes: int = 16,
    alpha: float = 0.05,
    n_permutations: int = 30,
    bonferroni: bool = False,
    tree_wide_bonferroni: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Significance-gated MDLP (research prototype). Same y-quantization / NaN-handling / dtype
    contract as ``mdlp_bin_edges`` (deliberately duplicated rather than imported, to keep this
    prototype fully separate from the in-flight production file per this session's file-ownership
    convention); only the accept-test inside the recursion differs. Returns sorted edges including
    ``-inf``/``+inf`` sentinels, same as ``mdlp_bin_edges``.

    Args:
        x: the 1-D numeric column to bin.
        y: the discrete target used to supervise the split search.
        min_split_size: minimum samples on either side of a candidate split.
        max_depth: maximum recursive split depth.
        max_y_classes: cardinality cap on ``y`` before it is treated as too wide to bin against.
        y_pseudo_classes: how many quantile pseudo-classes a ``y`` above that cap is discretised into (16, as in ``mdlp``: held-out MI of the binned column equal or higher and the search 2.5-4x faster than 64
            classes, ``supervised_binning.mdlp_bin_edges``; on the F2 profiles and the cls / reg benchmark the 64-class variant was not better, 9 of 15 against 13 of 15 compounds recovered).
        alpha: significance threshold for the permutation-null split-acceptance test.
        n_permutations: permutation-null draws used to test each candidate split.
        bonferroni: Depth-decay correction ``alpha / 2**depth`` - assumes a perfectly balanced
            binary tree (exactly ``2**depth`` nodes at depth ``d``), which the data-dependent
            recursion here rarely produces exactly, so it over- or under-corrects depending on
            actual tree shape. Mutually exclusive with ``tree_wide_bonferroni`` (that one wins if
            both are set).
        tree_wide_bonferroni: Data-independent, provably-conservative alternative: divides ``alpha``
            once by ``max(1, n // min_split_size)``, the maximum possible number of internal nodes
            ANY binary tree over ``n`` rows can have when every leaf needs at least ``min_split_size``
            rows (a tree with ``L`` leaves has exactly ``L - 1`` internal nodes, and ``L <=
            n // min_split_size``) - true regardless of how the actual (data-dependent) recursion
            shape turns out, so this alpha is valid for every node without a two-pass count of the
            real tree. Strictly more conservative than the true tree-wide FWER bound (uses the size
            bound rather than the exact node count actually visited), by design - see
            ``_benchmarks/bench_mdlp_adversarial_suite.py``'s multi-comparisons-defeat sweep for the
            measured empirical tree-wide false-discovery rate under this mode vs depth-decay vs off.
        seed: RNG seed for the permutation draws.

    Returns:
        Sorted 1-D array of bin edges including the ``-inf`` and ``+inf`` sentinels, as ``mdlp_bin_edges`` does.
    """
    x = np.asarray(x).ravel()
    _y_arr = np.asarray(y).ravel()
    if _y_arr.dtype.kind in ("O", "U", "S") or _y_arr.dtype.name in ("category", "string", "object"):
        try:
            import pandas as _pd
            _y_arr, _ = _pd.factorize(_y_arr, sort=True)
        except Exception as e:
            logger.warning("pandas factorize failed, result degraded to np.unique class codes: %s", e)
            _uniq, _y_arr = np.unique(_y_arr, return_inverse=True)
    else:
        _y_finite = _y_arr[np.isfinite(_y_arr)] if _y_arr.dtype.kind == "f" else _y_arr
        if _y_finite.size and int(np.unique(_y_finite).size) > int(max_y_classes):
            _q = np.linspace(0.0, 1.0, max(2, min(int(max_y_classes), int(y_pseudo_classes))) + 1)[1:-1]
            _y_edges = np.unique(np.quantile(_y_finite, _q))
            _y_arr = np.searchsorted(_y_edges, _y_arr, side="right")
    if len(x) != len(_y_arr):
        raise ValueError(f"len(x)={len(x)} != len(y)={len(_y_arr)}")
    # mirrors mdlp_bin_edges' fix - fold y's finiteness into the mask
    # (only meaningful while _y_arr is still float) BEFORE the int64 cast, so a NaN in a continuous y
    # with too few distinct finite values to trigger the quantile-rebucketing branch above is dropped
    # instead of becoming a platform-defined garbage class label.
    _finite_mask = np.isfinite(x)
    if _y_arr.dtype.kind == "f":
        _finite_mask &= np.isfinite(_y_arr)
    if not _finite_mask.all():
        x = x[_finite_mask]
        _y_arr = _y_arr[_finite_mask]
    y_i = _integer_class_codes(_y_arr)
    if x.size == 0:
        return np.array([-np.inf, np.inf], dtype=np.float64)  # Intentional float64: empty split-edge vector keeps the float64 edge contract
    x, y_i = _dedupe_xy(x, y_i)
    sorter = np.argsort(x)
    x_sorted = np.ascontiguousarray(x[sorter].astype(np.float64))  # Intentional float64: sorted operand for the MDLP split, compared at full precision
    y_sorted = np.ascontiguousarray(y_i[sorter])
    tree_wide_alpha = float(alpha) / max(1, x_sorted.size // int(min_split_size)) if tree_wide_bonferroni else None
    splits = _mdlp_recurse_validated_bfs(
        x_sorted, y_sorted, int(min_split_size), int(max_depth), float(alpha), int(n_permutations), int(seed), bool(bonferroni), tree_wide_alpha,
    )
    splits.sort()
    edges = np.concatenate([[-np.inf], np.asarray(splits, dtype=np.float64), [np.inf]])  # Intentional float64: split-edge output contract
    return edges


# =============================================================================
# Genuine out-of-sample (held-out fold) validated splitting - additional variant,
# NOT the default (see ``mdlp_bin_edges_oos_validated`` docstring for why).
# =============================================================================


def _holdout_gain(x_holdout: np.ndarray, y_holdout_c: np.ndarray, best_split: float, n_classes_full: int, val_min_split_size: int):
    """Compute the SAME weighted-entropy-reduction statistic as the training scan, but on an
    independent held-out row set, at the FIXED cut point the training portion already chose (no
    re-search here - that is what makes this a genuine OOS check rather than another in-sample
    max-over-candidates search). Rows whose label was never seen in the training node (``y_holdout_c
    == -1``, stamped by the caller) are dropped - they carry no information about whether train's
    class-space cut generalizes. Returns ``(gain, n_l, n_r)``; ``gain`` is ``-1.0`` if either side
    is smaller than ``val_min_split_size`` after dropping unseen-label rows (can't confirm
    generalization on too few held-out rows -> caller treats this as a reject, the conservative
    choice). ``val_min_split_size`` is a SEPARATE floor from the train-side ``min_split_size`` -
    a node with plenty of train rows can still have too few holdout rows to trust (the holdout
    fraction is fixed once at the top level, so it shrinks along with the node as recursion
    deepens, independently of how strict the train-side floor is).
    """
    keep = y_holdout_c >= 0
    if not np.any(keep):
        return -1.0, 0, 0
    xh = x_holdout[keep]
    yh = y_holdout_c[keep]
    left = xh <= best_split
    n_l, n_r = int(left.sum()), int((~left).sum())
    if n_l < val_min_split_size or n_r < val_min_split_size:
        return -1.0, n_l, n_r
    counts_total = np.bincount(yh, minlength=n_classes_full).astype(np.int64)
    counts_left = np.bincount(yh[left], minlength=n_classes_full).astype(np.int64)
    counts_right = counts_total - counts_left
    n = n_l + n_r
    h_full = float(_entropy_from_counts_njit(counts_total, n))
    h_left = float(_entropy_from_counts_njit(counts_left, n_l))
    h_right = float(_entropy_from_counts_njit(counts_right, n_r))
    h_split = (n_l * h_left + n_r * h_right) / n
    return h_full - h_split, n_l, n_r


def _mdlp_recurse_oos_validated(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_holdout: np.ndarray,
    y_holdout: np.ndarray,
    splits: list,
    depth: int,
    min_split_size: int,
    max_depth: int,
    oos_tolerance: float,
    counts_parent: "np.ndarray | None" = None,
    present_parent: "np.ndarray | None" = None,
    val_min_split_size: "int | None" = None,
) -> None:
    """A candidate split is found on ``x_train``/``y_train`` exactly as the in-sample path does
    (single best-gain search via ``_mdlp_best_split_njit``), but is only ACCEPTED if the SAME cut
    point, re-evaluated on the independent ``x_holdout``/``y_holdout`` at that node, still shows a
    gain that is both positive and at least ``oos_tolerance`` fraction of the training gain - i.e.
    the split's apparent value must hold up on data it was not chosen from, not merely look
    significant on the data that produced it. Both train and holdout subsets are partitioned by the
    accepted cut and recursed on independently (holdout rows never influence the NEXT node's search
    either - generalization is checked fresh at every node, mirroring nested/repeated-holdout CV
    rather than a single train/test split re-used for the whole tree).

    Deliberately implemented as a single train/holdout split rather than k-fold: MDLP's recursion
    already multiplies cost by the number of nodes visited, and repeating the whole recursive search
    k times (or even just re-searching per fold at every node) would multiply the ALREADY 20-80x
    validated-split cost by another factor of k for comparatively little benefit ("fit once, check
    generalization once" is already a meaningfully different bar than the in-sample tests above);
    if this variant proves worth it, k-fold is a natural but separately-costed follow-up.
    """
    n = len(x_train)
    if n < 2 * min_split_size or depth >= max_depth:
        return
    _val_min_split_size = min_split_size if val_min_split_size is None else val_min_split_size
    # The recursive call sites always pass both
    # present_parent and counts_parent together, or neither - the dropped `present_parent if
    # counts_parent is None else ...` branch handled a (present_parent is not None, counts_parent is
    # None) combination that never actually occurs, so it was dead and mildly confusing.
    if present_parent is None:
        present = np.unique(y_train)
    else:
        assert counts_parent is not None  # call sites always pass both together, or neither
        present = np.flatnonzero(counts_parent)
    n_classes_full = present.size
    if n_classes_full <= 1:
        return
    if present[0] != 0 or present[-1] != n_classes_full - 1:
        y_train_c = np.searchsorted(present, y_train).astype(np.int64)
    else:
        y_train_c = y_train
    best_idx, best_gain, _h_full, _n_l, _n_r = _mdlp_best_split_njit(x_train, y_train_c, int(n_classes_full), int(min_split_size))
    if best_idx < 0 or best_gain <= 0.0:
        return
    best_split = _edge_between(x_train[best_idx], x_train[best_idx + 1])

    # Map holdout labels into the SAME class space as train; labels train never saw are stamped -1
    # (dropped by ``_holdout_gain`` - they carry no evidence about whether train's cut generalizes).
    idx = np.searchsorted(present, y_holdout)
    idx_clipped = np.clip(idx, 0, n_classes_full - 1)
    match = present[idx_clipped] == y_holdout
    y_holdout_c = np.where(match, idx_clipped, -1)

    oos_gain, oos_nl, oos_nr = _holdout_gain(x_holdout, y_holdout_c, best_split, int(n_classes_full), int(_val_min_split_size))
    if oos_gain <= 0.0:
        return
    # BUG FOUND AND FIXED DURING THIS PROTOTYPE'S OWN A/B: a relative-only bar
    # (``oos_gain >= oos_tolerance * best_gain``) has NO absolute floor, so as recursion deepens
    # and ``best_gain`` shrinks towards the noise scale, an arbitrarily tiny (and therefore easy-
    # to-pass-by-chance) holdout gain clears the bar - measured to produce MORE splits (~50+) on
    # a 2-true-breakpoint synthetic than the in-sample significance-gated default (which correctly
    # found exactly 2). The analytic Miller-Madow null-mean bias ``(Bx-1)(By-1)/(2*N_holdout)`` -
    # ``analytic_mi_null``'s first return value - is a valid absolute noise floor REGARDLESS of
    # whether the dense-cell chi-square approximation itself is applicable (the bias term alone
    # does not need the same sparsity/large-n safe condition its p-value does), so requiring
    # BOTH the relative bar and this absolute floor closes the hole without reintroducing a
    # multiple-comparison correction (only ONE fixed cut is being confirmed here, not searched).
    n_oos = oos_nl + oos_nr
    _null_mean, _ = analytic_mi_null(oos_gain, n_oos, 2, int(n_classes_full))
    if oos_gain <= _null_mean or oos_gain < oos_tolerance * best_gain:
        return  # split does not generalize to the held-out fold -> reject regardless of in-sample gain

    left_mask_idx = best_idx + 1
    y_train_left = y_train_c[:left_mask_idx]
    y_train_right = y_train_c[left_mask_idx:]
    counts_left_dense = np.bincount(y_train_left, minlength=int(n_classes_full)).astype(np.int64)
    counts_right_dense = np.bincount(y_train_right, minlength=int(n_classes_full)).astype(np.int64)
    holdout_left = x_holdout <= best_split
    splits.append(float(best_split))
    _mdlp_recurse_oos_validated(
        x_train[:left_mask_idx], y_train_left, x_holdout[holdout_left], y_holdout_c[holdout_left], splits,
        depth + 1, min_split_size, max_depth, oos_tolerance, counts_left_dense, present, _val_min_split_size,
    )
    _mdlp_recurse_oos_validated(
        x_train[left_mask_idx:], y_train_right, x_holdout[~holdout_left], y_holdout_c[~holdout_left], splits,
        depth + 1, min_split_size, max_depth, oos_tolerance, counts_right_dense, present, _val_min_split_size,
    )


def mdlp_bin_edges_oos_validated(
    x: np.ndarray,
    y: np.ndarray,
    *,
    min_split_size: int = 5,
    val_min_split_size: "int | None" = None,
    max_depth: int = 8,
    max_y_classes: int = 64,
    y_pseudo_classes: int = 16,
    oos_tolerance: float = 0.3,
    holdout_frac: float = 0.3,
    seed: int = 0,
) -> np.ndarray:
    """Genuine out-of-sample-validated MDLP variant: every candidate split is chosen on a TRAIN
    fold and only accepted if its gain, re-computed on an independent HOLDOUT fold at the SAME cut
    point, is positive and within ``oos_tolerance`` of the training gain. Added specifically to
    check whether true OOS validation catches anything the in-sample significance-gated default
    (``mdlp_bin_edges``/``_mdlp_recurse_validated``) misses - see the module docstring's
    methodology note and ``_benchmarks/bench_mdlp_validated_split_suite.py`` for the A/B.

    NOT wired into ``mdlp_bin_edges`` - this is a research variant, evaluated alongside the
    in-sample significance-gated default rather than replacing it (see the bench suite's findings
    for whether it earns production wiring). Same y-quantization / NaN-handling contract as
    ``mdlp_bin_edges`` (duplicated, not imported, for the same file-ownership reason as
    ``mdlp_bin_edges_validated`` above).

    Args:
        x: the 1-D numeric column to bin.
        y: the discrete target used to supervise the split search.
        min_split_size: minimum train-side samples on either side of a candidate split.
        val_min_split_size: Floor on holdout-side samples per child node, separate from the
            train-side ``min_split_size`` - defaults to ``min_split_size`` when not given (a split
            confirmed on too few held-out rows on one side is not meaningfully validated even if
            the train side comfortably clears its own floor).
        max_depth: maximum recursive split depth.
        max_y_classes: cardinality cap on ``y`` before it is treated as too wide to bin against.
        y_pseudo_classes: how many quantile pseudo-classes a ``y`` above that cap is discretised into (16, as in ``mdlp``: held-out MI of the binned column equal or higher and the search 2.5-4x faster than 64
            classes, ``supervised_binning.mdlp_bin_edges``; on the F2 profiles and the cls / reg benchmark the 64-class variant was not better, 9 of 15 against 13 of 15 compounds recovered).
        oos_tolerance: Minimum fraction of the training gain the SAME cut must reproduce on the
            held-out fold to be accepted. ``0.3`` is a forgiving generalization bar (noise alone
            would rarely reproduce even 30% of an in-sample-optimized gain); raise for a stricter
            criterion.
        holdout_frac: Fraction of rows set aside as the single held-out fold. ``0.3`` balances
            leaving enough rows in each fold as the recursion narrows to small nodes.
        seed: RNG seed for the train/holdout split.

    Returns:
        Sorted 1-D array of bin edges including the ``-inf`` and ``+inf`` sentinels, as ``mdlp_bin_edges`` does.
    """
    x = np.asarray(x).ravel()
    _y_arr = np.asarray(y).ravel()
    if _y_arr.dtype.kind in ("O", "U", "S") or _y_arr.dtype.name in ("category", "string", "object"):
        try:
            import pandas as _pd
            _y_arr, _ = _pd.factorize(_y_arr, sort=True)
        except Exception as e:
            logger.warning("pandas factorize failed, result degraded to np.unique class codes: %s", e)
            _uniq, _y_arr = np.unique(_y_arr, return_inverse=True)
    else:
        _y_finite = _y_arr[np.isfinite(_y_arr)] if _y_arr.dtype.kind == "f" else _y_arr
        if _y_finite.size and int(np.unique(_y_finite).size) > int(max_y_classes):
            _q = np.linspace(0.0, 1.0, max(2, min(int(max_y_classes), int(y_pseudo_classes))) + 1)[1:-1]
            _y_edges = np.unique(np.quantile(_y_finite, _q))
            _y_arr = np.searchsorted(_y_edges, _y_arr, side="right")
    if len(x) != len(_y_arr):
        raise ValueError(f"len(x)={len(x)} != len(y)={len(_y_arr)}")
    # mirrors mdlp_bin_edges' fix - fold y's finiteness into the mask
    # (only meaningful while _y_arr is still float) BEFORE the int64 cast, so a NaN in a continuous y
    # with too few distinct finite values to trigger the quantile-rebucketing branch above is dropped
    # instead of becoming a platform-defined garbage class label.
    _finite_mask = np.isfinite(x)
    if _y_arr.dtype.kind == "f":
        _finite_mask &= np.isfinite(_y_arr)
    if not _finite_mask.all():
        x = x[_finite_mask]
        _y_arr = _y_arr[_finite_mask]
    y_i = _integer_class_codes(_y_arr)
    if x.size == 0:
        return np.array([-np.inf, np.inf], dtype=np.float64)  # Intentional float64: empty split-edge vector keeps the float64 edge contract

    # Confirmed by direct reproduction (the exact
    # duplicate-row fixture from test_duplicate_rows_do_not_over_split_pure_noise) that this function DID
    # over-split on exact-duplicate rows (pure noise at dup_rate 0/10/50/90% gave 1/4/6/12 bins pre-fix).
    # Deduping only the TRAIN fold after the split was NOT sufficient: an original row and its exact
    # duplicate can land on OPPOSITE sides of the random train/holdout partition, so the identical (x, y)
    # pair leaks across the split - the "held-out" gain then genuinely (not spuriously) reproduces the
    # train gain for that duplicated point, defeating the whole OOS-generalization check. The correct fix
    # is to dedupe the FULL (x, y) array ONCE, before the train/holdout split even happens (mirroring
    # mdlp_bin_edges_validated's dedupe-before-any-partitioning discipline), so no duplicate can ever
    # straddle the train/holdout boundary in the first place.
    x, y_i = _dedupe_xy(x, y_i)

    rng = np.random.default_rng(seed)
    n = x.size
    perm = rng.permutation(n)
    n_holdout = max(1, round(holdout_frac * n))
    holdout_idx, train_idx = perm[:n_holdout], perm[n_holdout:]
    x_train_raw, y_train_raw = x[train_idx], y_i[train_idx]
    x_holdout, y_holdout = x[holdout_idx], y_i[holdout_idx]

    sorter = np.argsort(x_train_raw)
    x_train_sorted = np.ascontiguousarray(x_train_raw[sorter].astype(np.float64))  # Intentional float64: sorted operand for the MDLP split, compared at full precision
    y_train_sorted = np.ascontiguousarray(y_train_raw[sorter])

    splits: list = []
    _mdlp_recurse_oos_validated(
        x_train_sorted, y_train_sorted, np.asarray(x_holdout, dtype=np.float64), y_holdout,  # Intentional float64: holdout operand for the MDLP split, compared at full precision
        splits, 0, int(min_split_size), int(max_depth), float(oos_tolerance),
        val_min_split_size=(None if val_min_split_size is None else int(val_min_split_size)),
    )
    splits.sort()
    edges = np.concatenate([[-np.inf], np.asarray(splits, dtype=np.float64), [np.inf]])  # Intentional float64: split-edge output contract
    return edges


def edges_fayyad_irani_validated(
    x: np.ndarray,
    y: np.ndarray,
    *,
    val_frac: float = 0.3,
    max_depth: int = 8,
    min_split_size: int = 5,
    val_min_split_size: int = 5,
    random_state: "int | np.random.Generator | None" = None,
) -> np.ndarray:
    """``_adaptive_nbins.per_feature_edges``-compatible wrapper: returns INNER edges only.

    Delegates to ``mdlp_bin_edges_oos_validated`` (the genuine held-out-fold-validated variant
    above) rather than reimplementing a separate simpler holdout check: an earlier, independently
    developed prototype under this same name used a cruder "positive gain on holdout" accept test
    with no absolute noise floor (just ``gain_val > 0``, which a purely-noise column clears roughly
    half the time by chance); ``mdlp_bin_edges_oos_validated`` supersedes it with both a relative
    tolerance bar AND an absolute Miller-Madow floor (see that function's own bug-fix note), so this
    wrapper exists purely to keep ``per_feature_edges``'s ``"fayyad_irani_validated"`` dispatch
    working against the stronger implementation without touching the caller.
    """
    seed = 0 if random_state is None else (int(random_state) if isinstance(random_state, (int, np.integer)) else int(random_state.integers(0, 2**31 - 1)))
    full_edges = mdlp_bin_edges_oos_validated(
        np.asarray(x), np.asarray(y),
        min_split_size=min_split_size, val_min_split_size=val_min_split_size, max_depth=max_depth,
        holdout_frac=val_frac, seed=seed,
    )
    if full_edges.size <= 2:
        return np.array([], dtype=np.float64)  # Intentional float64: empty split-edge vector keeps the float64 edge contract
    inner = full_edges[1:-1]
    inner = inner[np.isfinite(inner)]
    return np.asarray(inner, dtype=np.float64)  # Intentional float64: split-edge output contract
