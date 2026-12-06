"""Supervised discretisation methods (no leak when fit on train, applied to val).

Two backends:

* ``mdlp_bin_edges`` - Fayyad-Irani 1993 entropy-based recursive splits. No ``n_bins`` hyperparameter; splits are chosen via the MDL
  principle. Simple pure-numpy implementation.
* ``optimal_bin_edges`` - thin wrapper around ``optbinning.OptimalBinning`` (already a project dep). Production-grade, supports
  monotonic constraints + IV-based feature pre-selection.

Both produce ``bin_edges`` that the downstream ``np.searchsorted`` / ``np.digitize`` chain can consume identically to the unsupervised
paths in ``discretization.py``.

Leak-safe usage pattern::

    edges = mdlp_bin_edges(X_train[:, j], y_train)        # fit on train
    binned_train = np.searchsorted(edges[1:-1], X_train[:, j])
    binned_val   = np.searchsorted(edges[1:-1], X_val[:, j])

The helper does not call ``y`` on the val rows, so passing the same edges to both train and val is leak-safe.
"""

from __future__ import annotations

import logging
import math

import threading

import numpy as np
from numba import njit, prange

from ._internals import _entropy_from_counts_njit
from ._numba_utils_split_edge import _edge_between
from mlframe.feature_selection.filters._lazy_host_codes import size_of
from mlframe.feature_selection.filters.discretization.shared import sort_xy

logger = logging.getLogger(__name__)


_ENCODE_MEMO_LOCK = threading.Lock()
_ENCODE_MEMO: "dict" = {}  # the last encoded target: {"key": (content hash, shape, dtype, settings), "out": (labels, depth)}


def integer_class_codes(y: np.ndarray) -> np.ndarray:
    """The target as int64 class codes. An integer-valued target keeps its values; a float target with NON-integer values (for example 0.1 .. 0.9) gets dense codes 0..K-1 of its distinct values.

    ``astype(np.int64)`` alone truncates 0.1 .. 0.9 to 0, which turns the target into one class and the split search into a no-op: one bin, no warning (AUD23-60, reproduced 2026-11-23).
    """
    y = np.asarray(y)
    if y.dtype.kind != "f":
        return y.astype(np.int64)
    finite = np.isfinite(y)
    if not finite.any() or np.all(np.mod(y[finite], 1.0) == 0.0):
        return y.astype(np.int64)
    codes = np.zeros(y.shape, dtype=np.int64)
    _, inverse = np.unique(y[finite], return_inverse=True)
    codes[finite] = inverse.ravel()
    return codes


def _encode_mdlp_target(y, max_y_classes, fast_mode, y_pseudo_classes, max_depth):
    """:func:`_encode_mdlp_target_uncached`, remembered for the last target object: the edge pool calls it once per column with the same ``y`` (a sort and a
    quantile of the whole target per column, 0.63 thread-s of a 0.40 s 30-column binning at 100000 rows). The memo is keyed on the target's content and hands
    out a copy of the labels, so a caller cannot change the remembered ones; object targets (strings, categories) are encoded each time."""
    arr = np.asarray(y)
    if arr.dtype.kind in ("O", "U", "S"):
        return _encode_mdlp_target_uncached(y, max_y_classes, fast_mode, y_pseudo_classes, max_depth)
    from mlframe.utils.disk_cache import hash_array_content

    # keyed on the target's content (a hash of its bytes, ~0.1 ms at 100000 rows), so a target shuffled in place between calls is a different key
    key = (hash_array_content(np.ascontiguousarray(arr)), arr.shape, arr.dtype.str, int(max_y_classes), bool(fast_mode), int(y_pseudo_classes), int(max_depth))
    with _ENCODE_MEMO_LOCK:
        if _ENCODE_MEMO.get("key") == key:
            labels, depth = _ENCODE_MEMO["out"]
            return labels.copy(), depth
    labels, depth = _encode_mdlp_target_uncached(y, max_y_classes, fast_mode, y_pseudo_classes, max_depth)
    with _ENCODE_MEMO_LOCK:
        _ENCODE_MEMO.update(key=key, out=(np.asarray(labels).copy(), depth))
    return labels, depth


def _encode_mdlp_target_uncached(y, max_y_classes, fast_mode, y_pseudo_classes, max_depth):
    """Encode the MDLP target into integer class labels (factorize for non-numeric, quantile pseudo-classes above the cap); returns the labels and the possibly capped depth."""
    _y_arr = np.asarray(y).ravel()
    if _y_arr.dtype.kind in ("O", "U", "S") or _y_arr.dtype.name in (
        "category",
        "string",
        "object",
    ):
        try:
            import pandas as _pd_iter50

            _y_arr, _ = _pd_iter50.factorize(_y_arr, sort=True)
            if (_y_arr < 0).any():
                _y_arr = np.where(_y_arr < 0, np.nan, _y_arr).astype(np.float64)  # Intentional float64: the target carries NaN for masked classes, kept at double like the target path
        except Exception as e:
            logger.warning("pandas factorize failed, falling back to numpy-only label encode: %s", e)
            # Fallback: numpy-only label encode via unique.
            _uniq, _y_arr = np.unique(_y_arr, return_inverse=True)
    else:
        # Continuous / high-cardinality numeric y (typically a regression target):
        # quantile-discretize into a bounded number of pseudo-classes BEFORE the
        # int64 truncation below, which would otherwise fabricate one spurious
        # "class" per distinct truncated value (see ``max_y_classes`` docstring).
        _y_finite = _y_arr[np.isfinite(_y_arr)] if _y_arr.dtype.kind == "f" else _y_arr
        if _y_finite.size and int(np.unique(_y_finite).size) > int(max_y_classes):
            _n_pseudo = int(max_y_classes) if fast_mode else max(2, min(int(max_y_classes), int(y_pseudo_classes)))
            _q = np.linspace(0.0, 1.0, _n_pseudo + 1)[1:-1]
            _y_edges = np.unique(np.quantile(_y_finite, _q))
            _y_nonfinite = ~np.isfinite(_y_arr) if _y_arr.dtype.kind == "f" else None
            _y_arr = np.searchsorted(_y_edges, _y_arr, side="right")
            if _y_nonfinite is not None and _y_nonfinite.any():
                _y_arr = np.where(_y_nonfinite, np.nan, _y_arr).astype(np.float64)  # Intentional float64: the target carries NaN for masked classes, kept at double like the target path
            # This blunt depth cap now applies ONLY when ``fast_mode=True``.
            # The DEFAULT path (``fast_mode=False``) replaces the depth heuristic with a
            # per-split significance gate (``_mdlp_recurse_validated``) that decides, per
            # COLUMN and per NODE, whether the extra x-resolution reflects real signal
            # instead of applying one fixed ratio to every column regardless of its
            # actual signal depth - measured to both reject pure-noise splits (matches
            # the capped baseline, 1 bin) AND recover real signal the uniform cap
            # truncates (real wellbore GR: 450.4 vs 491.1 RMSE; GR_diff_5: 576.0 vs
            # 585.8 RMSE - see ``_mdlp_validated_split.py`` module docstring).
            if fast_mode:
                max_depth = min(int(max_depth), max(1, math.ceil(math.log2(int(max_y_classes)))))
    return _y_arr, max_depth


def _drop_nonfinite_xy(x: np.ndarray, y_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop rows where ``x`` (or a still-float ``y_arr``) is non-finite; returns ``x`` and ``y`` cast to int64 class labels."""
    # Drop NaN rows BEFORE
    # sorting. Pre-fix ``np.argsort(x)`` placed NaN at the tail; the
    # njit recursion then sliced ``x[best_idx+1:]`` and could include
    # the NaN tail, poisoning subsequent ``x[best_idx] + x[best_idx+1]``
    # midpoints and emitting literal NaN values into the ``splits``
    # list. Final ``edges = [-inf, ...sorted_splits..., +inf]`` then
    # contained NaN in the middle, violating the
    # ``np.searchsorted``-relies-on-sorted invariant downstream.
    # python backend and njit backend disagreed silently on NaN-bearing
    # inputs - docstring promises identical semantics. Filter NaN out
    # of both inputs once at the entry point (single-source-of-truth).
    #
    # this mask used to check ONLY ``x``. When ``y`` is a continuous
    # target with too FEW distinct finite values to trigger the quantile-rebucketing branch above
    # (so ``y_arr`` still holds raw floats here), a NaN in ``y`` survived this filter and then
    # ``.astype(np.int64)`` below turned it into a platform-defined garbage class label (typically
    # INT64_MIN) instead of being dropped or raising - a phantom "class" silently polluting every
    # entropy computation downstream. Fold ``y``'s finiteness into the SAME mask (only meaningful
    # when ``y_arr`` is still float; the factorize/quantise branches above never leave a NaN in an
    # already-integer ``y_arr``).
    _finite_mask = np.isfinite(x)
    if y_arr.dtype.kind == "f":
        _finite_mask &= np.isfinite(y_arr)
    if not _finite_mask.all():
        x = x[_finite_mask]
        y_arr = y_arr[_finite_mask]
    return x, integer_class_codes(y_arr)


def _mdlp_sorted_splits(
    x_sorted: np.ndarray,
    y_sorted: np.ndarray,
    *,
    fast_mode: bool,
    backend: str,
    min_split_size: int,
    max_depth: int,
    alpha: float,
    n_permutations: int,
    bonferroni: bool,
    validated_seed: int,
) -> list[float]:
    """Run the MDLP recursion (classic Fayyad-Irani in ``fast_mode``, else significance-gated) on sorted ``x`` / aligned ``y``; returns the unsorted split points."""
    splits: list[float] = []
    if fast_mode:
        # Explicit speed opt-out: the previous classic Fayyad-Irani accept test
        # (in-sample MDL threshold + the depth-cap guardrail above), unchanged.
        if backend == "njit":
            _mdlp_recurse_njit(x_sorted, y_sorted, splits, depth=0, min_split_size=int(min_split_size), max_depth=int(max_depth))
        else:
            _mdlp_recurse(x_sorted, y_sorted, splits, depth=0, min_split_size=int(min_split_size), max_depth=int(max_depth))
    else:
        # DEFAULT (user decision - accuracy over speed per project convention):
        # significance-gated splitting (``_mdlp_validated_split.py``). Lazy import to avoid a
        # module-load-order circular import (that module imports ``_mdlp_best_split_njit`` /
        # ``_entropy_from_counts_njit`` from HERE at ITS top level; by the time this function
        # runs, this module has finished loading, so the import is safe - doing it at this
        # module's own top level would not be).
        from ._mdlp_validated_split import _dedupe_xy, _mdlp_recurse_validated_bfs

        # Exact-duplicate (x, y) rows must be collapsed BEFORE the significance-gated recursion -
        # see ``_dedupe_xy``'s docstring for the measured over-splitting artifact this prevents
        # (duplicated rows sit x-adjacent with an identical y, which a permutation null built by
        # shuffling y never reproduces, so the observed gain spuriously clears the test).
        # A genuinely discrete / tied column (few distinct x) has no spurious adjacent-twin boundary to remove, and collapsing its (x, y) pairs would
        # delete the class proportions inside each tied x value (an informative integer column then gets no cut), so only continuous-like x is deduplicated.
        n_distinct_x = int((x_sorted[1:] != x_sorted[:-1]).sum()) + 1 if x_sorted.size else 0
        if n_distinct_x <= _DISCRETE_X_MAX_DISTINCT:
            x_dedup, y_dedup = x_sorted, y_sorted
        else:
            x_dedup, y_dedup = _dedupe_xy(x_sorted, y_sorted)
        # Level-order (BFS) recursion, batching every tree level's permutation-null significance
        # tests into one chunk-parallel njit call instead of one Python dispatch per node -- this
        # call site was found still on the previous DFS recursion via a fresh 2M-row cProfile
        # (21.3s tottime / 1212 calls) despite the BFS rewrite already shipping for the OTHER MDLP
        # entry point (``mdlp_bin_edges_validated``) -- an unwired-elsewhere primitive, now fixed.
        splits = _mdlp_recurse_validated_bfs(
            x_dedup,
            y_dedup,
            int(min_split_size),
            int(max_depth),
            float(alpha),
            int(n_permutations),
            int(validated_seed),
            bool(bonferroni),
            None,
        )
    return splits


_DISCRETE_X_MAX_DISTINCT = 64  # at or below this many distinct x values the MDLP duplicate-pair collapse is skipped


def _sorted_by_x(x: np.ndarray, y: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """``(x, y)`` ordered by ``x``: for a large float32 column one radix argsort and one gather (8.4 ms of ``np.argsort`` for 100000 values became 1.7 ms), else ``np.argsort`` with the
    column widened to the production binning width."""
    radix_sorted = sort_xy(x, y)
    if radix_sorted is not None:
        return radix_sorted
    sorter = np.argsort(x, kind="stable")  # ties keep their input order, as in the radix route: the validated split's permutation null reads the labels in this order, and the default quicksort's tie order is arbitrary
    # Intentional float64: MDLP cut search at the production binning width (cut points must match supervised_binning)
    return np.ascontiguousarray(x[sorter].astype(np.float64)), np.ascontiguousarray(y[sorter])


def _finite_sorted_views(x: np.ndarray, y_arr: np.ndarray, presorted: "tuple[np.ndarray, np.ndarray] | None") -> "tuple[np.ndarray, np.ndarray] | None":
    """``(x_sorted, y_sorted)`` of the finite rows of ``x``, or ``None`` when no finite row is left.

    A caller that already sorted the column passes ``presorted`` and the sort is skipped.
    """
    if presorted is not None:
        x_sorted, y_sorted = presorted
        return None if x_sorted.size == 0 else (x_sorted, y_sorted)
    x, y = _drop_nonfinite_xy(x, y_arr)
    if x.size == 0:
        return None
    return _sorted_by_x(x, y)


def mdlp_bin_edges(
    x: np.ndarray,
    y: np.ndarray,
    *,
    min_split_size: int = 5,
    max_depth: int = 8,
    backend: str = "njit",
    scaled_min_split: bool = False,
    max_y_classes: int = 64,
    fast_mode: bool = False,
    alpha: float = 0.05,
    n_permutations: int = 15,
    bonferroni: bool = False,
    validated_seed: int = 0,
    y_pseudo_classes: int = 16,
    presorted: "tuple[np.ndarray, np.ndarray] | None" = None,
) -> np.ndarray:
    """Fayyad-Irani MDLP discretisation. Returns sorted bin edges (includes ``-inf`` / ``+inf`` sentinels).

    Algorithm (recursive):
    1. Sort ``x``, with target ``y`` aligned.
    2. Find candidate split point that maximally reduces conditional entropy ``H(y | x <= split) + H(y | x > split)``.
    3. Accept the split via a per-node significance gate (DEFAULT) or the classic Fayyad-Irani
       1993 MDL threshold test (``fast_mode=True``) - see ``fast_mode`` below.
    4. Recurse on each half.

    Args:
        x: 1-D continuous feature.
        y: 1-D class labels (int, string, or continuous - see ``max_y_classes``).
        min_split_size: Absolute floor on samples per child node. Default 5
            mirrors pre-fix behaviour. Pass via ``scaled_min_split=True`` to
            additionally scale to ``max(min_split_size, int(0.02 * N))``.
        max_depth: Recursion cap; splitting stops earlier in practice.
        backend: ``'python'`` (legacy pure-numpy recursion; ~96 ms / col at n=2000),
            ``'njit'`` (audit recommendation; ports the candidate-scan +
            entropy hot loop into ``_mdlp_best_split`` njit kernel - targets
            10-30x total speedup, recursion bookkeeping stays Python). Only
            consulted when ``fast_mode=True``; the default validated-splitting
            path always uses its own njit kernel regardless of ``backend``.
        scaled_min_split: Audit recommendation - lift ``min_split_size`` floor
            to ``max(5, int(0.02 * N))`` so the constraint scales with N.
            Default ``False`` preserves the bench baseline.
        max_y_classes: cap on distinct ``y`` values before MDLP treats them as class
            labels. 2026-07-19 wellbore-50k profiling fix: a regression target (e.g.
            depth-like ``TVT``, tens of thousands of near-unique float values) passed
            straight through used to be silently ``.astype(np.int64)``-truncated into
            thousands of spurious "classes" - one per truncated value. Two compounding
            bugs resulted: (a) ``3.0**n_classes_full`` in the MDL threshold test
            overflows to ``inf`` for n_classes_full above ~650, so ``best_gain/log2 >
            threshold`` is NEVER true - every split is silently rejected at the root,
            producing empty edges (caller falls back to plain quantile binning anyway);
            (b) the O(n_classes) entropy/count arrays in ``_mdlp_best_split_njit`` are
            rebuilt at every class-boundary candidate along the O(n) scan, so a column
            with ~2500 spurious classes measured ~190x slower than the same column with
            a real few-class target (1.05s vs ~5.6ms) - the dominant new hotspot in the
            wellbore-50k profile (``categorize_dataset`` ~50s of a 432.9s fit, of which
            isolated few-class MDLP itself is only ~2.9s). Above ``max_y_classes``
            distinct values, ``y`` is quantile-discretized into ``max_y_classes``
            pseudo-classes before MDLP runs - restores both a bounded-cost recursion
            and an actually-meaningful (non-empty) supervised split, since MDL entropy
            over ~64 pseudo-classes is a sane classification-style signal instead of
            per-row noise. Below the cap (real classification targets: binary, few-way,
            small ordinal) behaviour is unchanged bit-for-bit - this is the y-analog of
            the existing high-cardinality-x safety caps elsewhere in this module. When
            the quantization branch engages, ``max_depth`` is additionally capped to
            ``ceil(log2(max_y_classes))`` in ``fast_mode`` ONLY (see ``fast_mode`` below)
            - an uncapped depth measured WORSE held-out RMSE on the real wellbore target
            (0.5553 vs 0.4333 baseline) while costing 3.6x more wall time in that classic
            path, i.e. the extra x-resolution overfits pseudo-class boundaries rather
            than adding real signal.
        fast_mode: ``False`` (DEFAULT, 2026-07-19 user decision - accuracy over speed
            per project convention): route splitting through
            ``_mdlp_validated_split._mdlp_recurse_validated``, which gates every
            candidate split by a statistical-significance test (an analytic chi-square/
            G-test null reusing ``_analytic_mi_null.analytic_mi_null`` when the node is
            large/dense enough, else an actual permutation-null loop) INSTEAD OF the
            in-sample Fayyad-Irani MDL threshold + fixed depth cap. This is NOT a free
            upgrade: it measured 20-80x slower per column than ``fast_mode=True`` in
            isolated A/B (see ``_mdlp_validated_split.py`` and
            ``_benchmarks/bench_mdlp_validated_split_ab.py`` /
            ``bench_mdlp_validated_split_suite.py``), because the permutation-null
            fallback re-runs the full candidate scan ``n_permutations`` times per
            small/sparse node. Measured accuracy win on the real wellbore target: GR
            450.4 vs 491.1 RMSE, GR_diff_5 576.0 vs 585.8 RMSE (both vs the
            ``fast_mode=True`` depth-capped path); pure-noise synthetic data confirmed
            it does NOT over-split (matches the capped baseline's 1-bin collapse). Pass
            ``fast_mode=True`` (reachable from
            ``MRMR(binning_kwargs={"mdlp_fast_mode": True})`` or
            ``train_mlframe_models_suite(mrmr_kwargs={"binning_kwargs":
            {"mdlp_fast_mode": True}})``) to opt back into the cheap depth-capped
            classic path for a specific run where wall-time matters more than the
            measured accuracy win. A GPU-resident batched permutation-null (mirroring
            ``_fe_cmi_perm_null_gpu.py``'s design for the MRMR redundancy gate) is a
            filed, NOT-YET-DONE follow-up that would likely close most of the 20-80x
            gap; it does not gate this default flip.
        alpha: Significance level for the validated-split accept test (default path
            only). Default ``0.05``.
        n_permutations: Permutation-null draws for the small/sparse-node fallback
            (default path only). Default ``15`` (was 30): a split is accepted when its gain exceeds the
            ``ceil((1 - alpha) * B)``-th smallest null gain, which leaves 2 of 30 draws above the threshold
            (nominal false-accept rate 2/31 = 6.5%) but 1 of 15 (1/16 = 6.25%), so 15 draws are as strict as 30
            while costing half; 10 draws leave 1 of 10 (9.1%) and are looser.
        bonferroni: Extra depth-wise ``alpha / 2**depth`` correction on top of the
            (always-applied) per-node candidate-count correction (default path only).
            Default ``False`` - classic ChiMerge/Chi2 use one fixed significance level
            per decision, not a whole-tree multiplicity correction; benched both ways,
            no consistent accuracy difference observed, left off to match that convention.
        validated_seed: RNG seed for the permutation-null fallback (default path only).
        y_pseudo_classes: how many quantile pseudo-classes a target above the ``max_y_classes`` cap is discretised into in the DEFAULT (validated) path; ``fast_mode`` keeps
            using ``max_y_classes``. The per-split permutation null costs a full scan per draw per node and its time grows steeply with the class count; 16 classes cut the
            validated search 2.5-4x against 64 with held-out MI of the binned column equal or marginally higher on 18 regression scenarios (smooth, step, interaction,
            heavy-tailed, log-normal and pure-noise targets at n = 6k / 20k / 60k; 10 classes were faster still and equally good there but leave less headroom for
            fine target structure). Targets at or below the cap are untouched.

        presorted: ``(x_sorted, y_sorted)`` of the finite rows of ``x`` with the labels ``_encode_mdlp_target`` gives ``y``, when the caller already sorted the column (the drop of non-finite rows and the
            sort are then skipped; the result is the one the unsorted call gives).

    Returns:
        Sorted 1-D array of bin edges, including the ``-inf`` / ``+inf`` sentinels.
    """
    x = np.asarray(x).ravel()
    # Handle non-numeric y
    # dtypes (string / object / pandas Categorical / pandas StringDtype).
    # Pre-fix the raw ``.astype(np.int64)`` cast crashed with
    # ``ValueError: invalid literal for int() with base 10: 'yes'`` on
    # any classifier user passing string labels (the standard sklearn
    # convention) or pandas Categorical (LabelEncoder / .astype('category')
    # output). Error pointed into MDLP internals, not into y dtype, so
    # caller debugging was hard. MDLP only needs class-IDENTITY (label
    # equality at split-purity computation), so factorize is sufficient
    # and order-preserving for already-integer-encoded inputs.
    _y_arr, max_depth = _encode_mdlp_target(y, max_y_classes, fast_mode, y_pseudo_classes, max_depth)
    if len(x) != len(_y_arr):
        raise ValueError(f"len(x)={len(x)} != len(y)={len(_y_arr)}")
    if scaled_min_split:
        min_split_size = max(int(min_split_size), int(0.02 * len(x)))

    _sorted = _finite_sorted_views(x, _y_arr, presorted)
    if _sorted is None:
        # All-NaN / all-non-finite input: no splits computable.
        return np.array([-np.inf, np.inf], dtype=np.float64)  # Intentional float64: bin-edge / cut vector, compared against values at full precision
    x_sorted, y_sorted = _sorted

    splits = _mdlp_sorted_splits(
        x_sorted, y_sorted, fast_mode=fast_mode, backend=backend, min_split_size=int(min_split_size), max_depth=int(max_depth),
        alpha=alpha, n_permutations=n_permutations, bonferroni=bonferroni, validated_seed=validated_seed,
    )
    splits.sort()
    # Intentional float64: bin-edge / cut vector, compared against values at full precision
    return np.concatenate([[-np.inf], np.asarray(splits, dtype=np.float64), [np.inf]])


def _entropy_from_labels(y: np.ndarray) -> float:
    """Shannon entropy of label distribution in nats."""
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


# =============================================================================
# njit-accelerated hot loop (audit recommendation - 10-30x speedup target)
# =============================================================================


# k*log(k) for k < _XLOGX_SIZE, a numba-frozen table: the split scan needs two entropies per candidate, and a log per class per candidate was
# the dominant cost of the validated/permutation path. Above the table the same term is computed directly.
# 100 001 entries cover the node sizes of a 100 000-row screen: with 32 768 most counts of the root scan there fell through to a direct log. The two tables must stay under
# numba's cacheable constant-array size (about 1 MiB each, measured: 131 071 entries already stop every function that reads them from being cached).
_XLOGX_SIZE = 100001
_K_RANGE = np.arange(_XLOGX_SIZE, dtype=np.float64)  # Intentional float64: log lookup table of the MI kernels
_LOGN = np.log(np.maximum(_K_RANGE, 1.0))  # log(0) is stored as 0: a zero count never contributes
_XLOGX = _K_RANGE * _LOGN


@njit(nogil=True, cache=True)
def _xlogx(k: int) -> float:
    """k * log(k) with a table lookup for small k."""
    if k < _XLOGX_SIZE:
        return float(_XLOGX[k])
    return k * math.log(k)


@njit(nogil=True, cache=True)
def _mdlp_best_split_binary_counted_njit(x_sorted: np.ndarray, y_sorted: np.ndarray, min_split_size: int):
    """:func:`_mdlp_best_split_binary_njit` that also returns, as a sixth value, the number of candidate cut points the scan considered (what ``_count_candidates_njit`` counts in a separate pass, needed by the analytic multiplicity correction).

    :func:`_mdlp_best_split_njit` for labels in ``{0, 1}``: the only state along the scan is the integer count of class 1 on the left, and the two side entropies are taken from the
    ``k log k`` table at the class-boundary candidates only (six lookups, no running float sums), instead of four table updates and two float accumulations on every row.
    The candidate set, the tie rule and the floor are those of the general kernel; a gain differs from the general kernel's by the rounding of the incremental sums (below 1e-13), and the arg-max
    agreed in 600 of 600 randomised trials (continuous and tied x, class priors 0.05 to 0.5, perfectly separated labels). 246 us -> 157 us at n = 20 000."""
    n = x_sorted.shape[0]
    if n < 2 * min_split_size:
        return -1, -1.0, 0.0, 0, 0, 0
    tot1 = 0
    for i in range(n):
        tot1 += y_sorted[i]
    counts_total = np.empty(2, dtype=np.int64)
    counts_total[0] = n - tot1
    counts_total[1] = tot1
    h_full = _entropy_from_counts_njit(counts_total, n)
    if h_full <= 0.0:
        return -1, -1.0, h_full, 0, 0, 0
    best_gain = -1e300
    best_idx = -1
    best_nl = 0
    best_nr = 0
    inv_n = 1.0 / n
    c1l = 0
    n_cand = 0
    for i in range(n - 1):
        y_i = y_sorted[i]
        c1l += y_i
        n_l = i + 1
        if n_l < min_split_size:
            continue
        n_r = n - n_l
        if n_r < min_split_size:
            break
        if y_i == y_sorted[i + 1]:
            continue
        if x_sorted[i] == x_sorted[i + 1]:
            continue
        n_cand += 1
        c0l = n_l - c1l
        c1r = tot1 - c1l
        c0r = n_r - c1r
        h_split = (_xlogx(n_l) - _xlogx(c0l) - _xlogx(c1l) + _xlogx(n_r) - _xlogx(c0r) - _xlogx(c1r)) * inv_n
        gain = h_full - h_split
        if gain > best_gain:
            best_gain = gain
            best_idx = i
            best_nl = n_l
            best_nr = n_r
    return best_idx, best_gain, h_full, best_nl, best_nr, n_cand


@njit(nogil=True, cache=True)
def _mdlp_best_split_binary_njit(x_sorted: np.ndarray, y_sorted: np.ndarray, min_split_size: int):
    """:func:`_mdlp_best_split_njit` for labels in ``{0, 1}`` (the first five values of :func:`_mdlp_best_split_binary_counted_njit`)."""
    best_idx, best_gain, h_full, best_nl, best_nr, _n_cand = _mdlp_best_split_binary_counted_njit(x_sorted, y_sorted, min_split_size)
    return best_idx, best_gain, h_full, best_nl, best_nr


@njit(nogil=True, cache=True)
def _mdlp_best_split_njit(x_sorted: np.ndarray, y_sorted: np.ndarray, n_classes: int, min_split_size: int):
    """Find Fayyad-Irani best split on already-sorted (x, y).

    Single forward pass over class-boundary candidates. Each side's entropy is kept as a running sum of k*log(k) over its class counts, so a
    candidate costs table lookups instead of a log per class (the decisions match the direct formula on the audit grid; the gains agree to
    ~1e-14, so only exact ties can differ in the last digit).

    Returns: (best_idx, best_gain, h_full, n_left, n_right). ``best_idx`` is
    the array index such that the split point is ``(x[idx] + x[idx+1]) / 2``;
    ``-1`` if no acceptable split found.
    """
    if n_classes == 2:
        return _mdlp_best_split_binary_njit(x_sorted, y_sorted, min_split_size)
    n = x_sorted.shape[0]
    if n < 2 * min_split_size:
        return -1, -1.0, 0.0, 0, 0
    counts_total = np.zeros(n_classes, dtype=np.int64)
    for i in range(n):
        counts_total[y_sorted[i]] += 1
    h_full = _entropy_from_counts_njit(counts_total, n)
    if h_full <= 0.0:
        return -1, -1.0, h_full, 0, 0
    counts_left = np.zeros(n_classes, dtype=np.int64)
    counts_right = counts_total.copy()
    s_left = 0.0
    s_right = 0.0
    for c in range(n_classes):
        s_right += _xlogx(counts_right[c])
    best_gain = -1e300
    best_idx = -1
    best_nl = 0
    best_nr = 0
    inv_n = 1.0 / n
    for i in range(n - 1):
        y_i = y_sorted[i]
        cl = counts_left[y_i]
        cr = counts_right[y_i]
        s_left += _xlogx(cl + 1) - _xlogx(cl)
        s_right += _xlogx(cr - 1) - _xlogx(cr)
        counts_left[y_i] = cl + 1
        counts_right[y_i] = cr - 1
        n_l = i + 1
        n_r = n - n_l
        if n_l < min_split_size or n_r < min_split_size:
            continue
        # Candidate split only at class boundaries (Fayyad-Irani 1993 theorem).
        if y_sorted[i] == y_sorted[i + 1]:
            continue
        # Also skip if x values are equal (can't split between identical x).
        if x_sorted[i] == x_sorted[i + 1]:
            continue
        if n_l < _XLOGX_SIZE and n_r < _XLOGX_SIZE:
            h_split = (n_l * (_LOGN[n_l] - s_left / n_l) + n_r * (_LOGN[n_r] - s_right / n_r)) * inv_n
        else:
            h_split = (n_l * (math.log(n_l) - s_left / n_l) + n_r * (math.log(n_r) - s_right / n_r)) * inv_n
        gain = h_full - h_split
        if gain > best_gain:
            best_gain = gain
            best_idx = i
            best_nl = n_l
            best_nr = n_r
    return best_idx, best_gain, h_full, best_nl, best_nr


@njit(nogil=True, cache=True)
def _mdlp_best_split_inc_njit(x_sorted: np.ndarray, y_sorted: np.ndarray, n_classes: int, min_split_size: int):
    """Same search and return value as :func:`_mdlp_best_split_njit`, with O(1) work per candidate instead of O(K_y).

    The weighted child entropy ``(n_l H_l + n_r H_r) / n`` equals ``(n_l log n_l - S_l + n_r log n_r - S_r) / n`` with ``S = sum_k c_k log c_k`` over the class counts of a side. Moving one row from the
    right side to the left changes one count on each side, so both sums are updated with two logarithms per row; the old kernel recomputed the entropy of both sides over all K_y classes at every
    class-boundary candidate (a pass over K_y counts with a logarithm each). The candidate set, the tie rule (strictly greater gain wins) and the floor are unchanged; the gains agree with the old
    kernel to the rounding of a different summation order (about 1e-16), measured 6.1 ms -> 0.5 ms at n = 10 000, K_y = 16, where a permutation-null test calls it 15 times per tree node.
    """
    if n_classes == 2:
        return _mdlp_best_split_binary_njit(x_sorted, y_sorted, min_split_size)
    n = x_sorted.shape[0]
    if n < 2 * min_split_size:
        return -1, -1.0, 0.0, 0, 0
    counts_total = np.zeros(n_classes, dtype=np.int64)
    for i in range(n):
        counts_total[y_sorted[i]] += 1
    h_full = _entropy_from_counts_njit(counts_total, n)
    if h_full <= 0.0:
        return -1, -1.0, h_full, 0, 0
    counts_left = np.zeros(n_classes, dtype=np.int64)
    counts_right = counts_total.copy()
    s_left = 0.0
    s_right = 0.0
    for k in range(n_classes):
        s_right += _xlogx(counts_right[k])
    best_gain = -1e300
    best_idx = -1
    best_nl = 0
    best_nr = 0
    n_f = float(n)
    for i in range(n - 1):
        y_i = y_sorted[i]
        c_l = counts_left[y_i]
        c_r = counts_right[y_i]
        # one row moves from the right side to the left: update S_l and S_r through the class of that row only. The table values are
        # bit-identical to k * math.log(k) (checked over the table), so the gains match the logarithm form exactly.
        s_left += _xlogx(c_l + 1) - _xlogx(c_l)
        s_right += _xlogx(c_r - 1) - _xlogx(c_r)
        counts_left[y_i] = c_l + 1
        counts_right[y_i] = c_r - 1
        n_l = i + 1
        n_r = n - n_l
        if n_l < min_split_size or n_r < min_split_size:
            continue
        if y_sorted[i] == y_sorted[i + 1]:
            continue
        if x_sorted[i] == x_sorted[i + 1]:
            continue
        h_split = (_xlogx(n_l) - s_left + _xlogx(n_r) - s_right) / n_f
        gain = h_full - h_split
        if gain > best_gain:
            best_gain = gain
            best_idx = i
            best_nl = n_l
            best_nr = n_r
    return best_idx, best_gain, h_full, best_nl, best_nr


@njit(nogil=True, cache=True)
def _mdlp_pass_threshold_njit(
    best_gain: float, h_full: float, n: int, n_classes_full: int, n_classes_left: int, n_classes_right: int, h_left: float, h_right: float
) -> bool:
    """Fayyad-Irani 1993 MDL acceptance test.

    Returns True iff the split's information gain exceeds the MDL threshold.
    """
    if n <= 1:
        return False
    if n_classes_full > 600:
        log_delta_arg = n_classes_full * math.log(3.0)
    else:
        delta_arg = (3.0**n_classes_full) - 2.0
        if delta_arg <= 0.0:
            return False
        log_delta_arg = math.log(delta_arg)
    log2 = math.log(2.0)
    delta = (log_delta_arg / log2) - (n_classes_full * h_full - n_classes_left * h_left - n_classes_right * h_right) / log2
    threshold = (math.log(float(n - 1)) / log2 + delta) / n
    return (best_gain / log2) > threshold


def _mdlp_recurse_njit(
    x: np.ndarray,
    y: np.ndarray,
    splits: list,
    depth: int,
    min_split_size: int,
    max_depth: int,
    counts_parent: "np.ndarray | None" = None,
) -> None:
    """njit-backed MDLP recursion. Same semantics as ``_mdlp_recurse``; just
    routes the hot loop through ``_mdlp_best_split_njit`` + entropy njit kernels.

    ``counts_parent``: the dense bincount of THIS subset the parent already built for its MDL test
    (``None`` at the root). The present class labels are its non-zero bins, so at every deeper node the
    class set + count come from ``np.flatnonzero`` (O(K)) instead of an ``np.unique`` re-sort of the
    O(m) subset - bit-identical (``flatnonzero(bincount) == np.unique`` for the parent-compacted labels).
    """
    n = len(x)
    if n < 2 * min_split_size or depth >= max_depth:
        return
    # Class labels present in this subset (root: sort-unique y; deeper: the parent's bincount non-zeros).
    if counts_parent is None:
        present = np.unique(y)
    else:
        present = np.flatnonzero(counts_parent)
    n_classes_full = present.size
    if n_classes_full <= 1:
        return
    # Map y to dense [0, K) for the njit kernel.
    if present[0] != 0 or present[-1] != n_classes_full - 1:
        y_compact = np.searchsorted(present, y).astype(np.int64)
    else:
        y_compact = y
    best_idx, best_gain, h_full, n_l, n_r = _mdlp_best_split_njit(x, y_compact, int(n_classes_full), int(min_split_size))
    if best_idx < 0 or best_gain <= 0.0:
        return
    best_split = _edge_between(x[best_idx], x[best_idx + 1])
    # Compute left/right entropies for the MDL test (njit recompute is cheap).
    # bench-attempt-rejected (2026-07-05): fusing counts_left/right + h_l/h_r OUT of _mdlp_best_split_njit
    # (snapshot at the winning boundary, return them) to skip these np.bincount x2 + entropy x2 measured
    # 0.81x SLOWER - the per-best-update counts.copy() (O(K), fires on every gain improvement in the scan)
    # + returning two njit arrays cost more than the two vectorised-C bincounts they remove. Kept.
    left_mask_idx = best_idx + 1  # x[:left_mask_idx] is left, x[left_mask_idx:] is right
    y_left = y_compact[:left_mask_idx]
    y_right = y_compact[left_mask_idx:]
    counts_left_dense = np.bincount(y_left, minlength=int(n_classes_full)).astype(np.int64)
    counts_right_dense = np.bincount(y_right, minlength=int(n_classes_full)).astype(np.int64)
    # Distinct-class count == number of non-zero bins in the bincount just built, so derive it from
    # ``counts`` (an O(n_classes) scan, K ~ 2-20) instead of a separate ``np.unique`` sort of the
    # O(m) subset per recursion node. Bit-identical: y is compacted to dense [0, K) so every present
    # class occupies exactly one bin.
    n_classes_left = int(np.count_nonzero(counts_left_dense))
    n_classes_right = int(np.count_nonzero(counts_right_dense))
    h_left = float(_entropy_from_counts_njit(counts_left_dense, int(n_l)))
    h_right = float(_entropy_from_counts_njit(counts_right_dense, int(n_r)))
    if not _mdlp_pass_threshold_njit(float(best_gain), float(h_full), int(n), int(n_classes_full), int(n_classes_left), int(n_classes_right), h_left, h_right):
        return
    splits.append(float(best_split))
    _mdlp_recurse_njit(x[:left_mask_idx], y_compact[:left_mask_idx], splits, depth + 1, min_split_size, max_depth, counts_left_dense)
    _mdlp_recurse_njit(x[left_mask_idx:], y_compact[left_mask_idx:], splits, depth + 1, min_split_size, max_depth, counts_right_dense)


# =============================================================================
# Legacy pure-Python recursion (kept for A/B testing the njit port)
# =============================================================================


def _mdlp_recurse(
    x: np.ndarray,
    y: np.ndarray,
    splits: list,
    depth: int,
    min_split_size: int,
    max_depth: int,
) -> None:
    """Legacy pure-Python MDLP recursive split search, kept only as an A/B reference for validating ``_mdlp_recurse_njit``'s bit-identity; not on the production path."""
    n = len(x)
    if n < 2 * min_split_size or depth >= max_depth:
        return
    if len(np.unique(y)) <= 1:
        return  # already pure

    # Find candidate splits at class-boundary midpoints.
    boundary_idx = np.where(y[:-1] != y[1:])[0]
    if len(boundary_idx) == 0:
        return
    candidates = (x[boundary_idx] + x[boundary_idx + 1]) / 2.0
    candidates = np.unique(candidates)

    h_full = _entropy_from_labels(y)
    best_gain = -np.inf
    best_split = None
    best_left_idx = None

    for split in candidates:
        left_mask = x <= split
        if left_mask.sum() < min_split_size or (~left_mask).sum() < min_split_size:
            continue
        y_left = y[left_mask]
        y_right = y[~left_mask]
        h_left = _entropy_from_labels(y_left)
        h_right = _entropy_from_labels(y_right)
        n_l = len(y_left)
        n_r = len(y_right)
        h_split = (n_l * h_left + n_r * h_right) / n
        gain = h_full - h_split
        if gain > best_gain:
            best_gain = gain
            best_split = split
            best_left_idx = left_mask

    if best_split is None or best_gain <= 0:
        return
    assert best_left_idx is not None  # set together with best_split whenever gain > best_gain (initial -inf)

    # MDL stopping criterion (Fayyad-Irani 1993).
    n_classes_full = len(np.unique(y))
    n_classes_left = len(np.unique(y[best_left_idx]))
    n_classes_right = len(np.unique(y[~best_left_idx]))
    delta = np.log2(3**n_classes_full - 2) - (
        n_classes_full * h_full - n_classes_left * _entropy_from_labels(y[best_left_idx]) - n_classes_right * _entropy_from_labels(y[~best_left_idx])
    ) / np.log(2.0)
    threshold = (np.log2(n - 1) + delta) / n
    if best_gain / np.log(2.0) <= threshold:
        return  # MDL says stop

    splits.append(float(best_split))
    _mdlp_recurse(x[best_left_idx], y[best_left_idx], splits, depth + 1, min_split_size, max_depth)
    _mdlp_recurse(x[~best_left_idx], y[~best_left_idx], splits, depth + 1, min_split_size, max_depth)


def optimal_bin_edges(
    x: np.ndarray,
    y: np.ndarray,
    *,
    max_n_bins: int = 10,
    monotonic_trend: str = "auto",
) -> np.ndarray:
    """Wrapper around ``optbinning.OptimalBinning``. Returns sorted bin edges with ``-inf / +inf`` sentinels.

    Parameters
    ----------
    monotonic_trend
        ``"auto"`` lets optbinning pick. Pass ``"ascending"`` / ``"descending"`` / ``None`` to override.

    Notes
    -----
    Optbinning is an existing project dep. Pricier than MDLP (~0.5s per column on n=10000) but produces monotonic bins which downstream
    GBM models prefer.

    **Compatibility note**: optbinning < 0.21 calls the sklearn API ``check_array(force_all_finite=...)`` which was removed in
    sklearn 1.6 (renamed to ``ensure_all_finite``). The project now requires ``optbinning>=0.21`` (uses ``ensure_all_finite``),
    so this combination works out of the box. If you somehow run optbinning 0.20.x against sklearn 1.6+ and hit
    ``TypeError: check_array() got an unexpected keyword argument 'force_all_finite'``, upgrade optbinning (``pip install 'optbinning>=0.21'``).
    """
    try:
        from optbinning import OptimalBinning
    except ImportError as e:
        raise ImportError("optimal_bin_edges requires the `optbinning` package. " "Install via `pip install optbinning`.") from e

    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    ob = OptimalBinning(
        name="x",
        dtype="numerical",
        max_n_bins=max_n_bins,
        monotonic_trend=monotonic_trend,
    )
    ob.fit(x, y)
    inner = ob.splits
    # Intentional float64: bin-edge / cut vector, compared against values at full precision
    edges = np.concatenate([[-np.inf], np.asarray(inner, dtype=np.float64), [np.inf]])
    return edges


@njit(cache=True, nogil=True, parallel=True)
def _codes_from_edges_njit(arr: np.ndarray, inner: np.ndarray, n_codes: int, out: np.ndarray) -> None:
    """``out[i]`` = the count of ``inner`` edges at or below ``arr[i]`` (``np.searchsorted(inner, arr, side="right")``), ``n_codes`` for a NaN: one binary search per row, rows in parallel."""
    m = inner.shape[0]
    for i in prange(arr.shape[0]):
        v = arr[i]
        if v != v:
            out[i] = n_codes
            continue
        lo = 0
        hi = m
        while lo < hi:
            mid = (lo + hi) >> 1
            if inner[mid] <= v:
                lo = mid + 1
            else:
                hi = mid
        out[i] = lo


def apply_bin_edges(x: np.ndarray, edges: np.ndarray, dtype: type | None = None) -> np.ndarray:
    """:func:`apply_bin_edges_host` on the side the kernel-tuning entry ``apply_bin_edges_backend`` picks for the row count (host parallel search or device); a forced ``dtype`` stays on the host."""
    if dtype is None:
        from ._apply_bin_edges_ktc import apply_bin_edges_auto

        return apply_bin_edges_auto(x, edges)
    return apply_bin_edges_host(x, edges, dtype)


def apply_bin_edges_host(
    x: np.ndarray,
    edges: np.ndarray,
    dtype: type | None = None,
) -> np.ndarray:
    """Apply pre-fit bin edges to discretise an array.

    Leak-safe: edges are computed once on train and used on both train + val without re-fitting.


    1. Auto-pick dtype based on the actual bin count so int8's 128-bin
       ceiling never silently wraps. Pre-fix default ``dtype=np.int8``
       silently overflowed once ``len(edges) >= 128`` (multi-quantile /
       cross-feature joint binning routinely produces > 128 edges),
       returning monotonic-looking but wrong-class codes. Pass an
       explicit narrower dtype to opt back into the legacy behaviour
       (now warns on overflow).
    2. Route NaN inputs to a dedicated ``-1`` sentinel (or out-of-range
       slot depending on caller) instead of silently aliasing them with
       the highest finite bin. ``np.searchsorted(edges, NaN,
       side='right')`` returns ``len(edges)`` (= top bin index after
       slicing) - NaN rows silently merged with the largest valid bin.
    """
    n_codes = int(size_of(edges)) - 1  # bins, not edges
    n_codes = max(1, n_codes)
    if dtype is None:
        # Auto-pick the smallest int dtype that holds [0, n_codes].
        # Include +1 headroom for an optional NaN sentinel at n_codes.
        _max_code = n_codes
        if _max_code < 127:
            dtype = np.int8
        elif _max_code < 32767:
            dtype = np.int16
        else:
            dtype = np.int32
    else:
        # Caller forced a dtype - validate it can hold n_codes.
        try:
            _info_max = int(np.iinfo(np.dtype(dtype)).max)  # type: ignore[type-var, unused-ignore]  # caller may pass a non-integer dtype; guarded by the except below
        except (TypeError, ValueError):
            _info_max = None
        if _info_max is not None and n_codes > _info_max:
            raise ValueError(
                f"apply_bin_edges: n_codes={n_codes} exceeds caller-"
                f"forced dtype {dtype}'s range (max {_info_max}); "
                f"silent overflow would produce wrong class codes. "
                f"Pass a wider dtype or omit dtype= to auto-pick."
            )
    arr = np.asarray(x, dtype=np.float64)  # Intentional float64: MDLP cut search at the production binning width (cut points must match supervised_binning)
    # NaN rows get a dedicated sentinel at n_codes (one past the max real bin); the alternative (silent aliasing with the top bin) produced wrong MI / WoE downstream.
    codes: np.ndarray = np.empty(arr.shape, dtype=dtype)
    _codes_from_edges_njit(np.ascontiguousarray(arr.ravel()), np.ascontiguousarray(np.asarray(edges, dtype=np.float64)[1:-1]), n_codes, codes.reshape(-1))  # Intentional float64: edges are the fit-time contract
    return codes
