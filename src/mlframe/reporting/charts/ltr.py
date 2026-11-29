"""Learning-to-Rank quality-visualisation panels.

Each panel builder takes ``(y_true, y_score, group_ids)`` (1-D arrays
of length N; per-row relevance, per-row predicted score, per-row
query identifier) and returns one ``PanelSpec``.

Token catalogue (all 7):
- ``NDCG_K``         — NDCG@k curve for k=1..max_per_query
- ``NDCG_DIST``      — per-query NDCG@10 distribution (violin)
- ``NDCG_BY_QSIZE``  — mean NDCG@10 binned by query size (bar; exposes
                       small-group metric inflation)
- ``LIFT``           — cumulative relevance vs rank position (lift / gain
                       curve aggregated over queries)
- ``MRR_DIST``       — per-query reciprocal rank histogram (where the
                       first relevant doc lands per query)
- ``SCORE_BY_REL``   — predicted-score box-plot per relevance grade
                       (well-separated grades = good ranker)
- ``TOP1_BY_QSIZE``  — top-1 accuracy as a function of query size
                       (line: x = bucketed query size, y = % queries
                       where the top-scored doc is the true top doc)

Heavy per-query work runs through the batched numba kernels in
``mlframe.metrics.ranking`` over the sorted-groups layout; panel builders
share that layout (and the per-query NDCG@10 vector) through the
``shared`` cache that ``compose_ltr_figure`` threads through one figure
build, so the group sort and kernels run once per figure, not per panel.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import numpy as np

from ._captions import caption_for_tokens

from mlframe.reporting.charts._layout import (
    figsize_for_grid, pack_panels, parse_panel_template,
)
from mlframe.reporting.spec import (
    AnnotationPanelSpec, BarPanelSpec, FigureSpec, HistogramPanelSpec, LinePanelSpec, PanelSpec,
    ViolinPanelSpec,
)

# ----------------------------------------------------------------------------
# Per-token panel builders
# ----------------------------------------------------------------------------


def _per_query_groups(group_ids: np.ndarray) -> List[np.ndarray]:
    """Return a list of index arrays, one per query group."""
    sort_idx = np.argsort(group_ids, kind="stable")
    sorted_groups = group_ids[sort_idx]
    boundaries = np.flatnonzero(sorted_groups[1:] != sorted_groups[:-1]) + 1
    starts = np.concatenate(([0], boundaries, [len(sorted_groups)]))
    return [sort_idx[starts[i] : starts[i + 1]] for i in range(len(starts) - 1)]


def _sorted_layout(
    y_true, y_score, group_ids, shared: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group-sorted layout ``(sorted_y_true, sorted_y_score, group_starts, group_sizes)``.

    Cached in ``shared`` (one dict per figure build) so the O(N log N)
    group sort + float64 conversion run once per figure, not per panel.
    """
    if shared is not None and "layout" in shared:
        return cast(Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], shared["layout"])
    from mlframe.metrics.shared import iter_group_slices as _iter_group_slices

    sorted_y_true, sorted_y_score, group_starts = _iter_group_slices(
        np.asarray(y_true), np.asarray(y_score, dtype=np.float64),
        np.asarray(group_ids),
    )
    layout = (sorted_y_true, sorted_y_score, group_starts, np.diff(group_starts))
    if shared is not None:
        shared["layout"] = layout
    return layout


def _per_query_ndcg10(
    y_true, y_score, group_ids, shared: Optional[dict] = None,
) -> np.ndarray:
    """Per-query NDCG@10 vector (NaN for degenerate queries), shared by
    NDCG_DIST and NDCG_BY_QSIZE so the kernel runs once per figure."""
    if shared is not None and "ndcg10" in shared:
        return np.asarray(shared["ndcg10"])
    from mlframe.metrics.shared import per_query_ndcg_kernel as _per_query_ndcg_kernel

    sorted_y_true, sorted_y_score, group_starts, _ = _sorted_layout(y_true, y_score, group_ids, shared)
    vals = _per_query_ndcg_kernel(sorted_y_true, sorted_y_score, group_starts, 10)
    if shared is not None:
        shared["ndcg10"] = vals
    return np.asarray(vals)


DEFAULT_BOOTSTRAP_B: int = 1_000
# Bootstrap over QUERIES is bounded by the per-resample mean over a (B, n_queries) gather; cap n_queries per resample
# so a million-query LTR draws a representative subsample rather than a full (1000, 1e6) gather (4e9 cells / 32 GB).
_BOOTSTRAP_QUERY_CAP: int = 50_000


def bootstrap_ndcg_ci(
    per_query_ndcg: np.ndarray,
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Bootstrap percentile CI for the mean per-query NDCG, resampling QUERIES (the independent unit).

    Returns ``(mean, lower, upper)`` of the per-query NDCG over the ``1-alpha`` percentile bootstrap. Resampling is the
    correct unit here -- queries, not rows -- because rows within a query are dependent. Fully vectorised: one
    ``(n_boot, n_eff)`` integer gather of resampled query indices, ``mean(axis=1)``, then two percentiles; no python
    bootstrap loop. ``n_eff`` is capped at ``_BOOTSTRAP_QUERY_CAP`` so a huge query count does not need a
    ``(n_boot, 1e6)`` gather. Resampling only ``n_eff`` of ``nq`` queries estimates the standard error of a MEAN OF
    n_eff, which is ``sqrt(nq / n_eff)`` times too wide -- at nq = 1e6 that is a 4.5x overstated interval, and the
    old docstring's claim that the cap "preserves" the narrowing was simply wrong. The half-width is therefore
    rescaled by ``sqrt(n_eff / nq)`` back onto the full query count. NaN-bracket when no valid query.
    """
    vals = np.asarray(per_query_ndcg, dtype=np.float64)
    vals = vals[~np.isnan(vals)]
    nq = vals.size
    if nq == 0:
        return float("nan"), float("nan"), float("nan")
    if nq == 1:
        return float(vals[0]), float(vals[0]), float(vals[0])
    rng = np.random.default_rng(seed)
    n_eff = min(nq, _BOOTSTRAP_QUERY_CAP)
    # Resample n_eff query indices WITH replacement per bootstrap; one (n_boot, n_eff) gather, mean across queries.
    # The (n_boot, n_eff) gather is built in row blocks: a full one at 1000 x 50k was ~400 MB of indices plus the same again for the gather.
    rows_per_block = max(1, int(2e7 // max(1, n_eff)))
    boot_means = np.concatenate(
        [vals[rng.integers(0, nq, size=(min(rows_per_block, n_boot - start), n_eff))].mean(axis=1) for start in range(0, n_boot, rows_per_block)]
    )
    lo = float(np.percentile(boot_means, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    mean = float(vals.mean())
    if n_eff < nq:
        shrink = float(np.sqrt(n_eff / nq))
        lo = mean + (lo - mean) * shrink
        hi = mean + (hi - mean) * shrink
    return mean, lo, hi


def _ndcg_k_panel(y_true, y_score, group_ids, shared: Optional[dict] = None) -> PanelSpec:
    """Mean NDCG@k across queries, k=1..max_per_query.

    One batched kernel pass with ``eval_ks=1..max_k`` replaces the prior
    50 independent full ``ndcg_at_k`` calls (each re-sorting all groups).
    """
    from mlframe.metrics.shared import summary_batched_kernel as _summary_batched_kernel

    sorted_y_true, sorted_y_score, group_starts, sizes = _sorted_layout(y_true, y_score, group_ids, shared)
    n_groups = len(group_starts) - 1
    if n_groups == 0 or int(sizes.max(initial=0)) < 1:
        # A single plotted (1, 0.0) point reads as "this ranker scores zero"; say there was nothing to rank instead.
        return AnnotationPanelSpec(
            text="NDCG@k unavailable: no query group has any document. Check that group_ids partitions the rows.",
            title="NDCG@k",
        )
    max_k = min(int(sizes.max()), 50)  # cap for plot readability
    eval_ks = np.arange(1, max_k + 1, dtype=np.int64)
    ndcg_sums, ndcg_counts, _, _, _, _ = _summary_batched_kernel(sorted_y_true, sorted_y_score, group_starts, eval_ks)
    ndcgs = np.where(ndcg_counts > 0, ndcg_sums / np.maximum(ndcg_counts, 1), np.nan)
    return LinePanelSpec(
        x=eval_ks.astype(np.float64),
        y=ndcgs,
        title=f"NDCG@k curve (max k = {max_k})",
        xlabel="k",
        ylabel="Mean NDCG@k (higher is better)",
    )


def _ndcg_dist_panel(y_true, y_score, group_ids, shared: Optional[dict] = None) -> PanelSpec:
    """Per-query NDCG@10 (or full-query) distribution as a single violin.

    Tail at low NDCG = query types where the model is failing.
    Singleton queries are skipped (their NDCG is trivially 1.0 / NaN).
    """
    _, _, _, sizes = _sorted_layout(y_true, y_score, group_ids, shared)
    ndcg10 = _per_query_ndcg10(y_true, y_score, group_ids, shared)
    per_q = ndcg10[(sizes >= 2) & ~np.isnan(ndcg10)]
    if per_q.size == 0:
        # A placeholder [0.0] fed the bootstrap and printed "mean=0.000, 95% CI [0.000, 0.000]" -- a confidently
        # bracketed number entirely manufactured by the placeholder, indistinguishable from a real measurement.
        return AnnotationPanelSpec(
            text=(
                "Per-query NDCG@10 unavailable: no query has at least 2 documents AND a defined NDCG (a query needs "
                "at least one relevant document). Singleton queries are excluded here by design -- see the "
                "by-query-size panel, which includes them."
            ),
            title="Per-query NDCG@10",
        )
    # Bootstrap-over-queries 95% CI on the mean: the violin shows the spread, this brackets how well the MEAN is pinned.
    mean, lo, hi = bootstrap_ndcg_ci(per_q)
    return ViolinPanelSpec(
        groups=(per_q,),
        group_labels=(f"n={per_q.size:_}",),  # short: one rotated tick under a violin overprinted the axis title below
        title=f"Per-query NDCG@10 (mean={mean:.3f}, 95% CI [{lo:.3f}, {hi:.3f}])",
        xlabel="query population",
        ylabel="NDCG@10 (higher is better)",
    )


def _ndcg_by_qsize_panel(y_true, y_score, group_ids, shared: Optional[dict] = None) -> PanelSpec:
    """Mean NDCG@10 binned by query size (log2-spaced bins) with per-bin query counts.

    Tiny groups score trivially high NDCG (a 1-doc query with any positive item is a guaranteed 1.0), so a high overall mean can be pure
    small-group inflation; this panel makes the size dependence visible. Singleton queries are INCLUDED here on purpose (NDCG_DIST excludes
    them) precisely because their inflated contribution is what the panel exposes.
    """
    _, _, _, sizes = _sorted_layout(y_true, y_score, group_ids, shared)
    ndcg10 = _per_query_ndcg10(y_true, y_score, group_ids, shared)
    valid = ~np.isnan(ndcg10)
    if sizes.size == 0 or not valid.any():
        return AnnotationPanelSpec(
            text="Mean NDCG@10 by query size unavailable: no query has a defined NDCG (none has a relevant document).",
            title="Mean NDCG@10 by query size",
        )
    sizes_v = sizes[valid].astype(np.int64)
    vals_v = ndcg10[valid]
    bin_idx = np.floor(np.log2(sizes_v)).astype(np.int64)  # size 1 -> bin 0, 2-3 -> 1, 4-7 -> 2, ...
    categories: List[str] = []
    means: List[float] = []
    err_lo: List[float] = []
    err_hi: List[float] = []
    hover: List[str] = []
    # Grouped once rather than one full-length mask per bin. Bins run to ~log2(max query size), so this is a
    # handful of extra passes rather than dozens, but it is the same O(n * groups)-for-an-O(n)-answer idiom
    # the split and multiclass paths carry, and it moves with them.
    from ._grouping import group_indices_by_label

    _order, _bounds, _bins = group_indices_by_label(bin_idx)
    for _i, b in enumerate(sorted(_bins.tolist())):
        _j = int(np.flatnonzero(_bins == b)[0])
        rows = _order[_bounds[_j] : _bounds[_j + 1]]
        lo_sz, hi_sz = int(2**b), int(2 ** (b + 1)) - 1
        label = f"{lo_sz}" if lo_sz == hi_sz else f"{lo_sz}-{hi_sz}"
        # Per-bin bootstrap-over-queries 95% CI: a wide bracket on a sparse bin flags its mean is not yet pinned down.
        # It rides the error bars rather than the tick label: as text it made every category ~24 chars, which at
        # xtick_rotation ran out of the panel and printed over the panel below. An interval is a visual channel.
        bmean, blo, bhi = bootstrap_ndcg_ci(vals_v[rows])
        categories.append(label)
        means.append(bmean)
        err_lo.append(max(0.0, bmean - blo))
        err_hi.append(max(0.0, bhi - bmean))
        hover.append(f"{label} docs/query: n={rows.size:_} queries, mean={bmean:.3f}, 95% CI [{blo:.3f}, {bhi:.3f}]")
    _omean, olo, ohi = bootstrap_ndcg_ci(vals_v)
    return BarPanelSpec(
        categories=tuple(categories),
        values=np.asarray(means),
        title=f"Mean NDCG@10 by query size (small groups inflate NDCG; overall 95% CI [{olo:.3f}, {ohi:.3f}])",
        xlabel="Query size (docs per query, log2 bins); bars carry the per-bin 95% CI",
        ylabel="Mean NDCG@10 (higher is better)",
        value_err=(np.asarray(err_lo), np.asarray(err_hi)),
        hovertext=tuple(hover),
    )


def _lift_panel(y_true, y_score, group_ids, shared: Optional[dict] = None) -> LinePanelSpec:
    """Cumulative-relevance lift curve.

    For each rank position 1..max_q (capped at 50), the average across queries of cumulative relevance accumulated up to that position,
    normalised by the per-query best-possible cumulative relevance at the same position.
    """
    from mlframe.metrics.shared import lift_curve_kernel as _lift_curve_kernel

    sorted_y_true, sorted_y_score, group_starts, sizes = _sorted_layout(y_true, y_score, group_ids, shared)
    max_k = min(int(sizes.max(initial=1)), 50)
    if max_k < 1:
        max_k = 1
    lift_sums, counts = _lift_curve_kernel(sorted_y_true, sorted_y_score, group_starts, max_k)
    lift = lift_sums / np.maximum(counts, 1)
    top_lift = float(lift[0]) if lift.size else float("nan")
    at10 = float(lift[min(9, lift.size - 1)]) if lift.size else float("nan")
    return LinePanelSpec(
        x=np.arange(1, max_k + 1, dtype=np.float64),
        y=lift,
        title=(f"Cumulative-relevance lift (rank 1 captures {top_lift:.1%} of the ideal, " f"rank 10 {at10:.1%})"),
        xlabel="Rank position (1-indexed)",
        ylabel="Cumulative relevance / ideal",
    )


def _mrr_dist_panel(y_true, y_score, group_ids, shared: Optional[dict] = None) -> PanelSpec:
    """Per-query reciprocal rank distribution.

    For each query, reciprocal of the 1-indexed rank of the first relevant doc in the score-sorted order; queries with no relevant doc
    contribute 0.
    """
    from mlframe.metrics.shared import per_query_mrr_kernel as _per_query_mrr_kernel

    from ._sampling import prebin_histogram

    sorted_y_true, sorted_y_score, group_starts, _ = _sorted_layout(y_true, y_score, group_ids, shared)
    rrs_raw = _per_query_mrr_kernel(sorted_y_true, sorted_y_score, group_starts)
    # The kernel returns NaN for a query with NO relevant document. Mapping that to 0.0 conflated "the ranker buried
    # the answer" with "there was no answer to find", and silently dragged MRR down in proportion to how many such
    # queries the evaluation set happened to contain.
    undefined = int(np.isnan(rrs_raw).sum())
    rrs = rrs_raw[~np.isnan(rrs_raw)]
    if rrs.size == 0:
        return AnnotationPanelSpec(
            text=(f"MRR unavailable: none of the {undefined:,} queries has a relevant document, so reciprocal rank is " "undefined for every one of them."),
            title="Reciprocal rank distribution",
        )
    mrr = float(np.mean(rrs))
    excluded_note = f"; {undefined:,} queries with no relevant doc excluded" if undefined else ""
    heights, centers, width = prebin_histogram(rrs, 20, True)
    return HistogramPanelSpec(
        values=cast(np.ndarray, heights) if centers is not None else rrs,
        bins=20,
        bin_centers=centers,
        bin_width=width,
        title=f"Per-query Reciprocal Rank (MRR={mrr:.3f} over {rrs.size:,} queries{excluded_note})",
        xlabel="Reciprocal rank (1 = first hit at top)",
        ylabel="Density",
        density=True,
    )


def _score_by_rel_panel(y_true, y_score, group_ids, shared: Optional[dict] = None) -> PanelSpec:
    """Predicted-score distribution per relevance grade.

    Well-separated violins = ranker correctly orders grades. Heavily
    overlapping = ranker is confused (or grades are noisy).

    Continuous-relevance handling: when relevance grades have many
    unique values (continuous regression-style scores leaking into
    LTR, or fine-grained graded relevance > 12 levels), the panel
    BINS the relevance into quartile buckets (Q1..Q4) rather than
    rendering one violin per unique value. Without this, an LTR call
    with continuous relevance produces 50+ overlapping x-tick labels
    that make the chart unreadable.

    Sampling: each group passes through ``subsample_for_density``
    (cap=5000) before ``violinplot``'s ``gaussian_kde``. On 1M-row LTR
    each Q1-Q4 quartile holds ~250k scores and would otherwise spend
    seconds per chart in KDE. Group labels still carry the full
    pre-sampling counts.
    """
    from ._sampling import subsample_for_density
    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score, dtype=np.float64)

    if y_true_arr.size == 0:
        return ViolinPanelSpec(
            groups=(np.array([0.0]),), group_labels=("(no data)",),
            title="Predicted score by relevance grade",
            xlabel="Relevance grade", ylabel="Predicted score",
        )

    # Decide: discrete-grade path or quartile-bin path?
    # - Float dtype with non-integer values → quartile path.
    # - Integer dtype with > 12 unique values → quartile path.
    # - Otherwise → original discrete-grade path.
    is_float_continuous = y_true_arr.dtype.kind == "f" and not np.array_equal(y_true_arr, np.round(y_true_arr))
    unique_vals_full = None
    if is_float_continuous:
        unique_vals_full = np.unique(y_true_arr)
        n_unique = int(unique_vals_full.size)
    else:
        # Integer-valued grades: the value range bounds the number of distinct grades, so a narrow range needs no full scan. The old probe looked at the
        # first 50k rows only, so data sorted with few early grades took the discrete path and drew one violin per grade (audit 20-F19).
        span = float(np.nanmax(y_true_arr)) - float(np.nanmin(y_true_arr)) + 1.0
        if span <= 12:
            n_unique = int(np.unique(y_true_arr[:50_000]).size)  # at most 12 distinct values exist in total
        else:
            unique_vals_full = np.unique(y_true_arr)
            n_unique = int(unique_vals_full.size)

    use_quartile_bins = is_float_continuous or n_unique > 12

    groups: List[np.ndarray] = []
    labels: List[str] = []
    if use_quartile_bins:
        # 4 quartile buckets — readable, captures rank monotonicity.
        edges = np.quantile(y_true_arr, [0.0, 0.25, 0.5, 0.75, 1.0])
        # Deduplicate edges in case of heavy ties.
        edges_unique = np.unique(edges)
        if len(edges_unique) < 2:
            # Degenerate (single-value relevance) → one violin
            groups = [subsample_for_density(y_score_arr, seed=0)]
            labels = [f"rel={edges[0]:.3g} (n={len(y_score_arr)})"]
        else:
            n_bins = len(edges_unique) - 1
            for i in range(n_bins):
                lo, hi = edges_unique[i], edges_unique[i + 1]
                if i == n_bins - 1:
                    mask = (y_true_arr >= lo) & (y_true_arr <= hi)
                else:
                    mask = (y_true_arr >= lo) & (y_true_arr < hi)
                if mask.any():
                    full = y_score_arr[mask]
                    groups.append(subsample_for_density(full, seed=i))
                    qlabel = ("Q1", "Q2", "Q3", "Q4")[i] if n_bins == 4 else f"B{i+1}"
                    labels.append(f"{qlabel} [{lo:.3g}..{hi:.3g}] (n={int(mask.sum()):_})")
    else:
        # Discrete-grade path (n_unique <= 12). The head probe above may miss grades that only appear later in the array, so the grade list
        # always comes from a full-array unique (vectorised ~20 ms at 2M; the prior python set-comprehension over .tolist() cost ~0.25 s).
        grades_arr = unique_vals_full if unique_vals_full is not None else np.unique(y_true_arr)
        for idx, g_raw in enumerate(grades_arr):
            g = int(g_raw)
            mask = y_true_arr == g
            if mask.any():
                full = y_score_arr[mask]
                groups.append(subsample_for_density(full, seed=idx))
                labels.append(f"rel={g} (n={int(mask.sum()):_})")

    if not groups:
        return AnnotationPanelSpec(
            text="Predicted score by relevance grade unavailable: no row carries both a finite score and a relevance grade.",
            title="Predicted score by relevance grade",
        )

    return ViolinPanelSpec(
        groups=tuple(groups),
        group_labels=tuple(labels),
        title="Predicted score by relevance grade",
        xlabel="Relevance grade",
        ylabel="Predicted score",
    )


def _top1_correct_by_bucket(sorted_y_true, sorted_y_score, group_starts, sizes, buckets) -> Tuple[list, list]:
    """Per query-size bucket: ``(n queries whose top-scored doc holds the query's max relevance, n scorable queries)``, vectorised over the group-sorted layout (20-F20).

    A query is scored when it has at least 2 documents, a positive max relevance and at least one finite score. The top doc is the FIRST document with the maximum
    score among the non-NaN ones (``np.nanargmax`` semantics); a tie on relevance with the max counts as correct. Replaces a Python loop over every query.
    """
    n_groups = int(sizes.size)
    starts = np.asarray(group_starts[:-1], dtype=np.int64)
    rels = np.asarray(sorted_y_true)
    scores = np.asarray(sorted_y_score, dtype=np.float64)
    gid = np.repeat(np.arange(n_groups), sizes)
    rel_max = np.maximum.reduceat(rels, starts)
    any_finite = np.add.reduceat(np.isfinite(scores).astype(np.int64), starts) > 0
    valid = ~np.isnan(scores)
    fill = np.where(valid, scores, -np.inf)
    gmax = np.maximum.reduceat(fill, starts)
    hit_pos = np.flatnonzero(valid & (fill == gmax[gid]))
    first_g, first_idx = np.unique(gid[hit_pos], return_index=True)
    top_pos = np.full(n_groups, -1, dtype=np.int64)
    top_pos[first_g] = hit_pos[first_idx]
    scored = (sizes >= 2) & (rel_max > 0) & any_finite & (top_pos >= 0)
    is_correct = np.zeros(n_groups, dtype=bool)
    is_correct[scored] = rels[top_pos[scored]] == rel_max[scored]
    correct, counts = [], []
    for blo, bhi in buckets:
        in_bucket = scored & (sizes >= blo) & (sizes <= bhi)
        counts.append(int(in_bucket.sum()))
        correct.append(int((in_bucket & is_correct).sum()))
    return correct, counts


def _top1_by_qsize_panel(y_true, y_score, group_ids, shared: Optional[dict] = None) -> PanelSpec:
    """Top-1 accuracy bucketed by query size, as a categorical bar.

    For each query-size bucket, the fraction of queries whose top-scored document also holds the highest relevance
    in that query. Reveals whether the model degrades on tiny or huge queries.

    Two things this used to get wrong. It rebuilt the query grouping with its own full sort instead of reading the
    shared one every other panel uses; and it drew a LINE against fabricated bucket MIDPOINTS (``16+`` became 21),
    so the x axis carried invented positions and the line interpolated between buckets that have no meaningful
    distance between them. A bar over the bucket labels states exactly what was measured.
    """
    sorted_y_true, sorted_y_score, group_starts, sizes = _sorted_layout(y_true, y_score, group_ids, shared)
    buckets = [(2, 3), (4, 5), (6, 8), (9, 15), (16, 10**9)]
    correct, counts = _top1_correct_by_bucket(sorted_y_true, sorted_y_score, group_starts, sizes, buckets)
    accs = np.array([(c / n_) if n_ > 0 else np.nan for c, n_ in zip(correct, counts)])
    populated = np.flatnonzero(np.array(counts) > 0)
    if populated.size == 0:
        return AnnotationPanelSpec(
            text=("Top-1 accuracy by query size unavailable: no query has at least 2 documents AND at least one "
                  "relevant document, so there is no top-1 decision to score."),
            title="Top-1 accuracy by query size",
        )
    cats = tuple((f"{buckets[b][0]}-{buckets[b][1]}" if buckets[b][1] < 10**9 else f"{buckets[b][0]}+") + f"\n(n={counts[b]:,} queries)" for b in populated)
    return BarPanelSpec(
        categories=cats,
        values=accs[populated],
        title="Top-1 accuracy by query size (correct = the top-scored doc holds the query's max relevance)",
        xlabel="Query size (documents per query)",
        ylabel="Top-1 accuracy (higher is better)",
        colors=("steelblue",),
        hovertext=tuple(f"{cats[i].splitlines()[0]}: {correct[b]:,} of {counts[b]:,} queries correct" for i, b in enumerate(populated)),
    )

# ----------------------------------------------------------------------------
# Token registry + composer
# ----------------------------------------------------------------------------


_TOKEN_BUILDERS: Dict[str, Callable] = {
    "NDCG_K": _ndcg_k_panel,
    "NDCG_DIST": _ndcg_dist_panel,
    "NDCG_BY_QSIZE": _ndcg_by_qsize_panel,
    "LIFT": _lift_panel,
    "MRR_DIST": _mrr_dist_panel,
    "SCORE_BY_REL": _score_by_rel_panel,
    "TOP1_BY_QSIZE": _top1_by_qsize_panel,
}

ALLOWED_LTR_PANEL_TOKENS = frozenset(_TOKEN_BUILDERS)

# One sentence per token, joined for the tokens ACTUALLY rendered (see ``_captions.caption_for_tokens``). The
# figure-level caption used to describe the DEFAULT template, so a caller asking for a narrower mix read about
# panels that were not on their figure.
_TOKEN_CAPTIONS: Dict[str, str] = {
    "NDCG_K": ("NDCG@k discounts a relevant document by its rank, so improvements at the top of a list count for more than the same move deeper down."),
    "NDCG_DIST": (
        "The per-query NDCG distribution shows whether an average is carried by most queries or rescued by a few; a long left tail is queries the ranker fails outright."
    ),
    "NDCG_BY_QSIZE": (
        "NDCG by query size separates ranking skill from list length: short lists score high mechanically, because there is less room to be wrong."
    ),
    "MRR_DIST": ("MRR looks only at the FIRST relevant hit, so it is the metric to read when a user stops at the first useful result."),
    "TOP1_BY_QSIZE": (
        "Top-1 accuracy by query size carries each bucket's query count, because a bucket of a dozen queries is not comparable to one of thousands."
    ),
    "LIFT": ("Lift compares the ranker against a random ordering of the same lists; a lift near 1 means the score adds nothing over shuffling."),
    "SCORE_BY_REL": ("Score by relevance grade checks that the model's scores are MONOTONE in the label, which the aggregate metrics assume but never verify."),
}


def compose_ltr_figure(
    y_true: Any,
    y_score: np.ndarray,
    group_ids: Any,
    *,
    panels_template: str = "NDCG_K NDCG_DIST NDCG_BY_QSIZE LIFT MRR_DIST SCORE_BY_REL",
    suptitle: str = "",
    max_cols: int = 2,
    cell_width: float = 6.0,
    cell_height: float = 4.0,
) -> FigureSpec:
    """Build an LTR quality FigureSpec from a panel template.

    Inputs: 1-D arrays of length N (per-row relevance, predicted score,
    query id). At least one query with >=2 docs and graded relevance is
    required; degenerate queries (singleton or single-grade) are
    skipped per-panel.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=np.float64)
    group_ids = np.asarray(group_ids)
    if not (y_true.ndim == 1 and y_score.ndim == 1 and group_ids.ndim == 1):
        raise ValueError(f"LTR panels require 1-D inputs; got shapes " f"{y_true.shape}, {y_score.shape}, {group_ids.shape}")
    if not (len(y_true) == len(y_score) == len(group_ids)):
        raise ValueError(f"length mismatch: y_true={len(y_true)}, y_score={len(y_score)}, " f"group_ids={len(group_ids)}")

    tokens = parse_panel_template(panels_template)
    unknown = [t for t in tokens if t not in _TOKEN_BUILDERS]
    if unknown:
        from mlframe.reporting.catalog import unknown_panel_tokens_message
        raise ValueError(unknown_panel_tokens_message("learning_to_rank", "LTR", unknown))
    # One shared cache per figure: the group sort + per-query NDCG kernel results are reused by every panel that needs them.
    shared: Dict[str, object] = {}
    panels: List[PanelSpec] = [_TOKEN_BUILDERS[tok](y_true, y_score, group_ids, shared) for tok in tokens]
    grid = pack_panels(panels, max_cols=max_cols)
    n_rows = len(grid)
    n_cols = max_cols if grid else 0
    return FigureSpec(
        suptitle=suptitle,
        panels=grid,
        figsize=figsize_for_grid(n_rows, n_cols, cell_width=cell_width, cell_height=cell_height),
        caption=caption_for_tokens(
            "How to read: these panels score a RANKING within each query group, so every number is an average over queries and the per-query spread matters as much as its mean.",
            tokens,
            _TOKEN_CAPTIONS,
        ),
    )


__all__ = [
    "ALLOWED_LTR_PANEL_TOKENS",
    "compose_ltr_figure",
    "bootstrap_ndcg_ci",
    "DEFAULT_BOOTSTRAP_B",
]
