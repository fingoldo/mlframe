"""Cross-split OVERFITTING panel: one model's headline metrics across train / val / test (+OOF), side by side.

``compose_split_comparison_figure`` answers the first question a data scientist asks of any model -- "how big is the
train-test gap?" -- which the per-split model card cannot show because it only ever describes ONE split in isolation.
This view puts the splits next to each other: a grouped-bar panel of the task-appropriate headline metrics (one bar
per split per metric), a delta table of the train->val, val->test and train->test change per metric, and a single
traffic-light OVERFIT verdict driven by the degradation on the headline discrimination metric.

Classification headline: ROC_AUC / PR_AUC / ECE / Brier / KS. Regression headline: RMSE / MAE / R2 / bias. Metrics are
computed once per split through the SAME kernels the model card uses (``_classification_metrics`` over one ``_ScoreSort``,
``_regression_metrics``); raw arrays are subsampled per split before the metric pass so a 100M-row split stays cheap. A
split with only one class / no finite pairs is annotated rather than faked, and missing splits simply do not appear.

The overfit rule is deliberately simple and stated: for classification a train->test ROC_AUC drop above a threshold
fires RED (large) / AMBER (moderate); for regression a test RMSE materially larger than train RMSE (ratio) fires the
same. The verdict object carries the gap + reason so triage code and tests can read it without rendering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from mlframe.reporting.charts._layout import figsize_for_grid
from mlframe.reporting.charts.binary import _ScoreSort, _finite_binary
from mlframe.reporting.charts.model_card import _classification_metrics, _regression_metrics
from mlframe.reporting.charts.regression import _finite_pair
from mlframe.reporting.spec import AnnotationPanelSpec, BarPanelSpec, FigureSpec, PanelSpec

# Canonical split order so train always reads leftmost and the eye walks train -> val -> test -> oof. Any other split
# name is appended after these in first-seen order.
_SPLIT_ORDER: Tuple[str, ...] = ("train", "val", "test", "oof")

# Headline metrics per task: (display name, key in the metric dict, higher_is_better). The first entry is the
# discrimination metric the overfit verdict is built on.
_CLF_HEADLINE: Tuple[Tuple[str, str, bool], ...] = (
    ("ROC_AUC", "ROC_AUC", True), ("PR_AUC", "PR_AUC", True),
    ("KS", "KS", True), ("ECE", "ECE", False), ("Brier", "Brier", False),
)
_REG_HEADLINE: Tuple[Tuple[str, str, bool], ...] = (
    ("R2", "R2", True), ("RMSE", "RMSE", False), ("MAE", "MAE", False), ("bias", "bias", False),
)

# Overfit thresholds. Classification: a train->test ROC_AUC drop is the canonical overfit signature. >0.10 is a serious
# gap (RED); 0.03-0.10 is worth a flag (AMBER); below that the model generalizes (GREEN). Regression mirrors it on the
# test/train RMSE ratio (test error inflated relative to train): >1.50x RED, 1.15-1.50x AMBER.
AUC_GAP_RED: float = 0.10
AUC_GAP_AMBER: float = 0.03
RMSE_RATIO_RED: float = 1.50
RMSE_RATIO_AMBER: float = 1.15

# Per-split subsample cap before the metric pass (metrics are stable far below this; the cap bounds the O(n log n) sort).
_METRIC_SUBSAMPLE: int = 200_000

# One stable color per split so the same split is the same color across every metric group.
_SPLIT_COLORS: Dict[str, str] = {
    "train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c", "oof": "#9467bd",
}
_FALLBACK_COLORS: Tuple[str, ...] = ("#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf")
# Confusing val with test changes the conclusion on this chart, so the split identity must not ride on hue alone.
_SPLIT_HATCHES: Dict[str, str] = {"train": "", "val": "//", "test": "xx", "oof": "..", "oos": "xx"}
_FALLBACK_HATCHES: Tuple[str, ...] = ("", "//", "xx", "..", "\\\\")


@dataclass(frozen=True)
class OverfitVerdict:
    """The cross-split overfit traffic-light + the gap that drove it (read by tests / triage, not just drawn)."""

    color: str  # "green" / "amber" / "red" / "unknown"
    label: str  # short headline, e.g. "GENERALIZES" / "MILD OVERFIT" / "OVERFIT"
    reason: str  # human-readable justification incl. the headline gap
    gap: float  # the headline degradation (train->test AUC drop, or test/train RMSE ratio)
    metric: str  # the metric the gap is measured on


def _order_splits(names: Sequence[str]) -> List[str]:
    """Canonical-then-first-seen split ordering so train/val/test/oof read left-to-right."""
    present = list(names)
    ordered = [s for s in _SPLIT_ORDER if s in present]
    ordered.extend(s for s in present if s not in _SPLIT_ORDER)
    return ordered


def _split_hatch(name: str, idx: int) -> str:
    """Fill pattern per split, so train/val/test stay distinguishable without relying on hue alone."""
    return _SPLIT_HATCHES.get(name.lower(), _FALLBACK_HATCHES[idx % len(_FALLBACK_HATCHES)])


def _split_color(name: str, idx: int) -> str:
    """Look up a split's chart color by its canonical name (train/val/test), falling back to a cycling palette entry keyed on position for any unrecognized split name."""
    return _SPLIT_COLORS.get(name.lower(), _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)])


def _subsample(*arrays: np.ndarray, cap: int, seed: int) -> Tuple[np.ndarray, ...]:
    """Aligned per-split subsample to ``cap`` rows (shared index across the passed arrays); identity below the cap."""
    n = arrays[0].shape[0]
    if n <= cap:
        return arrays
    idx = np.sort(np.random.default_rng(seed).choice(n, size=cap, replace=False))
    return tuple(a[idx] for a in arrays)


def _metrics_for_split(
    task: str, entry: Mapping[str, Any], threshold: float, subsample: int, seed: int,
) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    """Compute one split's headline metrics, reusing the model-card kernels. Returns (metrics, annotation).

    ``annotation`` is non-None only on a degenerate split (single class / no finite pairs); ``metrics`` is then None.
    Precomputed metrics passed via ``entry["metrics"]`` short-circuit the raw-array path (no recompute, no kernels).
    """
    pre = entry.get("metrics")
    if pre:
        return {str(k): float(v) for k, v in pre.items()}, None

    if task in ("classification", "binary"):
        score = entry.get("y_score")
        if score is None:
            score = entry.get("y_pred")
        if score is None or entry.get("y_true") is None:
            return None, "no y_true / y_score"
        # A binary panel takes the positive-class column of a (n, 2) predict_proba; any other matrix is refused rather than
        # raveled against an n-length label vector, which silently mis-pairs labels and scores (21-F28).
        score_arr = np.asarray(score)
        if score_arr.ndim == 2:
            if score_arr.shape[1] != 2:
                raise ValueError(f"binary split score must be 1-D or (n, 2); got shape {score_arr.shape}")
            score = score_arr[:, 1]
        yt, ys = _finite_binary(entry["y_true"], score)
        if yt.size == 0:
            return None, "no finite (label, score) pairs"
        if (yt == 1).sum() == 0 or (yt == 0).sum() == 0:
            return None, "single class -- discrimination undefined"
        # Counts describe the whole split: the AUC noise bar and the legend would otherwise report the subsample cap (21-F11).
        n_rows_full, n_pos_full, n_neg_full = float(yt.size), float((yt == 1).sum()), float((yt == 0).sum())
        yt, ys = _subsample(yt, ys, cap=subsample, seed=seed)
        sort = _ScoreSort(yt, ys)
        _m = _classification_metrics(sort, yt, ys, threshold)
        _m["n_rows"] = n_rows_full
        _m["n_pos"] = n_pos_full
        _m["n_neg"] = n_neg_full
        return _m, None

    if task == "regression":
        pred = entry.get("y_pred")
        if pred is None:
            pred = entry.get("y_score")
        if pred is None or entry.get("y_true") is None:
            return None, "no y_true / y_pred"
        yt, yp = _finite_pair(entry["y_true"], pred)
        if yt.size == 0:
            return None, "no finite (y_true, y_pred) pairs"
        n_rows_full = float(yt.size)
        yt, yp = _subsample(yt, yp, cap=subsample, seed=seed)
        m = _regression_metrics(yt, yp)
        m["y_std"] = float(np.std(yt))  # carried for the 0-1 quality normalization of RMSE/MAE/|bias| bars
        m["n_rows"] = n_rows_full
        return m, None

    raise ValueError(f"unknown task {task!r}; expected 'classification'/'binary'/'regression'")


def _auc_gap_se(m_lo: Mapping[str, float], m_hi: Mapping[str, float]) -> float:
    """Standard error of a train-test AUC GAP under the null of equal AUCs, from each split's class counts.

    A Mann-Whitney AUC has null variance ``(n_pos + n_neg + 1) / (12 * n_pos * n_neg)``; the two splits are
    independent, so the gap's variance is their sum. Without this the fixed 0.03 AMBER line fires on pure noise at a
    few hundred rows and stays silent at a genuine 0.02 gap on a million.
    """
    def _var(m):
        """Null variance of one split's AUC, or NaN when the class counts were not carried."""
        npos = float(m.get("n_pos", 0.0) or 0.0)
        nneg = float(m.get("n_neg", 0.0) or 0.0)
        if npos <= 0 or nneg <= 0:
            return float("nan")
        return (npos + nneg + 1.0) / (12.0 * npos * nneg)

    total = _var(m_lo) + _var(m_hi)
    return float(np.sqrt(total)) if np.isfinite(total) else float("nan")


def _overfit_verdict(task: str, per_metrics: Mapping[str, Dict[str, float]]) -> OverfitVerdict:
    """Traffic-light overfit verdict from the train->test degradation on the headline discrimination metric.

    Needs both 'train' and 'test' present; if either is missing it falls back to the widest available pair
    (first vs last split in canonical order) so a train+oof or val+test pairing still gets a verdict.
    """
    ordered = _order_splits(list(per_metrics.keys()))
    lo = "train" if "train" in per_metrics else (ordered[0] if ordered else None)
    hi = "test" if "test" in per_metrics else (ordered[-1] if ordered else None)
    if lo is None or hi is None or lo == hi:
        # "unknown", never "green": a green light is a POSITIVE claim that the model generalises, and
        # rendering one when nothing could be measured is the most misleading outcome available here.
        return OverfitVerdict("unknown", "NOT MEASURED", "need >= 2 splits to measure a train-test gap", 0.0, "")

    if task in ("classification", "binary"):
        a_train = per_metrics[lo].get("ROC_AUC", float("nan"))
        a_test = per_metrics[hi].get("ROC_AUC", float("nan"))
        gap = float(a_train - a_test)
        if not np.isfinite(gap):
            return OverfitVerdict("unknown", "NOT MEASURED", "ROC_AUC missing or non-finite on a split", 0.0, "ROC_AUC")
        se = _auc_gap_se(per_metrics[lo], per_metrics[hi])
        noise_bar = 2.0 * se if np.isfinite(se) else 0.0
        if gap >= max(AUC_GAP_RED, noise_bar):
            color, label = "red", "OVERFIT"
        elif gap >= max(AUC_GAP_AMBER, noise_bar):
            color, label = "amber", "MILD OVERFIT"
        else:
            color, label = "green", "GENERALIZES"
        _n_lo = int(per_metrics[lo].get("n_rows", 0) or 0)
        _n_hi = int(per_metrics[hi].get("n_rows", 0) or 0)
        # No fabricated "n=0/0" when a caller passes precomputed metrics without row counts: say the counts are
        # unavailable rather than print a zero that reads as a measurement.
        if np.isfinite(se) and noise_bar > 0:
            _bar_note = f"; noise bar 2*SE={noise_bar:.3f} at n={_n_lo:,}/{_n_hi:,}"
        elif _n_lo or _n_hi:
            _bar_note = f"; n={_n_lo:,}/{_n_hi:,}"
        else:
            _bar_note = "; row counts unavailable, so the fixed threshold was used rather than a noise bar"
        reason = f"{lo}->{hi} ROC_AUC drop {gap:+.3f} ({a_train:.3f} -> {a_test:.3f}){_bar_note}"
        return OverfitVerdict(color, label, reason, gap, "ROC_AUC")

    r_train = per_metrics[lo].get("RMSE", float("nan"))
    r_test = per_metrics[hi].get("RMSE", float("nan"))
    # Compare RMSE relative to each split's own target spread (~sqrt(1 - R^2)), not raw RMSE: when a later split's
    # target is simply smaller its raw RMSE drops with it. A production chart called a model GENERALIZES on a 0.30x raw
    # ratio (12.4 -> 3.7) while R^2 fell from 0.02 to -0.90, because test's target mean was 0.26 against val's 1.26.
    s_train = float(per_metrics[lo].get("y_std", 0.0) or 0.0)
    s_test = float(per_metrics[hi].get("y_std", 0.0) or 0.0)
    scaled = s_train > 0 and s_test > 0
    if scaled:
        n_train, n_test = r_train / s_train, r_test / s_test
        ratio = float(n_test / n_train) if n_train > 0 else float("inf")
    else:
        ratio = float(r_test / r_train) if r_train > 0 else float("inf")
    if not np.isfinite(ratio):
        return OverfitVerdict("unknown", "NOT MEASURED", "RMSE undefined on a split (zero train error?)", 0.0, "RMSE")
    if ratio >= RMSE_RATIO_RED:
        color, label = "red", "OVERFIT"
    elif ratio >= RMSE_RATIO_AMBER:
        color, label = "amber", "MILD OVERFIT"
    else:
        color, label = "green", "GENERALIZES"
    reason = (
        f"{lo}->{hi} RMSE/std(y) ratio {ratio:.2f}x ({r_train / s_train:.3g} -> {r_test / s_test:.3g}; raw RMSE {r_train:.4g} -> {r_test:.4g})"
        if scaled
        else f"{lo}->{hi} RMSE ratio {ratio:.2f}x ({r_train:.4g} -> {r_test:.4g})"
    )
    return OverfitVerdict(color, label, reason, ratio, "RMSE")


def _grouped_bar_panel(
    task: str, splits: List[str], per_metrics: Mapping[str, Dict[str, float]], verdict_color: str,
) -> PanelSpec:
    """Grouped bars: one group per headline metric, one bar per split. Lower-is-better metrics shown as 0-1 quality.

    Every metric is mapped into a comparable [0,1] 'quality' so bars share one axis: higher-is-better metrics clip to
    [0,1] directly; lower-is-better (ECE/Brier/RMSE/MAE/|bias|) map to ``max(0, 1 - normalized)`` so a tall bar always
    reads 'good'. RMSE/MAE/|bias| are normalized by the train target spread (carried in the metric dict as 'y_std')
    when present, else left raw-clipped. The point of the panel is the cross-split COMPARISON within each group.
    """
    headline = _CLF_HEADLINE if task in ("classification", "binary") else _REG_HEADLINE
    cats = tuple(disp for disp, _, _ in headline)
    # The scale used to be read from "train" only, so a figure built without a train split divided by a 1e-12 floor
    # and every RMSE/MAE/bias bar flattened to zero -- a perfect-model reading produced by a missing dictionary key.
    # Fall back to the first split that carries a usable spread, and drop the affected metrics when none does.
    y_std = 0.0
    for _s in ("train", *splits):
        _cand = float(per_metrics.get(_s, {}).get("y_std", 0.0) or 0.0)
        if np.isfinite(_cand) and _cand > 0.0:
            y_std = _cand
            break
    scaled_ok = y_std > 0.0
    series: List[np.ndarray] = []
    colors: List[str] = []
    hatches: List[str] = []
    for i, s in enumerate(splits):
        m = per_metrics[s]
        # Each split's error is scaled by ITS OWN target spread: splits whose targets differ in size are otherwise
        # compared on units, and a split with a smaller target looks better for no reason.
        _own = float(m.get("y_std", 0.0) or 0.0)
        split_std = _own if np.isfinite(_own) and _own > 0 else y_std
        row: List[float] = []
        for _, key, higher in headline:
            raw = m.get(key, float("nan"))
            if not np.isfinite(raw):
                row.append(float("nan"))  # a missing metric is a gap, not a zero-quality bar
                continue
            if higher:
                q = raw
            elif key in ("RMSE", "MAE", "bias"):
                if not scaled_ok:
                    row.append(float("nan"))  # NaN leaves a gap; a zero bar would read as "perfectly wrong"
                    continue
                q = 1.0 - min(1.0, abs(raw) / split_std)
            else:
                q = 1.0 - abs(raw)
            row.append(float(np.clip(q, 0.0, 1.0)))
        series.append(np.asarray(row, dtype=np.float64))
        colors.append(_split_color(s, i))
        hatches.append(_split_hatch(s, i))
    return BarPanelSpec(
        categories=cats,
        values=tuple(series),
        # n per split, always: the audit's point is that a gap read without the row counts behind it is unreadable.
        series_labels=tuple(f"{s} (n={int(per_metrics[s].get('n_rows', 0) or 0):,})" if per_metrics.get(s, {}).get("n_rows") else s for s in splits),
        title=(
            "Headline metrics per split (taller = better, [0,1]) -- "
            f"{ {'green': 'generalises', 'amber': 'watch the gap', 'red': 'overfit', 'unknown': 'not measured'}.get(verdict_color, 'not measured') }"
        ),
        xlabel="metric",
        ylabel="quality",
        colors=tuple(colors),
        hatches=tuple(hatches),
    )


def _delta_table_panel(
    task: str, splits: List[str], per_metrics: Mapping[str, Dict[str, float]], verdict: OverfitVerdict,
) -> AnnotationPanelSpec:
    """Compact delta table: train->val, val->test and train->test RAW change per headline metric + the overfit verdict.

    Deltas are reported on the raw metric (not the 0-1 quality) so the numbers match what a DS reads off a metrics
    table. Only transitions whose both endpoints are present are shown.
    """
    headline = _CLF_HEADLINE if task in ("classification", "binary") else _REG_HEADLINE
    transitions: List[Tuple[str, str]] = []
    for a, b in (("train", "val"), ("val", "test"), ("train", "test")):
        if a in per_metrics and b in per_metrics:
            transitions.append((a, b))
    # Fall back to consecutive present-split transitions when the canonical ones are absent (e.g. train+oof only).
    if not transitions and len(splits) >= 2:
        transitions = [(splits[i], splits[i + 1]) for i in range(len(splits) - 1)]
        if len(splits) > 2:
            transitions.append((splits[0], splits[-1]))

    # "unknown" gets its own marker. It previously fell through to the [RED] default, which is a different
    # wrong answer from the green one: both assert a finding where none was measured.
    dot = {"green": "[GREEN]", "amber": "[AMBER]", "red": "[RED]", "unknown": "[NOT MEASURED]"}.get(verdict.color, "[NOT MEASURED]")
    lines: List[str] = [f"{dot} {verdict.label}", verdict.reason, ""]
    header = f"{'metric':<9s}" + "".join(f"{a[:2]}->{b[:2]}".ljust(8) for a, b in transitions)
    lines.append(header)
    for disp, key, _ in headline:
        cells: List[str] = []
        for a, b in transitions:
            va, vb = per_metrics[a].get(key, float("nan")), per_metrics[b].get(key, float("nan"))
            cells.append(f"{(vb - va):+.3f}" if np.isfinite(va) and np.isfinite(vb) else "  n/a ")
        lines.append(f"{disp:<9s}" + "".join(f"{c:<8s}" for c in cells))
    return AnnotationPanelSpec(text="\n".join(lines), title="Cross-split deltas + overfit verdict", fontsize=10, monospace=True)


def _canonical_split_names(per_split: Mapping[str, Any]) -> Dict[str, Any]:
    """``per_split`` keyed by lower-case stripped names. The ordering, the train/test pair of the overfit verdict and the delta transitions all look splits up
    as "train" / "val" / "test", so "Train" / "Test" silently fell back to insertion order and could flip the sign of the AUC gap."""
    out: Dict[str, Any] = {}
    origin: Dict[str, Any] = {}
    for k, v in per_split.items():
        key = str(k).strip().lower()
        # Two spellings of one split ("Train" and "train") would silently overwrite each other (21-F27).
        if key in out:
            raise ValueError(f"per_split keys {origin[key]!r} and {k!r} name the same split after normalisation")
        out[key] = v
        origin[key] = k
    return out


def overfit_verdict(
    *,
    task: str,
    per_split: Mapping[str, Mapping[str, Any]],
    threshold: float = 0.5,
    subsample: int = _METRIC_SUBSAMPLE,
    seed: int = 0,
) -> OverfitVerdict:
    """Compute the cross-split overfit verdict without building a figure (triage / tests).

    ``per_split`` maps split name -> ``{"y_true", "y_score"/"y_pred"}`` (raw arrays) or ``{"metrics": {...}}``
    (precomputed). Raises when fewer than two non-degenerate splits are available.
    """
    per_metrics: Dict[str, Dict[str, float]] = {}
    for name, entry in _canonical_split_names(per_split).items():
        m, _ = _metrics_for_split(task, entry, threshold, subsample, seed)
        if m is not None:
            per_metrics[name] = m
    if len(per_metrics) < 2:
        raise ValueError("overfit verdict needs >= 2 non-degenerate splits")
    return _overfit_verdict(task, per_metrics)


def compose_split_comparison_figure(
    per_split: Mapping[str, Mapping[str, Any]],
    task: str,
    *,
    model_name: str = "model",
    threshold: float = 0.5,
    subsample: int = _METRIC_SUBSAMPLE,
    seed: int = 0,
    suptitle: Optional[str] = None,
    cell_width: float = 7.0,
    cell_height: float = 5.0,
) -> FigureSpec:
    """Build a cross-split OVERFITTING FigureSpec for ONE model: grouped headline-metric bars + delta table + verdict.

    Parameters
    ----------
    per_split : mapping ``split_name -> entry``. Each entry is EITHER raw arrays
        (``{"y_true": ..., "y_score": ...}`` for classification / ``{"y_true": ..., "y_pred": ...}`` for regression)
        OR precomputed metrics (``{"metrics": {"ROC_AUC": ..., ...}}``). Canonical split names train/val/test/oof
        order left-to-right; any other names append after. Missing splits simply do not appear.
    task : "classification"/"binary" -> ROC_AUC/PR_AUC/KS/ECE/Brier headline; "regression" -> R2/RMSE/MAE/bias.
    threshold : operating point passed through to the classification metric kernel (MCC confusion counts).
    subsample : per-split row cap before the metric pass (default 200k); metrics are stable well below it.

    Layout: row 0 = [grouped-bar metrics-per-split | delta table + traffic-light overfit verdict]. Degenerate splits
    (single class / no finite pairs) are listed in the delta panel and excluded from the bars + verdict. With fewer
    than two usable splits the figure degrades to an honest 1-panel note.

    The verdict (``OverfitVerdict``) is reachable standalone via ``overfit_verdict(...)`` for tests / triage.
    """
    t = task.strip().lower()
    figsize = figsize_for_grid(1, 2, cell_width=cell_width, cell_height=cell_height)
    if not per_split:
        ann = AnnotationPanelSpec(text="compose_split_comparison_figure: no splits supplied", title="Split comparison")
        return FigureSpec(suptitle="", panels=((ann,),), figsize=figsize)

    per_split = _canonical_split_names(per_split)
    per_metrics: Dict[str, Dict[str, float]] = {}
    degenerate: List[Tuple[str, str]] = []
    for name in _order_splits(list(per_split.keys())):
        m, note = _metrics_for_split(t, per_split[name], threshold, subsample, seed)
        if m is not None:
            per_metrics[name] = m
        elif note is not None:
            degenerate.append((name, note))

    if len(per_metrics) < 2:
        present = ", ".join(f"{n} ({why})" for n, why in degenerate)
        if present == "":
            present = "fewer than 2 usable splits"
        ann = AnnotationPanelSpec(
            text=f"{model_name}: cross-split overfit view needs >= 2 usable splits.\nUnusable: {present}",
            title="Split comparison", fontsize=11,
        )
        return FigureSpec(suptitle="", panels=((ann,),), figsize=figsize)

    splits = _order_splits(list(per_metrics.keys()))
    verdict = _overfit_verdict(t, per_metrics)
    bar = _grouped_bar_panel(t, splits, per_metrics, verdict.color)
    table = _delta_table_panel(t, splits, per_metrics, verdict)
    if degenerate:
        # Surface annotated splits in the table panel so they are not silently dropped.
        skipped = "; ".join(f"{n}: {why}" for n, why in degenerate)
        table = AnnotationPanelSpec(text=table.text + f"\n\nskipped: {skipped}", title=table.title, fontsize=table.fontsize, monospace=True)

    title = suptitle if suptitle is not None else f"Cross-split overfit -- {model_name} -- {verdict.label}"
    return FigureSpec(
        suptitle=title,
        panels=((bar, table),),
        figsize=figsize,
        caption=(
            "How to read: the same metrics computed on each split, so what matters is the SHAPE across splits, not "
            "any single bar. A train-to-test drop beyond sampling noise is overfitting; a val-to-test drop is "
            "selection pressure from tuning against val, which is why val is never the honest number to quote. "
            "Splits are usually different sizes, so a small gap on a small test split may be noise."
        ),
    )


__all__ = [
    "compose_split_comparison_figure",
    "overfit_verdict",
    "OverfitVerdict",
    "AUC_GAP_RED",
    "AUC_GAP_AMBER",
    "RMSE_RATIO_RED",
    "RMSE_RATIO_AMBER",
]
