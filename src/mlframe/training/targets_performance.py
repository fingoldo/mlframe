"""One quality frame per run, and an honest way to compare runs across heterogeneous targets.

A suite trains many targets of different KINDS in one go -- an LtR target beside a binary classifier
beside a quantile regression -- and each kind reports its own metrics on its own scale. Comparing two runs
that differ only in their input features or hyperparameters then has no obvious answer: NDCG@10 = 0.81
against RMSE = 3.2 is not a comparison, and averaging them is not one either.

Two things are built here:

* :func:`targets_performance_frame` turns one run's ``(models, metadata)`` into a per-target frame, sorted
  by target name, with a trailing aggregate row.
* :func:`compare_targets_performance` puts two or more of those side by side and names a winner.

**Why the aggregate needs two scalings.** Metrics cannot be compared across targets in absolute terms, so
each metric is normalised ACROSS THE RUNS BEING COMPARED -- the only frame of reference that exists here.
That is the first scaling, and it is why a single run has no aggregate score: there is nothing to normalise
against, and this module returns NaN rather than inventing one. The second scaling averages a target's
metrics into one per-target score before targets are averaged together; without it a target type reporting
twelve metrics would outvote one reporting two, and a run with five binary targets would outvote a run
with one LtR target.

**What is deliberately excluded.** A metric whose direction is unknown to
:mod:`mlframe.training.metrics_registry` cannot be normalised -- higher might be better or worse -- so it
appears in the frame and is kept out of the aggregate, counted in ``excluded_metrics`` rather than dropped
silently. Comparison uses the INTERSECTION of targets and, within each target, the intersection of
metrics: a run that happens to report an extra metric must not thereby move its own score.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from mlframe.training.core.shared import entry_metric as _entry_metric
from .metrics_registry import metric_name_higher_is_better

logger = logging.getLogger(__name__)

#: Split whose metrics the frame reports by default. ``test`` is untouched during fitting and is the
#: honest estimate; ``val`` drove early stopping and is optimistically biased, so it is never the default.
DEFAULT_SPLIT = "test"

#: Label of the trailing summary row. Not a target name, so it is filtered out before any per-target maths.
AGGREGATE_ROW = "<aggregate>"

#: How a metric is normalised across runs before averaging. ``rank`` is the default: it is immune to the
#: metric's scale and to a single wild run, which is what makes averaging NDCG next to RMSE defensible at
#: all. ``minmax`` keeps the size of the gap between runs and is the right choice when that gap is the
#: question, at the cost of one outlier compressing everything else.
NORMALISATIONS = ("rank", "minmax")


@dataclass(frozen=True)
class TargetsComparison:
    """Result of comparing runs: the long per-metric frame, the per-run scores, and the winner.

    ``winner`` is ``None`` when no run can be scored -- no shared targets, no shared metrics with a known
    direction, or a single run -- rather than an arbitrary pick. ``reason`` says which of those it was.
    """

    frame: pd.DataFrame
    scores: pd.DataFrame
    winner: Optional[str]
    reason: str
    common_targets: Tuple[Tuple[str, str], ...]
    excluded_metrics: Tuple[str, ...]


def _iter_target_entries(models: Mapping[str, Any]) -> List[Tuple[str, str, List[Any]]]:
    """``(target_type, target_name, entries)`` for every target the run trained, in target-name order."""
    out: List[Tuple[str, str, List[Any]]] = []
    for target_type, by_name in (models or {}).items():
        if not isinstance(by_name, Mapping):
            continue
        for target_name, entries in by_name.items():
            listed = list(entries) if isinstance(entries, (list, tuple)) else [entries]
            if listed:
                out.append((str(target_type), str(target_name), listed))
    return sorted(out, key=lambda row: (row[1], row[0]))


def _entry_metric_names(entry: Any, split: str) -> List[str]:
    """Metric names an entry reports for ``split``, flattening the class-indexed classification layout."""
    inner_entry = entry[0] if isinstance(entry, tuple) and entry else entry
    metrics = getattr(inner_entry, "metrics", None)
    if not isinstance(metrics, Mapping):
        return []
    inner = metrics.get(split)
    if not isinstance(inner, Mapping):
        return []
    names: List[str] = []
    for key, value in inner.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            names.append(str(key))
        elif isinstance(key, int) and isinstance(value, Mapping):
            names.extend(str(k) for k, v in value.items() if isinstance(v, (int, float)) and not isinstance(v, bool))
    return sorted(dict.fromkeys(names))


def _primary_metric(metadata: Mapping[str, Any], target_type: str, target_name: str) -> Optional[str]:
    """The target's primary metric, without the split prefix the dummy baselines record it with."""
    by_type = (metadata or {}).get("dummy_baselines", {})
    report = by_type.get(target_type, {}).get(target_name, {}) if isinstance(by_type, Mapping) else {}
    primary = report.get("primary_metric") if isinstance(report, Mapping) else None
    if not isinstance(primary, str):
        return None
    for prefix in ("val_", "test_", "train_"):
        if primary.startswith(prefix):
            return primary[len(prefix) :]
    return primary


def _best_entry(entries: Sequence[Any], split: str, metric: Optional[str]) -> Tuple[Any, float]:
    """The entry scoring best on ``metric``, and that score. ``(entries[0], nan)`` when it cannot be read."""
    if not metric:
        return entries[0], float("nan")
    higher = metric_name_higher_is_better(metric)
    if higher is None:
        return entries[0], float("nan")
    best, best_value = entries[0], float("nan")
    for entry in entries:
        value = _entry_metric(entry, split, metric)
        if not np.isfinite(value):
            continue
        if not np.isfinite(best_value) or (value > best_value if higher else value < best_value):
            best, best_value = entry, value
    return best, best_value


def _entry_name(entry: Any) -> str:
    """A human name for a model entry, matching what the suite's own verdict block prints."""
    inner = entry[0] if isinstance(entry, tuple) and entry else entry
    return str(getattr(inner, "model_name", None) or type(getattr(inner, "model", inner)).__name__)


LEAD_COLUMNS = ("target_name", "target_type", "best_model", "n_models", "primary_metric", "primary_value", "scale")
#: Present only when a target trained on its labelled rows (target_null_policy="drop_rows"): how many rows of the split
#: its metrics come from, and whether that is under min_labelled_test_rows. Context, never a metric to compare.
ROW_SCOPE_COLUMNS = ("labelled_rows", "low_n")


def _composite_target_names(metadata: Mapping[str, Any]) -> set:
    """Names of the composite targets the run discovered."""
    names: set = set()
    for by_target in ((metadata or {}).get("composite_target_specs", {}) or {}).values():
        for specs in (by_target or {}).values() if isinstance(by_target, Mapping) else ():
            names.update(str(s.get("name")) for s in (specs or []) if isinstance(s, Mapping) and s.get("name"))
    return names


def _y_scale_row(metadata: Mapping[str, Any], target_type: str, target_name: str, split: str, primary: Optional[str]) -> Optional[Dict[str, Any]]:
    """The row for a composite target from its y-scale metrics (the scale raw targets report on), or ``None`` without them."""
    rows = ((metadata or {}).get("composite_target_y_scale_metrics", {}) or {}).get(target_type, {})
    rows = rows.get(target_name) if isinstance(rows, Mapping) else None
    scored = []
    for r in rows or []:
        m = ((r or {}).get("metrics") or {}).get(split) if isinstance(r, Mapping) else None
        if isinstance(m, Mapping):
            scored.append((r.get("model_name"), {k: float(v) for k, v in m.items() if not str(k).startswith("n_") and isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)}))
    if not scored:
        return None
    key = primary if primary and any(primary in s for _n, s in scored) else "RMSE"
    higher = bool(metric_name_higher_is_better(key))
    best_name, best = min(scored, key=lambda t: (-t[1][key] if higher else t[1][key]) if key in t[1] else float("inf"))
    return {"best_model": str(best_name or ""), "primary_metric": key, "primary_value": best.get(key, float("nan")), "scale": "y", **best}


def _add_row_scope_columns(rows: List[Dict[str, Any]], metadata: Mapping, split: str) -> None:
    """Stamp each row of a target trained on its labelled rows with their count in ``split`` and its low_n flag."""
    records = metadata.get("target_rows") or {}
    if not records:
        return
    for row in rows:
        record = records.get(f"{row['target_type']}/{row['target_name']}")
        if record is None:
            continue
        row["labelled_rows"] = (record.get("n_labelled") or {}).get(f"{split}_idx")
        row["low_n"] = bool(record.get("low_n", False))


def targets_performance_frame(
    models: Mapping[str, Any],
    metadata: Optional[Mapping[str, Any]] = None,
    *,
    split: str = DEFAULT_SPLIT,
) -> pd.DataFrame:
    """One row per target, sorted by target name, with a trailing aggregate row.

    Each row carries the best model for that target (by its primary metric) and every metric that model
    reports on ``split``. Metric columns are the union across targets, so a cell is NaN where the metric
    does not apply to that target's kind -- an LtR target has no RMSE.

    The aggregate row summarises COVERAGE, not quality: how many targets and metrics the run reports, and
    how many of those metrics have a direction the registry knows. A quality aggregate needs other runs to
    normalise against; see :func:`compare_targets_performance`.
    """
    rows: List[Dict[str, Any]] = []
    composite_names = _composite_target_names(metadata or {})
    for target_type, target_name, entries in _iter_target_entries(models):
        primary = _primary_metric(metadata or {}, target_type, target_name)
        y_scale = _y_scale_row(metadata or {}, target_type, target_name, split, primary)
        if y_scale is not None:
            rows.append({"target_name": target_name, "target_type": target_type, "n_models": len(entries), **y_scale})
            continue
        best, primary_value = _best_entry(entries, split, primary)
        row: Dict[str, Any] = {
            "target_name": target_name,
            "target_type": target_type,
            "best_model": _entry_name(best),
            "n_models": len(entries),
            "primary_metric": primary or "",
            "primary_value": primary_value,
            # A composite target's per-target metrics are on its T scale (R2 of a residual, MAPE of a near-zero target):
            # labelled, never presented as target quality beside the raw rows.
            "scale": "T" if target_name in composite_names else "y",
        }
        for metric in _entry_metric_names(best, split):
            value = _entry_metric(best, split, metric)
            if np.isfinite(value):
                row[metric] = float(value)
        rows.append(row)
    _add_row_scope_columns(rows, metadata or {}, split)

    lead = list(LEAD_COLUMNS)
    if not rows:
        return pd.DataFrame(columns=[*lead, "split"])

    frame = pd.DataFrame(rows)
    scope_cols = [c for c in ROW_SCOPE_COLUMNS if c in frame.columns]
    metric_cols = sorted(c for c in frame.columns if c not in lead and c not in scope_cols)
    frame = frame[[*lead, *scope_cols, *metric_cols]]
    frame.insert(len(lead), "split", split)

    known = [c for c in metric_cols if metric_name_higher_is_better(c) is not None]
    aggregate = {
        "target_name": AGGREGATE_ROW,
        "target_type": f"{frame['target_type'].nunique()} kind(s)",
        "best_model": "",
        "n_models": int(frame["n_models"].sum()),
        "primary_metric": f"{len(known)}/{len(metric_cols)} metrics scoreable",
        "primary_value": float("nan"),
        "scale": "",
        "split": split,
    }
    return pd.concat([frame, pd.DataFrame([aggregate])], ignore_index=True)


def _normalise(values: np.ndarray, higher_is_better: bool, method: str) -> np.ndarray:
    """Map raw metric values across runs onto a 0..1 scale where 1 is best. NaN stays NaN."""
    finite = np.isfinite(values)
    out = np.full(values.shape, np.nan, dtype=float)
    if int(finite.sum()) < 2:
        # One usable run cannot be ranked against anything; scoring it 1.0 would invent a comparison.
        return out
    usable = values[finite]
    if method == "rank":
        order = usable.argsort(kind="stable")
        ranks = np.empty(usable.size, dtype=float)
        ranks[order] = np.arange(usable.size, dtype=float)
        # Ties must not break "equal runs score equally", so tied values share their mean rank.
        for value in np.unique(usable):
            tied = usable == value
            if int(tied.sum()) > 1:
                ranks[tied] = ranks[tied].mean()
        scaled = ranks / (usable.size - 1)
    else:
        lo, hi = float(usable.min()), float(usable.max())
        scaled = np.full(usable.shape, 0.5) if hi <= lo else (usable - lo) / (hi - lo)
    out[finite] = scaled if higher_is_better else 1.0 - scaled
    return out


def load_targets_performance(path: str) -> pd.DataFrame:
    """Read a quality frame the suite wrote to disk, ready to hand straight to the comparison.

    The runs worth comparing are usually not both in memory -- yesterday's against today's is the normal
    case -- so the suite writes the frame as CSV and this reads it back. CSV, not a pickle, so a frame
    survives the classes that produced it being refactored away.
    """
    # Target identifiers stay strings: the default parse turns "1" into an int and "NA"/"null" into NaN, so the comparison's string match found no target.
    return pd.read_csv(path, converters={"target_name": str, "target_type": str})


def _as_frame(run: Any, split: str) -> pd.DataFrame:
    """Accept either a live ``(models, metadata)`` pair, an already-built frame, or a path to a saved one."""
    if isinstance(run, pd.DataFrame):
        return run
    if isinstance(run, str):
        return load_targets_performance(run)
    models, metadata = run
    return targets_performance_frame(models, metadata, split=split)


def compare_targets_performance(
    runs: Mapping[str, Any],
    *,
    split: str = DEFAULT_SPLIT,
    normalisation: str = "rank",
) -> TargetsComparison:
    """Compare two or more runs over the targets they share and name a winner.

    ``runs`` maps a run label to any of: a live ``(models, metadata)`` pair, a frame from
    :func:`targets_performance_frame`, or the path of one the suite saved. Only targets present in EVERY
    run are scored, and within each target only the metrics every run reports for it -- a run must not be
    able to move its own score by reporting more.
    """
    if normalisation not in NORMALISATIONS:
        raise ValueError(f"normalisation must be one of {NORMALISATIONS}, got {normalisation!r}")

    labels = list(runs)
    frames = {label: _as_frame(run, split) for label, run in runs.items()}
    per_run_targets = {
        label: {(str(row.target_type), str(row.target_name)) for row in frame.itertuples() if str(row.target_name) != AGGREGATE_ROW}
        for label, frame in frames.items()
    }
    common = sorted(set.intersection(*per_run_targets.values())) if per_run_targets else []
    long_rows: List[Dict[str, Any]] = []
    excluded: set = set()

    for target_type, target_name in common:
        per_run_metrics: Dict[str, Dict[str, float]] = {}
        for label, frame in frames.items():
            match = frame[(frame["target_name"] == target_name) & (frame["target_type"] == target_type)]
            values = match.iloc[0].to_dict() if len(match) else {}
            per_run_metrics[label] = {
                str(k): float(v)
                for k, v in values.items()
                if k not in LEAD_COLUMNS and k not in ROW_SCOPE_COLUMNS and isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
            }
        shared = set.intersection(*(set(m) for m in per_run_metrics.values())) if per_run_metrics else set()
        for metric in sorted(shared):
            higher = metric_name_higher_is_better(metric)
            if higher is None:
                excluded.add(metric)
                continue
            raw = np.array([per_run_metrics[label].get(metric, np.nan) for label in labels], dtype=float)
            scaled = _normalise(raw, higher, normalisation)
            for label, raw_value, scaled_value in zip(labels, raw, scaled):
                long_rows.append(
                    {
                        "run": label,
                        "target_name": target_name,
                        "target_type": target_type,
                        "metric": metric,
                        "value": float(raw_value),
                        "higher_is_better": bool(higher),
                        "scaled": float(scaled_value),
                    }
                )

    columns = ["run", "target_name", "target_type", "metric", "value", "higher_is_better", "scaled"]
    frame = pd.DataFrame(long_rows, columns=columns)
    scoreable = frame.dropna(subset=["scaled"]) if not frame.empty else frame
    if scoreable.empty or len(labels) < 2:
        reason = (
            "a single run has nothing to normalise against"
            if len(labels) < 2
            else "the runs share no target" if not common else "no shared metric has a direction the registry knows"
        )
        return TargetsComparison(frame, pd.DataFrame(columns=["run", "score", "n_targets", "n_metrics"]), None, reason, tuple(common), tuple(sorted(excluded)))

    # Second scaling: metrics -> one score per target, then targets -> one score per run. Equal weight per
    # target, so neither a metric-rich target type nor a repeated target kind can outvote the rest.
    per_target = scoreable.groupby(["run", "target_name", "target_type"], as_index=False)["scaled"].mean()
    scores = per_target.groupby("run", as_index=False)["scaled"].mean().rename(columns={"scaled": "score"})
    counts = scoreable.groupby("run").agg(n_targets=("target_name", "nunique"), n_metrics=("metric", "nunique")).reset_index()
    scores = scores.merge(counts, on="run").sort_values("score", ascending=False, ignore_index=True)

    top = scores[scores["score"] == scores["score"].max()]
    if len(top) > 1:
        return TargetsComparison(frame, scores, None, f"tied at {float(top['score'].iloc[0]):.4f}", tuple(common), tuple(sorted(excluded)))
    return TargetsComparison(
        frame,
        scores,
        str(top["run"].iloc[0]),
        f"best mean scaled score over {int(scores['n_targets'].iloc[0])} shared target(s)",
        tuple(common),
        tuple(sorted(excluded)),
    )
