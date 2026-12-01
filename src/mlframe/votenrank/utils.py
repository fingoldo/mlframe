"""Ranking-comparison helpers (Kendall tau, top-k agreement rate) and an experiment-impact-tracker table loader."""
from __future__ import annotations

from typing import Iterable
import scipy.stats as stats
import os
import pandas as pd
from pyutilz.system import tqdmu as tqdm
import logging

logger = logging.getLogger(__name__)


def ranking2top(ranking: pd.Series) -> list:
    """Return the model name(s) tied for the top rank in a ``{model: rank}``-like Series."""
    return list(ranking[ranking == ranking.max()].index.tolist())


def kendall_tau(df: pd.DataFrame) -> dict[str, float]:
    """Kendall tau rank correlation between the arithmetic-mean ("AM") ranking and every other ranking method in ``df``.

    scipy>=1.18's array-api promotion rejects raw string labels (``ValueError: could not convert string to
    float``), so labels are mapped to AM's own integer rank codes before scoring -- only relative order
    matters for Kendall tau, and every method column is a permutation of the same label set as AM.
    """
    res_d = {}
    for method, subset in df.items():
        res_d[method] = subset.apply(lambda x: x.partition(":")[2].strip()).tolist()

    am_codes = {label: idx for idx, label in enumerate(res_d["AM"])}
    am_ranks = [am_codes[label] for label in res_d["AM"]]
    return {
        method: round(stats.kendalltau(am_ranks, [am_codes[label] for label in method_top_k])[0], 3) for method, method_top_k in res_d.items() if method != "AM"
    }


def agreement_rate(df: pd.DataFrame, k: int, top_k: bool = True) -> dict[str, float]:
    """Fraction of each method's top/bottom-``k`` models that also appear in the "AM" ranking's top/bottom-``k`` (clamped to the smallest available subset)."""
    if k < 1:
        # k=0 with top_k=False slices iloc[-0:], which is the whole subset, while the denominator stays 1: rates above 1.0 (audit 29-F21).
        raise ValueError(f"agreement_rate: k must be at least 1, got {k}")
    # Clamp k to actual subset size so `iloc[-k:]` doesn't silently return the WHOLE subset
    # (and divide by k anyway, inflating the agreement rate vs AM). On a 3-row leaderboard with
    # k=10, unclamped code would count all 3 rows but still divide by 10 -- silently misreporting
    # agreement.
    res_d = {}
    _k_eff = k
    for method, subset in df.items():
        _k_eff = min(_k_eff, len(subset))
        _subset = subset.copy().iloc[:k] if top_k else subset.copy().iloc[-k:]
        res_d[method] = _subset.apply(lambda x: x.partition(":")[2].strip()).tolist()

    _denom = max(1, _k_eff)
    return {method: round(len(set(method_top_k).intersection(set(res_d["AM"]))) / _denom, 2) for method, method_top_k in res_d.items() if method != "AM"}


def tracker_filename(model: str, task: str, dirpath: str) -> str:
    """Build the experiment-impact-tracker output directory path for a given (model, task)."""
    return f"{dirpath}/{model}_{task}_0/"


def _parse_tracker_dirname(dirname: str, known_models: Iterable[str]) -> tuple[str, str] | None:
    """Split a ``tracker_filename``-produced directory name (``"{model}_{task}_{run_index}"``) back into
    ``(model, task)``, or ``None`` if it can't be parsed.

    A naive ``dirname.split("_")`` into exactly 3 parts breaks the moment model or task itself contains an
    underscore. The trailing run-index suffix is always numeric, so it's peeled off from the right first;
    the remaining ``"{model}_{task}"`` is then split at the underscore position whose prefix matches a
    KNOWN model name in ``known_models`` -- the only source of truth for where the model/task boundary
    actually is (task names may themselves contain underscores; model names are the closed, known set).
    """
    known_models = tuple(known_models)
    parts = dirname.rsplit("_", 1)
    if len(parts) != 2 or not parts[1].isdigit():
        return None
    segments = parts[0].split("_")
    for split_at in range(1, len(segments)):
        candidate_model = "_".join(segments[:split_at])
        if candidate_model in known_models:
            return candidate_model, "_".join(segments[split_at:])
    return None


def get_tracker_table(data: pd.DataFrame, dirpath: str) -> pd.DataFrame:
    """Load per-model/per-task compute-cost metrics (runtime, carbon, power, GPU-hours) from experiment-impact-tracker logs under ``dirpath`` into a DataFrame aligned to ``data``'s index."""

    from experiment_impact_tracker.data_interface import DataInterface
    from experiment_impact_tracker.data_utils import load_initial_info
    from experiment_impact_tracker.utils import gather_additional_info

    di_attrs = ["exp_len_hours", "kg_carbon", "total_power"]
    info_attrs = ["gpu_hours"]

    tracker_cols = []
    for task in data.columns:
        tracker_cols += [task.split(".")[0] + "_" + attr for attr in di_attrs + info_attrs]

    tracker_cols = list(dict.fromkeys(tracker_cols))
    tracker_res = pd.DataFrame(columns=tracker_cols, index=data.index)

    skipped_runs: list[str] = []
    for f in tqdm(os.listdir(dirpath)):
        # Only run 0 is read: the file names it, and a later run's directory used to be read as run 0 and overwrite it. Other runs are
        # listed in a WARNING instead (audit 29-F22).
        run_index = f.rsplit("_", 1)[-1]
        if run_index.isdigit() and run_index != "0":
            skipped_runs.append(f)
            continue
        parsed = _parse_tracker_dirname(f, data.index)
        if parsed is None:
            continue
        model, task = parsed

        fname = tracker_filename(model, task, dirpath)
        datain = DataInterface([fname + "impacttracker"])
        info = load_initial_info(fname)
        add_info = gather_additional_info(info, fname)

        for attr in di_attrs:
            tracker_res.loc[model, f"{task}_{attr}"] = getattr(datain, attr)
        for attr in info_attrs:
            tracker_res.loc[model, f"{task}_{attr}"] = add_info[attr]

    if skipped_runs:
        logger.warning("tracker results: skipped %d run(s) other than run 0 (%s); only run 0 is read", len(skipped_runs), ", ".join(sorted(skipped_runs))[:300])
    return tracker_res
