"""Leaderboard ranking stability under injected missing values.

Repeatedly punches random NaN holes into a leaderboard's score table, re-ranks it with several
aggregation methods, and measures the Spearman correlation between each noisy ranking and the
clean-table ranking - quantifies how robust a ranking method is to incomplete benchmark data.
"""
from __future__ import annotations

from typing import Any, Sequence

from scipy.stats import spearmanr
import numpy as np
import pandas as pd

from pyutilz.system import tqdmu as tqdm
from collections import defaultdict

import matplotlib.pyplot as plt
from mlframe._optional_imports import import_optional

from . import Leaderboard
from mlframe._output_paths import ensure_parent_dir


def spearman_exp(lb: Leaderboard, num_repeats: int, exp_range: Sequence[float], top_k: int = 7) -> dict[str, Any]:
    """Measure per-method Spearman correlation between clean and NaN-corrupted rankings across ``exp_range`` missingness fractions, averaged over ``num_repeats`` random corruption draws."""
    res_corrs = []
    # The clean reference ranking: the unmodified table, not the first (possibly noised) entry of exp_range (audit 29-F8).
    # It does not depend on the repeat, so it is computed once.
    clean_ranks = lb.rank_all(
        use_methods={
            "mean": {"mean_type": ["arithmetic"]},
            "minimax": {"score_type": ["winning_votes"]},
            "copeland": {"slice_type": ["difference"]},
            "optimality_gap": {"gamma": [95]},
        }
    )
    # Column-major flat positions of the cells that currently hold a score: new NaNs are drawn only from these, so the injected
    # fraction of the non-NaN cells is exactly the requested one even on an already partial table.
    valid_positions = np.flatnonzero(~lb.table.isna().to_numpy().ravel(order="F"))

    with tqdm(total=num_repeats * len(exp_range)) as pbar:
        for repeat_idxs in range(num_repeats):
            ranks = []
            tables = []
            # Local Generator seeded per repeat so the experiment is reproducible instead of
            # depending on the mutable process-global np.random state.
            rng = np.random.default_rng(repeat_idxs)

            for nan_number in exp_range:
                nan_number = round(nan_number * valid_positions.size)
                table_nan = lb.table.copy()

                nan_idxs_prod = rng.choice(
                    valid_positions,
                    size=nan_number,
                    replace=False,
                )
                # Vectorized single-shot NaN write instead of a per-cell Python-loop .iloc assignment;
                # idx % n_rows / idx // n_rows is a column-major (Fortran-order) flat index, matching
                # np.unravel_index(..., order="F"). .mask() (not a .values write) sidesteps any
                # view-vs-copy ambiguity from the underlying block manager.
                rows, cols = np.unravel_index(nan_idxs_prod, table_nan.shape, order="F")
                nan_mask = np.zeros(table_nan.shape, dtype=bool)
                nan_mask[rows, cols] = True
                table_nan = table_nan.mask(nan_mask)

                noised_lb = Leaderboard(table_nan, weights=lb.weights.to_dict())
                tables.append(table_nan)
                ranks.append(
                    noised_lb.rank_all(
                        use_methods={
                            "mean": {"mean_type": ["arithmetic"]},
                            "minimax": {"score_type": ["winning_votes"]},
                            "copeland": {"slice_type": ["difference"]},
                            "optimality_gap": {"gamma": [95]},
                        }
                    )
                )
                pbar.update(1)

            etalon = {}

            for col in clean_ranks.columns:
                scores = clean_ranks[col].apply(lambda x: float(x.split(":")[0]))
                methods = clean_ranks[col].apply(lambda x: x.partition(":")[2].strip())

                norm_rank = pd.Series(index=methods.values, data=scores.values)

                etalon[col] = norm_rank.reindex(lb.table.index)

            corrs = defaultdict(lambda: [])

            for cur_rankings in ranks:
                for col in cur_rankings.columns:
                    scores = cur_rankings[col].apply(lambda x: float(x.split(":")[0]))
                    methods = cur_rankings[col].apply(lambda x: x.partition(":")[2].strip())

                    topk_methods = methods.values[:top_k]
                    norm_rank = pd.Series(index=methods.values, data=scores.values).reindex(tables[0].index)

                    corrs[col].append(spearmanr(etalon[col].loc[topk_methods], norm_rank.loc[topk_methods])[0])

            res_corrs.append(corrs)

    final_corrs: dict = defaultdict(int)
    for corr in res_corrs:
        for col, vals in corr.items():
            if len(vals) > 1:
                final_corrs[col] = np.array(vals) + final_corrs[col]

    for col in final_corrs:
        final_corrs[col] /= num_repeats

    return final_corrs


def count_and_plot(lb: Leaderboard, num_repeats: int, exp_range: Sequence[float], top_k: int = 7) -> None:
    """Run :func:`spearman_exp` and plot each ranking method's correlation-vs-missingness curve onto the current axes."""
    sns = import_optional("seaborn", "viz", "stability plots")
    sns.set(style="whitegrid")
    exp_res = spearman_exp(lb, num_repeats, exp_range, top_k)
    for col, nums in exp_res.items():
        sns.lineplot(x=exp_range, y=nums, label=col)


def get_res_df(exp_range: Sequence[float], exp_res: dict[str, Any]) -> pd.DataFrame:
    """Reshape a ``{method: correlations}`` mapping and its shared ``exp_range`` x-axis into a long-form DataFrame (``criterion``/``correlation``/``method``) for seaborn plotting."""
    dfs = []
    for name, nums in exp_res.items():
        df = pd.DataFrame()
        df["criterion"] = exp_range
        df["correlation"] = nums
        df["method"] = name
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def create_exp_pic(exp_range: list[float], exp_res: dict[str, Any], filename: str | None = None) -> None:
    """Render the stability curves as a formatted figure (custom legend labels for the mean/optimality-gap methods) and optionally save it to ``filename`` as PDF."""
    sns = import_optional("seaborn", "viz", "stability plots")
    sns.set(style="whitegrid")
    df = get_res_df(exp_range, exp_res)
    _fig, _ax = plt.subplots(figsize=(7, 6))

    try:
        sns.lineplot(
            x="criterion",
            y="correlation",
            hue="method",
            style="method",
            data=df,
            linewidth=5,
            errorbar=("ci", 100),
        )

        plt.yticks(fontsize=20)
        plt.xticks(np.linspace(min(exp_range), max(exp_range), 5), fontsize=20)
        plt.ylabel("$\\rho$", fontsize=30)
        plt.xlabel("Missing values (%)", fontsize=25)
        plt.grid()
        plt.tight_layout()

        L = plt.legend(fontsize=20, loc=3)
        for line in L.get_lines():
            line.set_linewidth(5.0)
        # Match the legend entries by method name, not by position: positions shift when fewer methods are plotted (29-F36).
        for text in L.get_texts():
            label = text.get_text()
            if "optimality_gap" in label:
                text.set_text("$\\sigma^{og}$")
            elif "mean" in label:
                text.set_text("$\\sigma^{am}$")

        if filename is not None:
            plt.savefig(ensure_parent_dir(filename), format="pdf")
    finally:
        from mlframe.metrics.shared import close_unless_interactive

        close_unless_interactive(_fig, was_shown=filename is None)
