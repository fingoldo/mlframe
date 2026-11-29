"""Variance-aware WIN rule for the round-4 benches (audit 12-F61).

A fixed ``mean delta >= +0.005`` over two seeds cannot tell a real lift from seed noise. :func:`paired_win` takes the
per-seed deltas of a variant against its reference and calls a WIN only when the mean delta clears BOTH the fixed
threshold and the spread of the per-seed deltas.
"""
from __future__ import annotations

import pandas as pd


def paired_win(rows: pd.DataFrame, variant: str, ref: str = "keep_all", thr: float = 0.005, metric: str = "auc_mean") -> tuple[float, float, bool]:
    """Return ``(mean_delta, sd_delta, is_win)`` of ``variant`` vs ``ref`` over the seeds present in ``rows``.

    ``rows`` holds one row per (seed, variant) with columns ``seed``, ``variant`` and ``metric``. ``is_win`` needs
    at least two paired seeds, ``mean_delta >= thr`` and ``mean_delta > sd_delta`` (sample SD, ddof=1).
    """
    a = rows[rows.variant == variant].groupby("seed")[metric].mean()
    b = rows[rows.variant == ref].groupby("seed")[metric].mean()
    d = (a - b).dropna()
    if d.empty:
        return float("nan"), float("nan"), False
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if len(d) > 1 else float("nan")
    return mean, sd, bool(len(d) > 1 and mean >= thr and mean > sd)
