"""Shared downstream-AUC evaluators for the fs_hybrid bench family (round2_*/round3_* scripts): small
utilities independently duplicated across those scripts, consolidated here so a fix can't silently
drift out of sync across copies. Each benchmark script stays independently runnable from this same
``fs_hybrid/`` directory -- only the literal duplicated bodies move here.
"""
from __future__ import annotations
from mlframe.feature_selection._benchmarks.fs_hybrid._bench_out import bench_out

import inspect
import time

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_NAN_AUCS = {"lgbm": float("nan"), "logit": float("nan"), "knn": float("nan")}


def _raw_aucs(Xtr, Xte, ytr, yte) -> dict:
    """Unrounded test AUC of LGBM (300 trees) / StandardScaler+LogisticRegression / StandardScaler+kNN(25) fitted on ``Xtr`` and scored on ``Xte``.

    The single place the three downstream models are defined: the evaluators below differ only in how they select columns, how they handle empty input
    and how they summarise, never in the models or the rounding (12-F8).
    """
    makers = {
        "lgbm": lambda: lgb.LGBMClassifier(n_estimators=300, verbose=-1),
        "logit": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "knn": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25)),
    }
    return {name: float(roc_auc_score(yte, np.asarray(mk().fit(Xtr, ytr).predict_proba(Xte))[:, 1])) for name, mk in makers.items()}


def lgb_logit_knn_mean_auc(Xtr, Xte, ytr, yte, cols) -> float:
    """Mean held-out AUC across the three downstream models on the ``cols`` subset (rounded to 4 places); NaN if ``cols`` is empty."""
    if not cols:
        return float("nan")
    return round(float(np.mean(list(_raw_aucs(Xtr[cols], Xte[cols], ytr, yte).values()))), 4)


def boruta_single(X, y):
    """Fit a single BorutaShap run (RF, 80 trees, 60 trials, percentile=95, seed=0) and return the
    selected columns present in ``X`` -- the round2 boruta/hetero-skillweight bench pair's shared baseline call."""
    from sklearn.ensemble import RandomForestClassifier

    from mlframe.feature_selection.boruta_shap import BorutaShap

    b = BorutaShap(
        model=RandomForestClassifier(n_estimators=80, n_jobs=-1, random_state=0),
        importance_measure="gini",
        classification=True,
        n_trials=60,
        percentile=95,
        verbose=False,
        random_state=0,
    )
    b.fit(X, y)
    return [c for c in b.selected_features_ if c in X.columns]


def entropy(labels) -> float:
    """Discrete Shannon entropy (nats) of an integer-coded label array -- shared by the round4
    tentative_to_cmi / su_seeded_interactions bench pair."""
    _, cnt = np.unique(labels, return_counts=True)
    p = cnt / cnt.sum()
    return float(-(p * np.log(p)).sum())


def load_scene(n_rows):
    """Load the OpenML 'scene' dataset (binarised to the majority-class target), optionally subsampled
    to ``n_rows`` rows -- shared by the round4_scene_cprofile / round4_fs_campaign_profile bench pair."""
    import pandas as pd
    from sklearn.datasets import fetch_openml

    d = fetch_openml(name="scene", version=1, as_frame=True, parser="auto")
    X = d.data.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X.columns = [f"f{i}" for i in range(X.shape[1])]
    y = pd.Series(pd.factorize(d.target)[0])
    y = (y == y.value_counts().idxmax()).astype(int).reset_index(drop=True)
    X = X.reset_index(drop=True)
    if n_rows < len(X):
        idx = np.random.default_rng(0).choice(len(X), size=n_rows, replace=False)
        X, y = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
    return X, y


def build_products(X, pairs) -> dict:
    """Return ``{name: product array}`` for the given ``(a, b)`` pairs present in ``X`` -- shared by
    the round4 fe_accept/fe_accept_frugal bench pair."""
    prods = {}
    for i, (a, b) in enumerate(pairs):
        if a in X.columns and b in X.columns:
            prods[f"prod_{i}"] = (X[a].values * X[b].values).astype(np.float64)
    return prods


def checkpoint_at(progress_path: str, msg: str) -> None:
    """Append a ``HH:MM:SS``-timestamped ``msg`` to ``progress_path`` and echo it to stdout: the
    checkpoint helper shared by the round4 fe_accept/fe_accept_frugal bench pair (the path is the caller's, normally ``bench_out(...)``)."""
    with open(progress_path, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
    print(f"  [ckpt] {msg}", flush=True)


def checkpoint(msg: str) -> None:
    """Append ``msg`` to the shared fe_richops progress log and echo it to stdout -- the checkpoint
    helper duplicated across the fe_richops control/main bench pair."""
    with open(bench_out("fe_ops_progress.txt"), "a", encoding="utf-8") as f:
        f.write(msg + "\n")
    print(msg, flush=True)


def downstream_on_cols(Xtr, Xte, ytr, yte, cols):
    """Each downstream model's test AUC (rounded to 4 places) on the ``cols`` subset of ``Xtr``/``Xte``; a NaN triple if ``cols`` is empty."""
    if not cols:
        return dict(_NAN_AUCS)
    return downstream_on_matrix(Xtr[cols], Xte[cols], ytr, yte)


def downstream_on_matrix(Ztr, Zte, ytr, yte):
    """Each downstream model's test AUC (rounded to 4 places) on already-selected matrices ``Ztr``/``Zte``."""
    return {k: round(v, 4) for k, v in _raw_aucs(Ztr, Zte, ytr, yte).items()}


def make_ckpt_writer(path):
    """Build a ``ck(m)`` checkpoint-line appender: each call opens ``path`` in append mode and writes one line."""

    def ck(m):
        with open(path, "a", encoding="utf-8") as f:
            f.write(m + "\n")

    return ck


def no_sweep_get_or_tune(self, kernel_name, *, dims, tuner, axes, fallback, **kw):
    """Monkeypatch target for ``KernelTuningCache.get_or_tune``, forcing the always-fallback (no-sweep) path: never
    tunes/sweeps, just calls ``fallback`` ONCE, choosing the call shape from its signature: no required parameters -> zero-arg; required parameters all
    named like dims -> by keyword; otherwise the dims positionally. A TypeError raised inside the fallback body propagates instead of being retried (12-F6)."""
    if not callable(fallback):
        return fallback
    try:
        params = list(inspect.signature(fallback).parameters.values())
    except (TypeError, ValueError):  # a builtin without an introspectable signature
        return fallback()
    required = [p for p in params if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if not required:
        return fallback()
    if all(p.name in dims and p.kind is not p.POSITIONAL_ONLY for p in required):
        return fallback(**{p.name: dims[p.name] for p in required})
    return fallback(*dims.values())


def mrmr_sel_transform(self, X):
    """Shared ``_Sel.transform`` body for the fs_hybrid MRMR-wrapper adapters: rename the fitted MRMR's
    output columns to the ``fit``-time-computed ``self.ren_`` mapping (raw cols kept, engineered cols
    made LightGBM-safe). Bound as a class attribute (``transform = mrmr_sel_transform``) on each local
    ``_Sel`` class, which relies on ``self.m_`` (the fitted MRMR instance) and ``self.ren_`` (the rename
    map) always being set in ``fit`` under those exact attribute names.
    """
    df = self.m_.transform(X).copy()
    df.columns = [self.ren_[c] for c in df.columns]
    return df


def run_counts_by_key(rows, key="config"):
    """Per ``key``: completed and failed run counts (12-F39). Means printed next to this cover completed runs only."""
    import pandas as pd

    frame = pd.DataFrame(rows)
    failed = frame["error"].notna() if "error" in frame else pd.Series(False, index=frame.index)
    frame = frame.assign(failed=failed.to_numpy())
    return frame.groupby(key).agg(completed=("failed", lambda f: int((~f).sum())), failed=("failed", "sum")).astype(int)


def products_added(x_in, x_out) -> int:
    """Number of columns ``engineer_products`` appended; 0 means it returned the input unchanged (12-F67).

    A "+cooccur_fe" row whose count is 0 is the same column set as its base row, so a bench must skip or flag it
    rather than report it as a distinct variant.
    """
    return int(x_out.shape[1] - x_in.shape[1])


def qbin(col, nbins: int = 10) -> np.ndarray:
    """Quantile-bin ``col`` into at most ``nbins`` integer codes; the one shared binner of the round-4 MI/CMI benches (12-F103).

    NaN rows get their own extra code (one above the finite bins) instead of poisoning ``np.quantile``; a column with fewer than three distinct finite edges is a single bin.
    """
    col = np.asarray(col, dtype=float)
    finite = np.isfinite(col)
    out = np.zeros(len(col), dtype=np.int64)
    if not finite.any():
        return out
    edges = np.unique(np.quantile(col[finite], np.linspace(0, 1, nbins + 1)))
    if len(edges) > 2:
        out[finite] = np.clip(np.digitize(col[finite], edges[1:-1]), 0, len(edges) - 2)
    if not finite.all():
        out[~finite] = out[finite].max() + 1
    return out
