"""RFECV importance-metric shootout: impurity (auto) vs permutation vs shap, across all scenarios x seeds.

Answers 'which importance metric should be the RFECV default' per the accurate-then-fastest rule: the metric
that wins downstream honest-holdout AUC on the MAJORITY of (scenario, seed) cells, with speed as the tie-break.
Writes _results/importance_shootout.jsonl incrementally + a progress heartbeat.
"""

from __future__ import annotations
from typing import Any
import logging

logger = logging.getLogger(__name__)

import os, sys, time, json, traceback

os.environ.setdefault("TQDM_DISABLE", "1")
import warnings

warnings.filterwarnings("ignore", category=FutureWarning); warnings.filterwarnings("ignore", category=DeprecationWarning)
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenarios import SCENARIOS, make


def _lgbm_auc_rank(record: dict) -> float:
    """Rank key for the per-cell winner: a real lgbm AUC of 0.0 must rank as 0.0, not fall back to -1."""
    auc = record["auc"].get("lgbm")
    return auc if auc is not None else -1

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_results")
os.makedirs(OUT, exist_ok=True)
RES = os.path.join(OUT, "importance_shootout.jsonl")
PROG = os.path.join(OUT, "importance_shootout.progress.txt")

SEEDS = [0, 1]
IMPORTANCE = ["auto", "permutation", "shap"]


from mlframe.feature_selection._benchmarks.fs_hybrid.run_experiment import compute_auc_mean  # full package path: the same import works run as a script or with -m


def downstream(Xtr, Xte, ytr, yte, cols):
    out: dict[str, Any] = {}
    for name, mk in {
        "lgbm": lambda: lgb.LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05, n_jobs=-1, verbose=-1),
        "logit": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "knn": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25)),
    }.items():
        try:
            m = mk()
            m.fit(Xtr[cols], ytr)
            out[name] = round(float(roc_auc_score(yte, m.predict_proba(Xte[cols])[:, 1])), 4)
        except Exception as e:
            logger.warning("model %s fit/score failed: %s", name, e)
            out[name] = None
    return out


def score_selection(row, cols, t, Xtr, Xte, ytr, yte, all_columns):
    """Fill ``row`` with the recall / noise / AUC of one RFECV selection.

    An empty selection is a result, not a feature set: scoring a fallback column as the selection put it into the win counts (12-F20).
    It is recorded as ``empty_selection`` and the downstream fit is skipped.
    """
    cols = [c for c in cols if c in all_columns]
    if not cols:
        row.update(n_feat=0, empty_selection=True)
        return row
    base = set(t["base"])
    noise = set(t["noise"])
    row.update(n_feat=len(cols), base_recall=round(len(set(cols) & base) / max(1, len(base)), 3), noise_sel=len(set(cols) & noise), auc=downstream(Xtr, Xte, ytr, yte, cols))
    row["auc_mean"] = compute_auc_mean(row["auc"])
    return row


def log(msg):
    with open(PROG, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    print(msg, flush=True)


def main():
    with open(RES, "w", encoding="utf-8"):
        pass
    with open(PROG, "w", encoding="utf-8"):
        pass
    from mlframe.feature_selection.wrappers import RFECV, FIConfig, SearchConfig

    cells = [(sc, sd, ig) for sc in SCENARIOS for sd in SEEDS for ig in IMPORTANCE]
    log(f"START cells={len(cells)} scenarios={list(SCENARIOS)} seeds={SEEDS} importance={IMPORTANCE}")
    for i, (sc, sd, ig) in enumerate(cells, 1):
        X, y, t = make(sc, sd)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=sd, stratify=y)
        row = dict(scenario=sc, seed=sd, importance=ig)
        try:
            fi = FIConfig(importance_getter=ig, n_features_selection_rule="one_se_min")
            sgc = SearchConfig(max_refits=12, max_runtime_mins=3)
            r = RFECV(
                estimator=lgb.LGBMClassifier(n_estimators=120, num_leaves=31, learning_rate=0.06, n_jobs=-1, verbose=-1), cv=3, scoring=None, verbose=0, fi_config=fi, search_config=sgc, random_state=0
            )
            t0 = time.time()
            r.fit(Xtr, ytr)
            row["fit_s"] = round(time.time() - t0, 1)
            cols = [c for c in r.get_feature_names_out() if c in X.columns]
            score_selection(row, cols, t, Xtr, Xte, ytr, yte, X.columns)
            log(f"[{i}/{len(cells)}] {sc}/{sd}/{ig}: " + ("EMPTY selection" if row.get("empty_selection") else f"n={row['n_feat']} rec={row['base_recall']} noise={row['noise_sel']} fit={row['fit_s']}s auc={row['auc']}"))
        except Exception as e:
            logger.debug("cell %s/%s/%s failed: %s: %s", sc, sd, ig, type(e).__name__, e)
            row["error"] = f"{type(e).__name__}: {e}"
            row["tb"] = traceback.format_exc()[-800:]
            log(f"[{i}/{len(cells)}] {sc}/{sd}/{ig}: ERROR {row['error']}")
        with open(RES, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    log("DONE")
    summarize()


def _mean_of(values, ndigits: int) -> float:
    """Mean of the values that are present (None / NaN dropped, an exact 0.0 kept), NaN when none are; a cell whose fits all failed no longer breaks the summary (12-F47, 12-F48)."""
    present = [float(v) for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return round(float(np.mean(present)), ndigits) if present else float("nan")


def summarize():
    with open(RES, encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    ok = [r for r in rows if not r.get("error")]
    if not ok:
        log("no successful cells")
        return
    df = pd.DataFrame(ok)
    log("\n=== mean over (scenario,seed) by importance ===")
    g = df.groupby("importance").agg(
        lgbm=("auc", lambda s: _mean_of([a.get("lgbm") for a in s if isinstance(a, dict)], 4)),
        auc_mean=("auc_mean", lambda s: _mean_of(s, 4)),
        n_feat=("n_feat", lambda s: _mean_of(s, 1)),
        base_recall=("base_recall", lambda s: _mean_of(s, 3)),
        noise_sel=("noise_sel", lambda s: _mean_of(s, 1)),
        fit_s=("fit_s", lambda s: _mean_of(s, 1)),
    )
    log(g.to_string())
    # per-cell winner by lgbm AUC
    log("\n=== win counts (best lgbm AUC per scenario,seed) ===")
    wins = {ig: 0 for ig in IMPORTANCE}
    for (_sc, _sd), grp in df.groupby(["scenario", "seed"]):
        best = max(grp.to_dict("records"), key=_lgbm_auc_rank)
        wins[best["importance"]] += 1
    log(str(wins))


if __name__ == "__main__":
    main()
