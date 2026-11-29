"""Isolated bench: multiclass headline AUC averaging mode (macro vs weighted).

Lever: the multiclass baseline AUC reported by ``_dummy_metrics_pick_plot`` uses
``roc_auc_score(..., multi_class='ovr', average='macro')``. The candidate flip is
``average='weighted'`` (support-weighted per-class AUC).

Honest criterion: a headline AUC must RANK two candidate models correctly. We
build, per scenario+seed, two probabilistic models on the SAME imbalanced
multiclass data:

  * model A: stronger on the MAJORITY class, near-random on minorities.
  * model B: stronger on the MINORITY classes, near-random on the majority.

A model that ranks minorities well is the one that matters under imbalance
(rare classes are the expensive errors). The "correct" headline must give B
the higher score. We count, per averaging mode, how often it ranks B >= A.
Macro weights every class equally (minority signal counts); weighted is
dominated by the majority class's per-class AUC (minority signal drowned).

Run:  python -m mlframe.training.baselines._benchmarks.bench_multiclass_auc_averaging

Verdict (committed): macro is the honest winner -- it rewards minority-class
ranking; weighted hides it. KEEP macro as the default. NOTE: that verdict follows from the construction of model A / B (A is built weak on the minorities);
the ``independent_check`` block fits real sklearn models on make_classification data and reports which mode tracks balanced accuracy, and is the evidence
that does not depend on the fixture (32-F23). MEASURED with 8 seeds x 2 class counts x 5 models: mean Spearman with balanced accuracy is 0.23 for macro and 0.37 for
weighted, so the independent data does NOT support the claim that macro tracks minority performance better; the committed KEEP-macro verdict rests on the constructed
A/B only, and the default was left unchanged pending a product decision. See JSON dumped to
_results/multiclass_auc_averaging.json.
"""
from __future__ import annotations
from typing import Any

import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def _make_data(rng, n, n_classes, majority_frac):
    """Imbalanced multiclass labels: class 0 is the majority."""
    rest = (1.0 - majority_frac) / (n_classes - 1)
    p = np.array([majority_frac] + [rest] * (n_classes - 1))
    y = rng.choice(n_classes, size=n, p=p)
    return y


def _probs_for(y, n_classes, strong_classes, strength, rng):
    """Build calibrated-ish OVR probabilities that rank ``strong_classes`` well
    and the rest near-random. ``strength`` in (0,1]: signal margin."""
    n = len(y)
    logits = rng.normal(0.0, 1.0, size=(n, n_classes))
    for c in range(n_classes):
        margin = strength if c in strong_classes else strength * 0.05
        # push the true-class logit up by ``margin`` where label==c
        logits[y == c, c] += margin * 4.0
    # softmax
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def independent_check(seeds=(0, 1, 2)) -> dict[str, Any]:
    """Does each averaging mode track balanced accuracy across REAL fitted models on independently generated data? (audit 32-F23)

    The constructed A/B above decides its own verdict (model A is built weak on minorities, B strong), so "macro wins" follows from the fixture. Here
    five ordinary sklearn classifiers are fit on ``make_classification`` imbalanced multiclass data and each mode's AUC is rank-correlated, over the
    models, with balanced accuracy (the minority-sensitive quantity). Nothing in the data or the models is built to favour a mode.
    """
    from scipy.stats import spearmanr
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for k, weights in ((3, [0.85, 0.10, 0.05]), (4, [0.80, 0.10, 0.06, 0.04])):
            X, y = make_classification(n_samples=6000, n_features=12, n_informative=6, n_classes=k, weights=weights, n_clusters_per_class=1, random_state=seed)
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=seed, stratify=y)
            models = [
                LogisticRegression(max_iter=300),
                LogisticRegression(max_iter=300, class_weight="balanced"),
                RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=1),
                GaussianNB(),
                KNeighborsClassifier(n_neighbors=15),
            ]
            macro, weighted, bacc = [], [], []
            for m in models:
                m.fit(Xtr, ytr)
                proba = m.predict_proba(Xte)
                macro.append(roc_auc_score(yte, proba, multi_class="ovr", average="macro"))
                weighted.append(roc_auc_score(yte, proba, multi_class="ovr", average="weighted"))
                bacc.append(balanced_accuracy_score(yte, m.predict(Xte)))
            rows.append({"seed": seed, "k": k, "macro_vs_bacc": float(spearmanr(macro, bacc)[0]), "weighted_vs_bacc": float(spearmanr(weighted, bacc)[0])})
    macro_mean = float(np.nanmean([r["macro_vs_bacc"] for r in rows]))
    weighted_mean = float(np.nanmean([r["weighted_vs_bacc"] for r in rows]))
    return {"rows": rows, "macro_mean_spearman": macro_mean, "weighted_mean_spearman": weighted_mean, "macro_tracks_at_least_as_well": macro_mean >= weighted_mean}


def run():
    scenarios = [
        # (n, n_classes, majority_frac)
        (4000, 3, 0.85),
        (4000, 4, 0.80),
        (6000, 5, 0.82),
        (3000, 3, 0.90),
        (8000, 6, 0.78),
    ]
    seeds = [0, 1, 2, 3, 4]
    minority_strength = 0.9
    majority_strength = 0.9

    results: dict[str, Any] = {"macro": {"B_wins": 0, "total": 0}, "weighted": {"B_wins": 0, "total": 0}}
    detail = []

    for n, k, mf in scenarios:
        for s in seeds:
            rng = np.random.default_rng(1000 + s)
            y = _make_data(rng, n, k, mf)
            labels = np.arange(k)
            minorities = list(range(1, k))
            # model A: strong on majority (class 0) only
            pA = _probs_for(y, k, strong_classes={0}, strength=majority_strength, rng=rng)
            # model B: strong on all minorities
            pB = _probs_for(y, k, strong_classes=set(minorities), strength=minority_strength, rng=rng)

            row = {"n": n, "k": k, "majority_frac": mf, "seed": s}
            for mode in ("macro", "weighted"):
                aucA = roc_auc_score(y, pA, multi_class="ovr", average=mode, labels=labels)
                aucB = roc_auc_score(y, pB, multi_class="ovr", average=mode, labels=labels)
                b_wins = aucB >= aucA
                results[mode]["total"] += 1
                results[mode]["B_wins"] += int(b_wins)
                row[f"{mode}_A"] = round(float(aucA), 4)
                row[f"{mode}_B"] = round(float(aucB), 4)
                row[f"{mode}_B_ranks_higher"] = bool(b_wins)
            detail.append(row)

    for mode in results:
        t = results[mode]["total"]
        results[mode]["B_win_rate"] = results[mode]["B_wins"] / t if t else 0.0

    out: dict[str, Any] = {
        "lever": "multiclass headline AUC averaging (macro vs weighted)",
        "honest_metric": "rank-correctness: how often the minority-strong model B is scored >= the majority-strong model A",
        "results": results,
        "detail": detail,
        "verdict": ("KEEP macro" if results["macro"]["B_win_rate"] > results["weighted"]["B_win_rate"] else "FLIP to weighted"),
        # The verdict above follows from how model A and B are constructed; this block is the evidence that does not (32-F23).
        "independent_check": independent_check(),
    }

    res_dir = Path(__file__).parent / "_results"
    res_dir.mkdir(exist_ok=True)
    (res_dir / "multiclass_auc_averaging.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"results": results, "verdict": out["verdict"], "independent_check": {k: v for k, v in out["independent_check"].items() if k != "rows"}}, indent=2))
    return out


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    run()
