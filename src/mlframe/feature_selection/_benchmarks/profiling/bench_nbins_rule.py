"""Which number of bins MRMR should code a numeric column with, measured on synthetic tasks (the default ``rice_capped`` rule gives 43 bins at 10000 rows, 48 from about 110000).

Every candidate is one ``(binning_scheme="quantile", nbins_rule, quantization_nbins)`` setting; every task is a synthetic fit with a known answer, scored on what the selected features recover or predict:

* ``f2:<profile>``   y = a**2/b + f/5 + log(c)*sin(d) under five operand distributions (the F2 guards of ``tests/feature_selection/mrmr/core/test_f2_single_compound_across_distributions.py``): ``ok`` is 1 when exactly one
                     compound uses both halves and nothing redundant sits beside it;
* ``cls``            a binary target of two squared columns and a product among 20 noise columns: held-out AUC of a LightGBM on the selected features;
* ``reg``            y = sin(3.7*x1)*x2 + x3**2 + noise among noise columns: held-out R^2 of a LightGBM on the selected features.

Usage: ``python -m mlframe.feature_selection._benchmarks.profiling.bench_nbins_rule [rules] [seeds] [n]`` with ``rules`` a comma list of ``rice`` | ``sturges`` | ``mdlp`` | ``mdlp_validated`` | ``fixed<k>`` (default every candidate), ``seeds`` a comma list
(default ``0``) and ``n`` the rows (default 10000). One JSON line per (rule, task, seed) goes to stdout; run it alone on the machine (no other heavy job) after one warm-up fit.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)

_ROOT = Path(__file__).resolve().parents[5]
_ID = re.compile(r"[a-zA-Z_]\w*")


def _load_tests_module(rel: str, name: str):
    """A module of the repository's test tree loaded by path (the benchmark reuses the F2 data generator and the families pinned off by the tests)."""
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rule_kwargs(rule: str) -> dict:
    """The MRMR binning keywords of a candidate rule label."""
    if rule == "rice":
        return {}
    if rule == "sturges":
        return dict(binning_scheme="quantile", nbins_rule="sturges")
    if rule in ("mdlp", "mdlp_validated"):
        return dict(binning_scheme=rule)
    m = re.fullmatch(r"fixed(\d+)", rule)
    if m:
        return dict(binning_scheme="quantile", nbins_rule="fixed", quantization_nbins=int(m.group(1)))
    raise ValueError(f"unknown rule {rule!r}")


def _cls_task(seed: int, n: int):
    """Binary target of two squared columns and a product among noise columns; ``(X_train, y_train, X_test, y_test)``."""
    rng = np.random.default_rng(1000 + seed)
    m = 2 * n
    X = pd.DataFrame({f"x{i}": rng.standard_normal(m) for i in range(24)})
    s = X["x0"] ** 2 + 0.7 * X["x1"] ** 2 + 0.8 * X["x2"] * X["x3"] + 0.3 * rng.standard_normal(m)
    y = (s > np.median(s)).astype(int)
    return X.iloc[:n], y[:n], X.iloc[n:], y[n:]


def _reg_task(seed: int, n: int):
    """Nonlinear regression target among noise columns; ``(X_train, y_train, X_test, y_test)``."""
    rng = np.random.default_rng(2000 + seed)
    m = 2 * n
    X = pd.DataFrame({f"x{i}": rng.standard_normal(m) for i in range(20)})
    y = np.sin(3.7 * X["x0"]) * X["x1"] + X["x2"] ** 2 + 0.3 * rng.standard_normal(m)
    return X.iloc[:n], y.to_numpy()[:n], X.iloc[n:], y.to_numpy()[n:]


def _heldout(task: str, sel, Xtr, ytr, Xte, yte) -> float:
    """Held-out AUC (``cls``) or R^2 (``reg``) of a LightGBM trained on the selected features."""
    import lightgbm as lgb
    from sklearn.metrics import r2_score, roc_auc_score

    A = np.nan_to_num(np.asarray(sel.transform(Xtr), dtype=np.float32))
    B = np.nan_to_num(np.asarray(sel.transform(Xte), dtype=np.float32))
    if A.shape[1] == 0:
        return float("nan")
    if task == "cls":
        mdl = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=0).fit(A, ytr)
        return float(roc_auc_score(yte, np.asarray(mdl.predict_proba(B))[:, 1]))
    mdl = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=0).fit(A, ytr)
    return float(r2_score(yte, mdl.predict(B)))


def main(argv: list[str]) -> None:
    """Run every (rule, task, seed) and print one JSON line each."""
    rules = argv[0].split(",") if len(argv) > 0 and argv[0] else ["fixed8", "fixed10", "fixed12", "fixed16", "fixed20", "fixed24", "fixed32", "sturges", "rice"]
    seeds = [int(s) for s in argv[1].split(",")] if len(argv) > 1 else [0]
    n = int(argv[2]) if len(argv) > 2 else 10_000
    f2 = _load_tests_module("tests/feature_selection/mrmr/core/test_f2_single_compound_across_distributions.py", "_bench_f2")
    from mlframe.feature_selection.filters.mrmr import MRMR
    from tests.feature_selection.conftest import LEGACY_FE_OFF

    for rule in rules:
        for seed in seeds:
            for prof in f2._PROFILES:
                df, y = f2._make(prof, n=n, seed=42 + seed)
                t = time.perf_counter()
                fs = f2.legacy_mrmr(**f2._OLD_SET, full_npermutations=10, baseline_npermutations=20, fe_max_steps=2, fe_min_pair_mi_prevalence=1.05, verbose=0, n_jobs=1, **_rule_kwargs(rule)).fit(df, y)
                names = [str(s) for s in fs.get_feature_names_out()]
                full, fa, fc = f2._classify(names)
                ok = int(len(full) == 1 and not fa and not fc and "c" in f2._cols(full[0]))
                print(json.dumps({"rule": rule, "task": f"f2:{prof}", "seed": seed, "n": n, "ok": ok, "n_sel": len(names), "wall": round(time.perf_counter() - t, 1), "names": names}), flush=True)
            for task, make in (("cls", _cls_task), ("reg", _reg_task)):
                Xtr, ytr, Xte, yte = make(seed, n)
                t = time.perf_counter()
                sel = MRMR(verbose=0, random_seed=seed, n_jobs=1, **{**LEGACY_FE_OFF, **_rule_kwargs(rule)}).fit(Xtr, ytr)
                wall = time.perf_counter() - t
                print(json.dumps({"rule": rule, "task": task, "seed": seed, "n": n, "score": round(_heldout(task, sel, Xtr, ytr, Xte, yte), 4), "n_sel": len(sel.get_feature_names_out()), "wall": round(wall, 1)}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
