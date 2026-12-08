"""Shared helpers for the ``bench_iter*``/``bench_*`` shap-proxy-regime benchmark family: small
utilities independently duplicated across those scripts, consolidated here so a fix can't
silently drift out of sync across copies. Each benchmark script stays independently runnable
from this same ``_benchmarks/`` directory -- only the literal duplicated bodies move here.
"""
from __future__ import annotations

from typing import Any, Callable, TextIO

import numpy as np

from mlframe.feature_selection.filters._cluster_aggregate import uf_find  # noqa: F401 -- re-exported for the bench-family call sites


def informative_recall(chosen, roles) -> float:
    """Fraction of planted informative columns present in ``chosen`` -- shared iter95/iter96 sweep metric."""
    inf_cols = {name for name, role in roles.items() if role == "informative"}
    if not inf_cols:
        return float("nan")
    sel = set(chosen)
    return len(sel & inf_cols) / len(inf_cols)


def build_brute_force_cap_selector(seed: int, brute_force_max_features: int):
    """ShapProxiedFS config shared by the iter56/iter58 brute-force-cap bench pair: prefilter+cluster+trust_guard
    on, ``brute_force_max_features`` swept by the caller."""
    from mlframe.feature_selection.shap_proxied_fs import ShapProxiedFS

    return ShapProxiedFS(
        classification=True,
        metric="brier",
        optimizer="auto",
        prefilter_top=500,
        cluster_features=True,
        cluster_corr_threshold=0.7,
        top_n=20,
        n_splits=4,
        n_revalidation_models=3,
        trust_guard=True,
        n_anchors=24,
        run_importance_ablation=True,
        within_cluster_refine=True,
        brute_force_max_features=brute_force_max_features,
        random_state=seed,
        verbose=False,
    )


def write_worker_source(worker_path: str, source: str) -> None:
    """Write ``source`` to ``worker_path``: the subprocess-worker-script materialization step shared
    by the iter100/iter101 stratified-anchors benches (each closes over its own module-level source
    string and calls this with it)."""
    with open(worker_path, "w", encoding="utf-8") as f:
        f.write(source)


def build_classification_scene(n: int = 2407, p: int = 120, informative: int = 20, seed: int = 42):
    """Deterministic ``make_classification`` scene (a few informative columns + noise): shared fixture
    for the profile_boruta_shap / profile_boruta_shap_small bench pair."""
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=n,
        n_features=p,
        n_informative=informative,
        n_redundant=0,
        n_classes=2,
        n_clusters_per_class=1,
        random_state=seed,
        shuffle=False,
    )
    import pandas as pd

    return pd.DataFrame(X, columns=[f"f{i}" for i in range(p)]), y


def extract_boruta_shap_golden(bs) -> dict:
    """Bit-identity golden: accept/reject/tentative sets + per-feature hit vector + trials run + selection,
    extracted from a fitted BorutaShap -- shared by the profile_boruta_shap bench pair."""
    return {
        "accepted": sorted(bs.accepted_),
        "rejected": sorted(bs.rejected_),
        "tentative": sorted([str(t) for t in bs.tentative_]),
        "hits": [float(h) for h in bs.hits_],
        "n_trials_run": int(bs.n_trials_run_),
        "selected_features": sorted(bs.selected_features_),
    }


def make_shap_proxy_fit_data(n: int = 20000, n_inf: int = 8, n_noise: int = 5, n_corr: int = 2, seed: int = 0):
    """Synthetic (X, y): ``n_inf`` informative + ``n_noise`` noise + ``n_corr`` informative-correlated
    columns, binary ``y`` from a linear-decaying-coefficient logit on the informatives. Shared fit-profile
    fixture for the shap_proxied_fs profile/bench family."""
    rng = np.random.default_rng(seed)
    inf = rng.normal(size=(n, n_inf))
    noise = rng.normal(size=(n, n_noise))
    corr = inf[:, :n_corr] + 0.3 * rng.normal(size=(n, n_corr))
    import pandas as pd

    X = pd.DataFrame(
        np.column_stack([inf, noise, corr]),
        columns=[f"inf{i}" for i in range(n_inf)] + [f"noise{i}" for i in range(n_noise)] + [f"corr{i}" for i in range(n_corr)],
    )
    coefs = np.linspace(1.0, 0.3, n_inf)
    logit = inf @ coefs
    y = (logit + 0.4 * rng.normal(size=n) > 0).astype(int)
    return X, y


def make_shap_proxy_wide_regime(n_features: int, *, n_rows: int = 4000, n_informative: int = 8, n_redundant: int = 12, snr: float = 5.0, seed: int = 0):
    """Wide shap-proxy regime dataset: a few informatives + correlated redundant copies + the rest noise.
    Shared by the shap-proxy scaling / noise-pool-sweep bench family.

    Recall caveat at width>=5000 / n_rows<=2000 (iter23): the dropped-informative set is
    NON-DETERMINISTIC across seeds and NOT coef-monotone (seed sweep at width=7000, n_rows=2000
    showed dropped inf indices varying by seed, with strong-coef informatives sometimes dropping
    while weaker ones survive). This is a finite-sample noise-pool artifact from
    ``make_regime_dataset`` (linspace 1.0->0.4 coefs + Gaussian noise) -- raise ``n_rows`` to
    >=5000 or ``snr`` to >=8 before reading recall numbers at the high-width end as algorithmic.
    """
    from mlframe.feature_selection._benchmarks._shap_proxy_regime_data import make_regime_dataset

    n_noise = max(0, n_features - n_informative - n_redundant)
    X, y, roles = make_regime_dataset(
        n_samples=n_rows, n_informative=n_informative, n_redundant=n_redundant, redundancy_rho=0.9, n_noise=n_noise, snr=snr, task="binary", seed=seed
    )
    return X, y, roles


def standard_normal_matrix(n_rows: int, p: int, seed: int) -> np.ndarray:
    """Plain ``(n_rows, p)`` standard-normal input matrix -- the shared cProfile-bench fixture used
    by the random_fourier_features / LOF cProfile scripts."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_rows, p))


def occupied_k(codes: np.ndarray) -> int:
    """Number of distinct integer codes present -- the "occupied cell count" ``k`` used by the
    Miller-Madow debiasing terms across the uplift-ratio / joint-recovery-floor bench family."""
    return int(np.unique(np.asarray(codes)).size)


def plugin_mi_1d(x_codes: np.ndarray, y_codes: np.ndarray) -> float:
    """Plug-in MI of two integer-coded 1-D arrays (nats), consistent estimator for both ratio sides."""
    n = x_codes.size
    if n == 0:
        return 0.0
    kx = int(x_codes.max()) + 1
    ky = int(y_codes.max()) + 1
    joint = np.zeros((kx, ky), dtype=np.float64)
    np.add.at(joint, (x_codes, y_codes), 1.0)
    joint /= n
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float(np.sum(joint[nz] * np.log(joint[nz] / (px @ py)[nz])))


def discretize_quantile_10bin(arr: np.ndarray) -> np.ndarray:
    """Quantile-discretize ``arr`` into 10 integer bins -- the shared preprocessing step for the
    uplift-ratio / joint-recovery-floor bench family's MI estimators."""
    from mlframe.feature_selection.filters.discretization import discretize_array

    d = discretize_array(arr=np.asarray(arr, dtype=np.float64), n_bins=10, method="quantile", dtype=np.int32)
    return np.asarray(d, dtype=np.int64).ravel()


def noise_frame_no_structure(p: int, n: int, seed: int = 0):
    """Pure-noise + ordinary-smooth integer columns with NO planted structure (no modular/lattice pattern): a
    smooth linear threshold of the first two columns is the only signal, so a structure-detector under test
    must stay silent on this frame. Shared negative-control fixture for the wideframe structure-scan benches."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    cols = {f"c{i}": rng.integers(0, 100, n) for i in range(p)}
    X = pd.DataFrame(cols)
    y = ((X["c0"] + 0.7 * X["c1"]) > 85).astype(int).to_numpy()
    return X, y


def logreg_holdout_auc(Xtr, ytr, Xte, yte, cols) -> float:
    """Fit a max_iter=1000 ``LogisticRegression`` on the ``cols`` subset of ``Xtr`` and return its held-out AUC
    on ``Xte`` -- the cross-selector-family cluster-reduction benchmarks' shared evaluation step. Returns
    chance (0.5) when ``cols`` is empty: a selector that kept nothing must not be scored with every column, which is what the earlier fallback did."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    if len(cols) == 0:
        return 0.5
    clf = LogisticRegression(max_iter=1000).fit(Xtr.iloc[:, cols], ytr)
    return float(roc_auc_score(yte, clf.predict_proba(Xte.iloc[:, cols])[:, 1]))


def searchsorted_bin_codes(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Right-side ``searchsorted`` bin-code assignment: the shared quantile-edge binning step
    duplicated across the cell-encoding benchmark family."""
    return np.searchsorted(edges, x, side="right")


def build_selector(seed: int = 0) -> Any:
    """Wide-data ShapProxiedFS config: prefilter on, clustering on, exhaustive-approx search, honest re-validation."""
    from mlframe.feature_selection.shap_proxied_fs import ShapProxiedFS

    return ShapProxiedFS(
        classification=True,
        metric="brier",
        optimizer="auto",
        prefilter_top=500,
        cluster_features=True,
        cluster_corr_threshold=0.7,
        top_n=20,
        n_splits=4,
        n_revalidation_models=3,
        trust_guard=True,
        n_anchors=24,
        run_importance_ablation=True,
        within_cluster_refine=True,
        random_state=seed,
        verbose=False,
    )


def random_baseline_brier(y) -> float:
    """Predict the prior on every row (constant probability == positive rate). Reference floor for
    the proxy: anything we ship MUST beat this. y is binary 0/1."""
    p = float(np.asarray(y).mean())
    return float(np.mean((np.asarray(y, dtype=np.float64) - p) ** 2))


def make_dataset(cfg: dict):
    """Build a synthetic shap-proxy regime dataset (X, y, roles) from a benchmark config dict."""
    from mlframe.feature_selection._benchmarks._shap_proxy_regime_data import make_regime_dataset

    n_noise = max(0, cfg["width"] - cfg["n_informative"] - cfg["n_redundant"])
    X, y, roles = make_regime_dataset(
        n_samples=cfg["n_rows"],
        n_informative=cfg["n_informative"],
        n_redundant=cfg["n_redundant"],
        redundancy_rho=cfg["redundancy_rho"],
        n_noise=n_noise,
        snr=cfg["snr"],
        task="binary",
        seed=cfg["seed"],
    )
    return X, y, roles


def recovered(sel, roles) -> tuple:
    """Count how many of the dataset's informative features the selector recovered: (n_recovered, n_informative)."""
    inf = {n for n, r in roles.items() if r == "informative"}
    return len(inf & set(sel.selected_features_)), len(inf)


def recovered_count(sel, roles) -> int:
    """Count how many of the dataset's informative features the selector recovered (count only, no denominator)."""
    inf = {n for n, r in roles.items() if r == "informative"}
    return len(inf & set(sel.selected_features_))


def make_tee_print(orig: Callable, fp: TextIO) -> Callable:
    """Build a ``print`` replacement that writes to both the original stream and ``fp``, tolerating a closed/broken ``fp``."""

    warned = False

    def _tee_print(*a, **kw):
        nonlocal warned
        kw["flush"] = True
        orig(*a, **kw)
        try:
            kw2 = dict(kw)
            kw2["file"] = fp
            kw2["flush"] = True
            orig(*a, **kw2)
        except (OSError, ValueError) as _log_exc:
            # The console keeps printing while the log stops: say so once on stderr (audit 10-F9).
            if not warned:
                warned = True
                import sys as _sys

                print(f"log file write failed ({_log_exc}); further output goes to the console only", file=_sys.stderr)

    return _tee_print


def print_stage_table(timings: dict, total: float) -> None:
    """Print a per-stage wall-time breakdown of the shap-proxy pipeline's fixed stage order, skipping any stage absent from ``timings``."""
    order = ("prefilter", "clustering", "oof_shap", "prescreen", "search", "trust_guard", "revalidation", "importance_ablation", "within_cluster_refine")
    print(f"  total={total:.2f}s  stages:")
    for k in order:
        v = timings.get(k)
        if v is not None:
            print(f"    {k:24s} {v:8.3f}s ({100 * v / (total if total > 0 else 1.0):5.1f}%)")
