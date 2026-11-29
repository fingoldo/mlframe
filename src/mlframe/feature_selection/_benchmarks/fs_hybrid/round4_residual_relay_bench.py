"""Round-4 synergy idea A2-2: RESIDUAL-RELAY (boosting logic for FS).

Hypothesis: after the hybrid selects S and a model fits it, the OOF RESIDUAL carries the complementary signal the
selection missed (e.g. hard_synth's weak-sparse block). Features correlated with the residual -- especially ones
NOT in S -- are exactly what a second selection pass should recover. Cheap falsifiable test: screen the DROPPED
features by |corr|/MI with the OOF residual, add the top-k, and see if AUC improves over S alone.

KILL: adding residual-screened dropped features does NOT improve AUC (residual is noise-dominated, or S already
captured the recoverable signal -- the tree member may have closed this gap).
"""
from __future__ import annotations
from mlframe.feature_selection._benchmarks.fs_hybrid._bench_out import bench_out
import os, sys, time
os.environ.setdefault("TQDM_DISABLE", "1")
import warnings; warnings.filterwarnings("ignore", category=FutureWarning); warnings.filterwarnings("ignore", category=DeprecationWarning)
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.feature_selection import mutual_info_classif
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from round3_realdata_bench import load_real, downstream
from hard_synth import make_hard_dataset
from hybrid_selector import HybridSelector


def abs_column_corr(Xd: np.ndarray, resid: np.ndarray) -> np.ndarray:
    """|Pearson r| of every column of ``Xd`` with ``resid`` in one centred product (was one np.corrcoef call per column, 12-F92); a constant column scores 0."""
    Xc = Xd - Xd.mean(axis=0)
    rc = resid - resid.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        r: np.ndarray = np.abs(np.nan_to_num((Xc * rc[:, None]).sum(axis=0) / np.sqrt((Xc**2).sum(axis=0) * (rc**2).sum())))
    return r


def run_bed(name, X, y, seed=0):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=seed, stratify=y)
    rows = []
    Ztr, Zte = Xtr, Xte  # the frame the selections refer to; replaced by the augmented frame once the hybrid is fit (12-F23)

    def emit(tag, cols, t0):
        cols = [c for c in dict.fromkeys(cols) if c in Ztr.columns]
        a = downstream(Ztr[cols], Zte[cols], ytr, yte); am = round(float(np.nanmean(list(a.values()))), 4)
        rows.append(dict(bed=name, variant=tag, n=len(cols), fit_s=round(time.time()-t0, 1), auc_mean=am, **a))
        print(f"[{name}] {tag:22s} n={len(cols):3d} {rows[-1]['fit_s']:6.1f}s mean={am} {a}", flush=True)
        return set(cols)

    # baseline: tree-member hybrid
    t0 = time.time(); h = HybridSelector(vote=1, use_fe=True, random_state=seed).fit(Xtr, ytr)
    Ztr, Zte = h.transform(Xtr), h.transform(Xte)  # raw + engineered columns: the selection names engineered columns too
    S = [c for c in h.raw_selected_ if c in Ztr.columns]
    Sset = emit("hybrid", S, t0)

    # OOF residual from a model on S
    m = lgb.LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05, n_jobs=-1, verbose=-1)
    p_oof = cross_val_predict(m, Ztr[S], ytr, cv=4, method="predict_proba", n_jobs=-1)[:, 1]
    resid = ytr.values.astype(float) - p_oof  # deviance-ish residual

    # screen DROPPED raw features by |corr| with the residual, and (separately) by MI with a binarized residual
    dropped = [c for c in Xtr.columns if c not in Sset]
    if dropped:
        Xd = Xtr[dropped].values
        corr = abs_column_corr(Xd, resid)
        order_corr = [dropped[j] for j in np.argsort(corr)[::-1]]
        rbin = (resid > np.median(resid)).astype(int)
        mi = mutual_info_classif(Xd, rbin, random_state=seed)
        order_mi = [dropped[j] for j in np.argsort(mi)[::-1]]
        print(f"[{name}] top residual-corr dropped: {order_corr[:6]}", flush=True)
        print(f"[{name}] top residual-MI   dropped: {order_mi[:6]}", flush=True)
        for k in (5, 10):
            t0 = time.time(); emit(f"relay_corr_top{k}", S + order_corr[:k], t0)
            t0 = time.time(); emit(f"relay_mi_top{k}", S + order_mi[:k], t0)
    df = pd.DataFrame(rows)
    base = float(df[df.variant == "hybrid"]["auc_mean"].iloc[0])
    best = df[df.variant != "hybrid"]["auc_mean"].max()
    if best != best:  # NaN: no relay variant produced a score, so there is no verdict (12-F92)
        print(f"[{name}] VERDICT: undefined, no relay variant ran (no dropped features)", flush=True)
        return rows
    print(f"[{name}] VERDICT: best relay {best} vs hybrid {base} (d={round(best-base,4):+}) "
          f"{'-> residual-relay HELPS' if best > base + 0.003 else '-> no gain / KILL'}", flush=True)
    return rows


def main():
    allrows = []
    Xh, yh, _ = make_hard_dataset(n_samples=5000, seed=0)
    print(f"=== hard_synth {Xh.shape} ===", flush=True)
    allrows += run_bed("hard_synth", Xh, yh)
    Xr, yr, rname = load_real()
    print(f"\n=== {rname} {Xr.shape} ===", flush=True)
    allrows += run_bed(rname, Xr, yr)
    pd.DataFrame(allrows).to_csv(bench_out("round4_residual_relay_rows.csv"), index=False)


if __name__ == "__main__":
    main()
