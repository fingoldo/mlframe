"""Round-4: does ADDING the tree-importance member lift the hybrid on madelon WITHOUT regressing synth/hard_synth?

The standalone tree_top20+cooccur_fe beat the production hybrid on madelon (3-seed 0.840 vs 0.805) but LOST on the
FE-saturated synth (0.745 vs mrmr_fe 0.834) -- the two FE styles fail oppositely. The fix is to add the tree signal
as a MEMBER so the composition keeps both. The incremental madelon win came from the co-occurrence PRODUCTS, not the
top-k raw votes (the hybrid's existing members already match tree-selection), so test products-only too.

Variants (all else equal; the products-only gate variants are the ones this bench has run since the raw-vote member
was shown to add nothing, so the vote arm ``tree_top_k=20`` is NOT part of this bench -- 12-F60):
  notree        = production hybrid (use_tree_member=False) -- the baseline to beat / not regress
  gate_synergy  = + tree member, PRODUCTS ONLY (tree_top_k=0), product gate "synergy"
  gate_relmed   = same, product gate "relevant_median"
  gate_rawmed   = same, product gate "raw_median"
PASS (computed by :func:`verdict`, mean over SEEDS): a gate variant lifts the real bed >= +0.02 AND does NOT
regress synth/hard_synth by > 0.005. KILL otherwise.
"""
from __future__ import annotations
from typing import Any
import os, sys, time
os.environ.setdefault("TQDM_DISABLE", "1")
import warnings; warnings.filterwarnings("ignore", category=FutureWarning); warnings.filterwarnings("ignore", category=DeprecationWarning)
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from round3_realdata_bench import load_real, downstream
from synth import make_dataset
from hard_synth import make_hard_dataset
from hybrid_selector import HybridSelector

SEEDS = (0, 1, 2)  # one split seed made the verdict a single draw (12-F60)
PASS_MIN_GAIN = 0.02
GUARD_MAX_REGRESSION = 0.005
GUARD_BEDS = ("synth", "hard_synth")
VARIANTS = ("gate_synergy", "gate_relmed", "gate_rawmed")


def verdict(df) -> dict:
    """Evaluate the stated PASS/KILL rule per variant from per-(bed, seed, variant) rows; return {variant: 'PASS'|'KILL: why'}."""
    mean = df.groupby(["bed", "variant"]).auc_mean.mean()
    out = {}
    for v in VARIANTS:
        reasons = []
        for bed in df.bed.unique():
            d = float(mean[(bed, v)] - mean[(bed, "notree")])
            if bed in GUARD_BEDS and d < -GUARD_MAX_REGRESSION:
                reasons.append(f"{bed} regressed {d:+.4f}")
            elif bed not in GUARD_BEDS and d < PASS_MIN_GAIN:
                reasons.append(f"{bed} gain {d:+.4f} < {PASS_MIN_GAIN}")
        out[v] = "PASS" if not reasons else "KILL: " + "; ".join(reasons)
    return out


def run_bed(name, X, y, seed=0):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=seed, stratify=y)
    rows = []
    variants: dict[str, Any] = {
        "notree": dict(use_tree_member=False),
        "gate_synergy": dict(use_tree_member=True, tree_top_k=0, tree_prod_gate="synergy"),
        "gate_relmed": dict(use_tree_member=True, tree_top_k=0, tree_prod_gate="relevant_median"),
        "gate_rawmed": dict(use_tree_member=True, tree_top_k=0, tree_prod_gate="raw_median"),
    }
    for tag, kw in variants.items():
        t0 = time.time()
        h = HybridSelector(vote=1, use_fe=True, random_state=seed, **kw); h.fit(Xtr, ytr)
        Ztr, Zte = h.transform(Xtr), h.transform(Xte)
        a = downstream(Ztr, Zte, ytr, yte); am = round(float(np.nanmean(list(a.values()))), 4)
        neng = getattr(h, "n_engineered_", 0)
        rows.append(dict(bed=name, variant=tag, n=int(Ztr.shape[1]), n_eng=int(neng), fit_s=round(time.time() - t0, 1), auc_mean=am, **a))
        print(f"[{name}] {tag:16s} n={int(Ztr.shape[1]):3d} eng={int(neng):2d} {rows[-1]['fit_s']:6.1f}s mean={am} {a}", flush=True)
    return rows


def main():
    allrows = []
    Xr, yr, rname = load_real()
    Xh, yh, _ = make_hard_dataset(n_samples=5000, seed=0)
    Xs, ys, _ = make_dataset(n_samples=5000, seed=0)
    for seed in SEEDS:
        for bed, X, y in ((rname, Xr, yr), ("hard_synth", Xh, yh), ("synth", Xs, ys)):
            print(f"\n=== {bed} seed={seed} shape={X.shape} ===", flush=True)
            allrows += [dict(r, seed=seed) for r in run_bed(bed, X, y, seed=seed)]

    df = pd.DataFrame(allrows)
    print("\n=== ALL ===")
    print(df.to_string(index=False))
    print("\n=== verdict (mean over seeds, vs notree per bed) ===")
    for v, res in verdict(df).items():
        print(f"  {v:14s} {res}")


if __name__ == "__main__":
    main()
