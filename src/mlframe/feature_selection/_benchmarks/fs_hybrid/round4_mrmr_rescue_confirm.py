"""Multi-seed confirm of the MRMR tree-importance rescue on madelon (the under-selection regime).

Single-seed showed mrmr_fe+rescue +0.10 on madelon (collapse 0.70 -> 0.80), byte-identical no-op on synth/hard_synth
(gate doesn't fire). madelon has high seed variance, so confirm the rescue win across 3 split-seeds before integrating.
"""
from __future__ import annotations
import os, sys, math
os.environ.setdefault("TQDM_DISABLE", "1")
import warnings; warnings.filterwarnings("ignore", category=FutureWarning); warnings.filterwarnings("ignore", category=DeprecationWarning)
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from round3_realdata_bench import load_real, downstream
from round4_tree_seed_bench import shallow_tree_signals
from round4_mrmr_tree_rescue_bench import mrmr_raw_selected
from synth import make_dataset
from hard_synth import make_hard_dataset

PASS_MIN_GAIN = 0.05  # the design's threshold (round4_mrmr_tree_rescue_bench docstring): madelon gain >= +0.05 (12-F59)
GUARD_TOL = 0.005  # synth / hard_synth must stay within +/- this: the gate must not fire or hurt where MRMR is fine


def run_bed(X, y, name, seeds=(0, 1, 2)):
    """Score mrmr_fe with and without the tree rescue on one bed over several split seeds; return a per-seed frame."""
    print(f"BED: {name} {X.shape}", flush=True)
    rows = []
    for sd in seeds:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=sd, stratify=y)
        p = Xtr.shape[1]
        T, raw, _ = mrmr_raw_selected(Xtr, ytr)
        under = len(raw) < max(5, math.ceil(0.04 * p)) and p > 60
        ranked, _ = shallow_tree_signals(Xtr, ytr)

        def score(extra):
            Ztr, Zte = T.transform(Xtr).reset_index(drop=True), T.transform(Xte).reset_index(drop=True)
            if extra:
                ex = [c for c in extra if c in Xtr.columns and c not in Ztr.columns]
                Ztr = pd.concat([Ztr, Xtr[ex].reset_index(drop=True)], axis=1)
                Zte = pd.concat([Zte, Xte[ex].reset_index(drop=True)], axis=1)
            a = downstream(Ztr, Zte, ytr, yte)
            return round(float(np.nanmean(list(a.values()))), 4), int(Ztr.shape[1])

        base, nb = score(None)
        resc, nr = score([c for c in ranked[:20] if c in Xtr.columns] if under else None)
        rows.append(dict(seed=sd, raw=len(raw), under=under, mrmr_fe=base, n_base=nb, rescue=resc, n_resc=nr, d=round(resc - base, 4)))
        print(f"  sd{sd} raw={len(raw)} under={under} mrmr_fe={base}(n{nb}) +rescue20={resc}(n{nr}) d={resc-base:+.4f}", flush=True)
    return pd.DataFrame(rows)


def verdict(target_gain: float, guard_gains: dict) -> str:
    """Apply the stated PASS rule: target gain >= PASS_MIN_GAIN and every guard bed's mean gain within +/- GUARD_TOL."""
    if not target_gain >= PASS_MIN_GAIN:
        return "weak / KILL"
    broken = [n for n, g in guard_gains.items() if not abs(g) <= GUARD_TOL]
    return "ROBUST rescue win" if not broken else f"KILL: guard bed(s) moved beyond +/-{GUARD_TOL}: {broken}"


def main():
    X, y, name = load_real()
    df = run_bed(X, y, name)
    print("\n=== mean over seeds ===")
    print(f"  mrmr_fe={df.mrmr_fe.mean():.4f}  +rescue20={df.rescue.mean():.4f}  d={df.d.mean():+.4f} (std {df.d.std():.4f})")
    guards = {}
    for gname, (Xg, yg, _) in (("synth", make_dataset(n_samples=5000, seed=0)), ("hard_synth", make_hard_dataset(n_samples=5000, seed=0))):
        guards[gname] = float(run_bed(Xg, yg, gname).d.mean())
    print("guard mean gains:", guards)
    print("VERDICT:", verdict(float(df.d.mean()), guards))


if __name__ == "__main__":
    main()
