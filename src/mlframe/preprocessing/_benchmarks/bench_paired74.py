"""Paired interleaved A/B for is_variable_truly_continuous @200k.
NEW = current cleaning._get_nunique. OLD = the exact np.unique impl, monkeypatched in.
Alternates OLD/NEW back-to-back across N trials; reports paired wins + min/median so shared-machine noise cancels.
"""
import time
import scipy.stats  # noqa: F401
import numba  # noqa: F401
import mlframe.preprocessing.cleaning as C
from mlframe.preprocessing.cleaning import is_variable_truly_continuous
from mlframe.preprocessing._benchmarks._nunique_bench_shared import get_nunique_old as OLD, make_nunique_columns

NEW = C._get_nunique


if __name__ == "__main__":
    cols = make_nunique_columns(200000, seed=0)

    def run_once():
        out = []
        for v in cols.values():
            out.append(is_variable_truly_continuous(values=v, use_quantile=0.1))
        return out

    # identity
    C._get_nunique = OLD
    r_old = run_once()
    C._get_nunique = NEW
    r_new = run_once()
    print("IDENTICAL", r_old == r_new)

    # warm njit
    run_once()

    REP = 50
    told, tnew, wins = [], [], 0
    for _ in range(REP):
        C._get_nunique = OLD
        t0 = time.perf_counter(); run_once(); a = time.perf_counter() - t0
        C._get_nunique = NEW
        t0 = time.perf_counter(); run_once(); b = time.perf_counter() - t0
        told.append(a); tnew.append(b)
        if b < a:
            wins += 1
    told.sort(); tnew.sort()
    print(f"NEW faster in {wins}/{REP} paired trials")
    print(f"OLD min={told[0]*1e3:.2f}ms median={told[len(told)//2]*1e3:.2f}ms")
    print(f"NEW min={tnew[0]*1e3:.2f}ms median={tnew[len(tnew)//2]*1e3:.2f}ms")
    print(f"speedup median={told[len(told)//2]/tnew[len(tnew)//2]:.3f}x  min={told[0]/tnew[0]:.3f}x")
