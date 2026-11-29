"""End-to-end timing for is_variable_truly_continuous @200k of whatever code is checked out.
Run via: python bench_e2e74.py  -> prints median wall over many reps + per-col verdicts for identity.
The script takes no argument: an OLD/NEW comparison needs a manual ``git checkout`` of the old revision between two runs, and the printed VERDICTS must be compared by hand (19-F7).
"""
import time
import scipy.stats  # noqa: F401
import numba  # noqa: F401
from mlframe.preprocessing.cleaning import is_variable_truly_continuous
from mlframe.preprocessing._benchmarks._nunique_bench_shared import make_nunique_columns

if __name__ == "__main__":
    cols = make_nunique_columns(200000, seed=0)
    # verdicts
    verdicts = {k: is_variable_truly_continuous(values=v, use_quantile=0.1) for k, v in cols.items()}
    print("VERDICTS", {k: (bool(a), round(float(b), 12)) for k, (a, b) in verdicts.items()})

    REP = 40
    ts = []
    for _ in range(REP):
        t0 = time.perf_counter()
        for v in cols.values():
            is_variable_truly_continuous(values=v, use_quantile=0.1)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    print(f"median={ts[len(ts)//2]*1e3:.2f}ms min={ts[0]*1e3:.2f}ms")
